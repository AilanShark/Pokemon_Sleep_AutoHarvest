"""FullScreen: test the real journal with simulated device I/O."""
import unittest
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1]/"tools")]
from test_v17z_sale_and_restart import FakeEngine, FakeReader, cell, event, CAMP, PAGE, SORTED
from sleep_sale import SaleScreen
from sleep_sale_flow import SaleFlow, SALE_CYCLE_LIMIT
from sleep_full_hud import DATA, full_hud, blocked
from sleep_loop import Engine
from sleep_events import EventStep


class FullScreenFlow(unittest.TestCase):
    def setUp(self):
        self.row = event(phase="BAG", failed_drop=True, sale_cycle="run")
        self.e = FakeEngine(self.row)
        self.e.io.adapter.landscape = True
        self.e.cycle_id = "run"
        self.reader = FakeReader(None)
        self.flow = SaleFlow(self.e, self.reader)

    def step(self, screen):
        self.reader.current = screen
        v = CAMP if screen.kind == "CAMP" else PAGE
        return self.flow.step(self.row, "f1", v, "f2", v)

    def test_video_badges(self):
        f = np.zeros((2400,3840,3),np.uint8)
        # v23c: the red "0/800" with the "80" behind a flying potato is also the
        # red full badge (the bounce check still has to confirm the refusal).
        for name in ("normal", "space", "covered", "full"):
            f[250:485,1150:1980] = cv2.imdecode(np.fromfile(str(DATA/(name+".png")),np.uint8),1)
            self.assertEqual(full_hud(f), name in ("full", "covered"),name)
        self.assertFalse(full_hud(f[:100]))

    def test_requires_failed_ingredient(self):
        args = ["ingredient",False,True,True,True]
        self.assertTrue(blocked(*args))
        for i,change in enumerate(["berry",True,False,False,False]):
            values=args.copy()
            values[i]=change
            self.assertFalse(blocked(*values))
        self.row.update(failed_drop=False,sale_phase="OPEN")
        self.step(SaleScreen("CAMP",{"menu":(1,2)}))
        self.assertFalse(self.e.io.taps)

    def test_once_and_return_then_new_failure(self):
        self.step(SaleScreen("INVENTORY",cells=(cell("greengrasscorn",65,1445,1844),),**SORTED))
        plus=SaleScreen("QUANTITY",{"plus10":(2274,1725)},selected_item="greengrasscorn",quantity=1,quantity_max=65,remaining=64)
        self.step(plus)
        self.step(plus)
        final=SaleScreen("CONFIRM",{"commit":(2198,2018)},selected_item="greengrasscorn",quantity=11,quantity_max=65,remaining=54)
        self.step(final)
        self.step(final)
        self.assertEqual(self.e.io.taps,[(1445,1844,False),(2274,1725,False),(2198,2018,True)])
        self.step(SaleScreen("RECEIPT",{"ok":(1,1)}))
        self.step(SaleScreen("INVENTORY", {"back":(1380,2290)}, capacity=(789,800),
                             cells=(cell("greengrasscorn",54,1445,1844),)))
        self.step(SaleScreen("CAMP"))
        self.assertTrue(self.e.cp["zoom_required"])
        self.assertIsNone(self.e.account["cmd_ingredient_blocked"])
        self.e.io.notify=lambda kind:"submitted"
        Engine._bag(self.e, EventStep("BAG_A"), "frame", failed_drop=True)
        eid=self.e.account["cmd_ingredient_blocked"]
        self.assertNotEqual(eid,self.row["event_id"])
        self.assertEqual(self.e.account["bag_events"][eid]["sale_phase"],"DISMISS")

    def test_growth_report_during_verified_return_is_acknowledged_once(self):
        self.row.update(sale_phase="RETURN",sale_submission_status="CONFIRMED",sale_budget_reserved=True,
                        post_exit_checked=True,below_cap_verified=True,
                        available_space={"used":789,"total":800,"evidence":"observed-inventory"},
                        return_path=[["RECEIPT","ok"],["INVENTORY","back"],["MENU","close"]])
        report = SaleScreen("CAMP_GROWTH", {"ok":(1920,2030)})
        self.step(report)
        self.step(report)
        self.assertEqual(self.e.io.taps, [(1920,2030,False)])
        self.assertEqual(self.row["sale_submission_status"],"CONFIRMED")
        self.assertEqual(self.row["sale_phase"], "RETURN")
        self.step(SaleScreen("CAMP"))
        self.assertTrue(self.e.cp["zoom_required"])

    def test_growth_report_never_used_to_commit(self):
        self.step(SaleScreen("CAMP_GROWTH", {"ok":(1920,2030)}))
        self.assertFalse(self.e.io.taps)

    def test_null_return_path_after_cancel(self):
        self.row.update(sale_phase="RETURN", return_path=None)
        bag = SaleScreen("INVENTORY", {"back":(1380,2290)})
        self.step(bag)
        self.step(bag)
        self.assertEqual(self.e.io.taps, [(1380,2290,False)])
        self.assertEqual(self.row["return_path"], [["INVENTORY","back"]])

    def test_tied_stock_keeps_screen_order(self):
        cells = (cell("softpotato",54,1445,1844),cell("greengrasscorn",54,1757,1844))
        self.step(SaleScreen("INVENTORY",cells=cells,**SORTED))
        self.step(SaleScreen("QUANTITY",{"plus10":(2274,1725)},selected_item="softpotato",quantity=1,quantity_max=54,remaining=53))
        self.step(SaleScreen("CONFIRM",{"commit":(2198,2018)},selected_item="softpotato",quantity=11,quantity_max=54,remaining=43))
        self.assertEqual(self.row["sale_item"], "softpotato")
        self.assertEqual(self.e.io.taps, [(1445,1844,False),(2274,1725,False),(2198,2018,True)])

    def test_tail_first(self):
        self.step(SaleScreen("INVENTORY",cells=(cell("slowpoketail",80,1445,1844),cell("pureoil",55,1757,1844)),**SORTED))
        self.assertEqual(self.e.io.taps,[(1757,1844,False)])
        self.assertEqual(self.row["sale_item"],"pureoil")

    def test_unknown_first_refused(self):
        self.step(SaleScreen("INVENTORY",cells=(cell("?",90,1,1),cell("pureoil",55,2,2)),**SORTED))
        self.assertFalse(self.e.io.taps)
        self.assertIn("拒絕",self.row["sale_skip_reason"])

    def test_capacity_not_full(self):
        # v23 (user 2026-12-04): a sale triggered by a failed ground ingredient
        # need not read exactly 800/800.
        self.step(SaleScreen("INVENTORY",cells=(cell("pureoil",55,1445,1844),),**dict(SORTED,capacity=(799,800))))
        self.assertEqual(self.e.io.taps,[(1445,1844,False)])
        self.assertNotIn("space_before_sale",self.row)

    def test_untriggered_event_with_space_does_not_sell(self):
        self.row.update(failed_drop=False)
        self.step(SaleScreen("INVENTORY",cells=(cell("pureoil",55,1445,1844),),**dict(SORTED,capacity=(799,800))))
        self.assertFalse(self.e.io.taps)

    def test_cycle_cap(self):
        # v24 (#5): 取消每循環 6 次出售上限，即使本循環已出售多次仍持續開啟選單出售。
        self.assertIsNone(SALE_CYCLE_LIMIT)
        self.row["sale_phase"]="OPEN"
        for n in range(8):
            self.e.account["bag_events"][str(n)] = dict(sale_cycle="run",sale_intent_at="2025-01-01T00:00:00+08:00")
        self.step(SaleScreen("CAMP",{"menu":(1,2)}))
        self.assertEqual(self.e.io.taps,[(1,2,False)])
        self.assertEqual(self.row["sale_phase"],"MENU")

    def test_correct_only_proven_wrong_sort(self):
        self.step(SaleScreen("INVENTORY",**dict(SORTED,sort_label="名稱")))
        self.step(SaleScreen("SORT_PICK",{"holdings":(1441,925)},sort_label="名稱"))
        self.step(SaleScreen("SORT_PICK",{"ok":(2197,1990)},sort_label="持有數"))
        self.assertEqual(self.e.io.taps,[(1006,3328,False),(1441,925,False),(2197,1990,False)])

    def test_no_sale_without_plus10(self):
        self.row.update(sale_phase="ITEM",sale_item="pureoil",before_count=65)
        self.step(SaleScreen("CONFIRM",{"commit":(1,1),"cancel":(2,2)},selected_item="pureoil",quantity=11,quantity_max=65,remaining=54))
        self.assertEqual(self.e.io.taps,[(2,2,False)])
