"""v28 FullScreen sale regression tests. No device, no runtime writes."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import hashlib
import sys
import time
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
from test_v17z_sale_and_restart import FakeEngine, FakeReader, event, PAGE, CAMP, cell
from sleep_loop import Engine, FrameChanged
from sleep_sale import SaleReader, SaleScreen
from sleep_sale_landscape import LandscapeSale
from sleep_sale_flow import SaleFlow

COCOA = "soothingcacao"
CANCEL = (1634, 2018)
COMMIT = (2198, 2018)
PLUS = (2274, 1725)


def preview(qty, key=COCOA, left=None):
    buttons = {"cancel": CANCEL, "plus10" if qty == 1 else "commit": PLUS if qty == 1 else COMMIT}
    return SaleScreen("QUANTITY" if qty == 1 else "CONFIRM", buttons, selected_item=key,
                      quantity=qty, quantity_max=57, remaining=57-qty if left is None else left)


def inventory(*rows, used=800):
    cells = tuple(cell(key, count, 1445 + i * 312, 1844) for i, (key, count) in enumerate(rows))
    return SaleScreen("INVENTORY", {"back": (1372, 2294)}, capacity=(used, 800), at_top=True,
                      cells=cells, sort_label="持有數", descending=True)


class Replay(unittest.TestCase):
    def test_four_native_frames(self):
        d = ROOT/"patrol_data/runs/2026-12-08/cmd-192103-24105266/screenshots"
        if not d.is_dir():
            self.skipTest("original screenshots unavailable")
        reader = SaleReader()
        for prefix in ("90f1a7", "d2e337", "5879a9", "2885b9"):
            with self.subTest(prefix=prefix):
                f, = d.glob(prefix + "*.png")
                raw = f.read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), f.stem)
                frame = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
                sale = LandscapeSale(reader, frame).screen(False)
                self.assertEqual((sale.kind, sale.selected_item, sale.quantity, sale.quantity_max, sale.remaining),
                                 ("QUANTITY", COCOA, 1, 57, 56))
                self.assertEqual(sale.buttons, {"cancel": CANCEL, "plus10": PLUS})
                self.assertTrue(sale.checks["icon"])
                self.assertFalse(sale.checks["tail"])

    def test_retry_only_one_missing_observation(self):
        # F.69: 多尺度非尾巴名稱衝突且圖示確認非尾巴時放行；任何尺度出現美味尾巴立即攔截回傳 slowpoketail；全空或圖示不符／尾巴圖示一律拒絕。
        for answers, icon, tail, expected in [
                (["", "放鬆可可", "", "放鬆可可"], True, False, COCOA),
                (["", "", "放鬆可可", "放鬆可可"], True, False, COCOA),
                (["", "放鬆可可", "", "窩心洋芋"], True, False, COCOA),
                (["", "放鬆可可", "窩心洋芋"], True, False, COCOA),
                (["", "", ""], True, False, None),
                (["", "", "美味尾巴"], True, False, "slowpoketail"),
                (["", "放鬆可可", "", "放鬆可可"], False, False, None),
                (["", "放鬆可可", "", "放鬆可可"], True, True, None)]:
            with self.subTest(answers=answers, icon=icon, tail=tail):
                reader = NS(names={"放鬆可可": COCOA, "窩心洋芋": "softpotato", "美味尾巴": "slowpoketail"},
                            ocr=Mock(side_effect=[[NS(text=s)] if s else [] for s in answers]),
                            _icon=lambda f, k, *a: tail if k == "slowpoketail" else icon)
                screen = LandscapeSale(reader, np.zeros((950, 2220, 3), np.uint8))
                self.assertEqual(screen.transaction_item(), expected)
                self.assertEqual(reader.ocr.call_count, len(answers))


class Flow(unittest.TestCase):
    def build(self, phase="ITEM", kind="A", **values):
        self.row = event(kind=kind, phase=phase, failed_drop=kind=="A", skill_blocked=kind=="B",
                         sale_item=COCOA, before_count=57, before_used=800, before_capacity=800)
        self.row.update(values)
        self.e = FakeEngine(self.row)
        self.e.cycle_id = "offline"
        self.e.io.adapter.landscape = True
        self.e._record_screen = Mock()
        self.e.io.record = Mock()
        self.flow = SaleFlow(self.e, FakeReader(None))

    def step(self, screen, second=None, view=PAGE):
        self.flow.reader.screen = Mock(side_effect=[screen, second or screen])
        return self.flow.step(self.row, "first", view, "second", view)

    def test_tied_counts_skip_only_tail(self):
        self.build("SORT")
        self.step(inventory(("slowpoketail",57), (COCOA,57), ("tastymushroom",57)))
        self.assertEqual(self.e.io.taps, [(1757,1844,False)])
        self.assertEqual(self.row["sale_item"], COCOA)

    def test_unknown_unsorted_inconsistent_or_insufficient(self):
        for first in [("",59), (COCOA,0), (COCOA,56)]:
            self.build("SORT")
            self.step(inventory(first, ("tastymushroom",57)))
            self.assertFalse(self.e.io.taps)
        # F.69: 首格已確認為美味尾巴（即使徽章未讀出 -1），跳過尾巴並選取下一格符合條件的非尾巴食材
        self.build("SORT")
        self.step(inventory(("slowpoketail",-1), ("tastymushroom",57)))
        self.assertEqual(self.e.io.taps, [(1757, 1844, False)])
        self.assertEqual(self.row["sale_item"], "tastymushroom")
        self.build("SORT")
        self.step(inventory((COCOA,10)))
        self.assertFalse(self.e.io.taps)
        self.build("SORT")
        self.step(inventory((COCOA,57)), inventory((COCOA,56)))
        self.assertFalse(self.e.io.taps)

    def test_no_adjustment_without_matching_inventory_and_preview(self):
        for bad in [preview(1,"slowpoketail"), preview(1,left=55), preview(11)]:
            self.build()
            self.step(bad)
            self.assertEqual(self.e.io.taps, [(*CANCEL, False)])
            self.assertFalse(self.row["sale_budget_reserved"])

    def test_once_then_persist_before_commit(self):
        self.build()
        self.step(preview(1))
        self.step(preview(1))
        self.assertEqual(self.e.io.taps, [(*PLUS,False)])
        self.assertEqual(self.row["expected_quantity"],11)
        def sent(frame,x,y,transaction):
            self.assertTrue(self.row["sale_budget_reserved"])
            self.assertEqual(self.row["sale_submission_status"],"SALE_UNCERTAIN")
            self.assertEqual((x,y,transaction), (*COMMIT,True))
            return {"capture_age":.4, "sent_at":1.1}
        self.e.io.tap_native = Mock(side_effect=sent)
        self.step(preview(11))
        self.e.io.tap_native.assert_called_once()
        self.assertIn("capture_age", str(self.e.io.record.call_args))
        self.assertEqual(self.row["sale_submission_status"],"SUBMITTED")

    def test_unsent_rolls_back_each_original_phase(self):
        for phase, page, expected in [("SORT",inventory((COCOA,57)),None), ("ITEM",preview(1),None),
                                      ("QUANTITY",preview(11),11)]:
            self.build(phase, expected_quantity=expected)
            self.e.io.tap_native = Mock(side_effect=FrameChanged("stale"))
            with self.assertRaises(FrameChanged):
                self.step(page)
            self.assertEqual((self.row["sale_phase"],self.row.get("expected_quantity")), (phase,expected))
            self.assertEqual(self.row["sale_submission_status"], "NOT_SUBMITTED")
            self.assertFalse(self.row["sale_budget_reserved"])

    def test_io_failure_before_and_after_intent(self):
        self.build("QUANTITY", expected_quantity=11)
        self.e._update = Mock(side_effect=OSError("journal"))
        with self.assertRaises(OSError):
            self.step(preview(11))
        self.assertFalse(self.e.io.taps)
        self.build("QUANTITY", expected_quantity=11)
        self.e.io.tap_native = Mock(side_effect=TimeoutError("ambiguous"))
        with self.assertRaises(TimeoutError):
            self.step(preview(11))
        self.assertEqual(self.row["sale_submission_status"], "SALE_UNCERTAIN")
        self.flow = SaleFlow(self.e, FakeReader(None))
        self.step(preview(11))
        self.assertEqual(self.row["sale_phase"],"AUDIT")
        self.e.io.tap_native.assert_called_once()

    def test_stale_phase_is_never_authority_to_resubmit(self):
        for phase in ("RETURN","DISMISS","SKILL","ITEM","QUANTITY"):
            self.build(phase, sale_submission_status="SUBMITTED", sale_budget_reserved=True, sale_quantity=11)
            self.step(preview(11))
            self.assertEqual(self.row["sale_phase"],"AUDIT")
            self.assertFalse(self.e.io.taps)

    def test_conflicting_inventory_cannot_reopen(self):
        self.build("RETURN", sale_submission_status="CONFIRMED", sale_budget_reserved=True, sale_quantity=11)
        self.step(inventory((COCOA,57)), inventory((COCOA,56)))
        self.assertFalse(self.e.io.taps)
        self.step(inventory((COCOA,56)))
        self.assertNotIn("reopened_as", self.row)
        self.assertEqual(self.row["audit_result"],"UNVERIFIED")
        self.assertTrue(self.flow._cooldown_active())

    def test_unseen_item_is_never_reported_as_observed(self):
        self.build("VERIFY",sale_submission_status="SUBMITTED",sale_budget_reserved=True,sale_quantity=11)
        self.flow.live_commit = self.row["event_id"]
        self.step(inventory(("tastymushroom",52),used=789))
        self.assertIsNone(self.row["observed_item_count_after"])
        self.step(inventory(("tastymushroom",52),used=789))
        self.assertFalse(self.row["post_exit_check"]["item_verified"])
        self.assertTrue(self.row["post_exit_check"]["total_verified"])
        self.assertNotIn("reopened_as",self.row)

    def test_receipt_individual_total_then_normal_patrol(self):
        self.build("VERIFY","B",sale_submission_status="SUBMITTED",sale_budget_reserved=True,sale_quantity=11)
        self.e.cp.update(retry_event="B-1",stop_after_skill="B-1")
        self.step(SaleScreen("RECEIPT",{"ok":(1920,1596)}))
        self.assertTrue(self.row["available_space"]["estimated"])
        self.step(inventory((COCOA,46),used=789))
        self.assertTrue(self.row["post_exit_check"]["total_verified"])
        self.assertTrue(self.row["post_exit_check"]["item_verified"])
        self.step(SaleScreen("CAMP"),view=CAMP)
        self.assertNotIn("retry_event",self.e.cp)
        self.assertNotIn("stop_after_skill",self.e.cp)
        self.assertEqual(self.row["skill_followup"],"NORMAL_PATROL_NO_TARGETED_RETRY")
        self.assertNotIn("skill_success",self.row)
        self.assertTrue(self.e.cp["zoom_required"])

    def test_generic_notice_cannot_consume_reshown_receipt(self):
        self.build("VERIFY",sale_submission_status="SUBMITTED",sale_budget_reserved=True,sale_quantity=11)
        for flag in ("screen_recovery","game_reentry"):
            engine = Engine.__new__(Engine)
            engine.token, engine.cycle_id, engine.zoom_pending = "owner","run",True
            engine.io = NS(adapter=NS(landscape=True),wait=Mock())
            engine._state = lambda: ({"cmd_owner":"owner"},{flag:{"phase":"START"}},self.e.account)
            engine._expected_transition = lambda *a: True
            engine._first_observation = lambda: (time.monotonic(),"a",PAGE)
            engine._capture_with_reuse = lambda *a: ("b",PAGE)
            engine._interruptions = Mock(return_value="guarded")
            self.assertEqual(engine._step_once(),"guarded")
            self.assertEqual(engine._interruptions.call_args.kwargs,dict(allow_generic=False,sale_safe=True))
