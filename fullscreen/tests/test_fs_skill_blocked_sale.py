"""v23 P0 (user rule 2026-12-04): a helper tap whose main skill is blocked by a
full ingredient bag opens the sale: OK -> 選單 -> 包包 -> holdings sort -> sell
11 of the top non-美味尾巴 item (+10 once) -> back to camp without seeking the
original helper -> farthest zoom -> normal patrol; a refill repeats it within
the existing limits."""
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools")]
from test_v17z_sale_and_restart import FakeEngine, FakeReader, cell, event, CAMP, PAGE, SORTED
from sleep_sale import SaleScreen
from sleep_sale_flow import SaleFlow, SALE_CYCLE_LIMIT, SALE_HOURLY_LIMIT
from sleep_loop import Engine
from sleep_events import EventStep, EventReader, OcrUnavailable

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "patrol_data/datasets/skill_bag_full_prompt/MuMu-20261204-021133-496.png"


class LandscapePrompt(unittest.TestCase):
    """The real landscape prompt (OCR via the Windows engine)."""

    @classmethod
    def setUpClass(cls):
        cls.frame = cv2.imdecode(np.fromfile(str(SAMPLE), np.uint8), cv2.IMREAD_COLOR)
        cls.reader = EventReader()

    def read(self, trigger):
        try:
            return self.reader.popup(self.frame, trigger)
        except OcrUnavailable as exc:  # pragma: no cover - host without OCR
            self.skipTest(str(exc))

    def test_sample_is_native_landscape(self):
        self.assertEqual(self.frame.shape, (2400, 3840, 3))

    def test_body_tap_prompt_is_skill_blocked_with_ok(self):
        step = self.read("BODY")
        self.assertEqual(step.kind, "BAG_B")
        self.assertTrue(step.native)
        x, y = step.point
        # The single OK button of the dialog (native ~(1920, 1415)).
        self.assertLess(abs(x - 1920), 60)
        self.assertLess(abs(y - 1415), 60)

    def test_after_sweep_prompt_is_also_skill_blocked(self):
        self.assertEqual(self.read("PATROL").kind, "BAG_B")

    def test_drop_tap_never_reads_it_as_a_skill_block(self):
        self.assertNotEqual(self.read("DROP").kind, "BAG_B")


class _Flow(unittest.TestCase):
    def setUp(self):
        self.row = event(kind="B", phase="OPEN", skill_blocked=True, sale_cycle="run",
                         blocked_helper="helper")
        self.e = FakeEngine(self.row)
        self.e.io.adapter.landscape = True
        self.e.cycle_id = "run"
        self.reader = FakeReader(None)
        self.flow = SaleFlow(self.e, self.reader)

    def step(self, screen):
        self.reader.current = screen
        v = CAMP if screen.kind == "CAMP" else PAGE
        return self.flow.step(self.row, "f1", v, "f2", v)

    def sell(self, cells, held=65, item="greengrasscorn", capacity=(800, 800)):
        self.step(SaleScreen("CAMP", {"menu": (1920, 2276)}))
        self.row["sale_phase"] = "SORT"
        self.step(SaleScreen("INVENTORY", cells=cells, **dict(SORTED, capacity=capacity)))
        plus = SaleScreen("QUANTITY", {"plus10": (2274, 1725), "cancel": (1634, 2018)}, selected_item=item,
                          quantity=1, quantity_max=held, remaining=held - 1)
        self.step(plus)
        final = SaleScreen("CONFIRM", {"commit": (2198, 2018), "cancel": (1634, 2018)}, selected_item=item,
                           quantity=11, quantity_max=held, remaining=held - 11)
        self.step(final)
        self.step(SaleScreen("RECEIPT", {"ok": (1920, 1596)}))
        self.step(SaleScreen("RECEIPT", {"ok": (1920, 1596)}))
        self.step(SaleScreen("INVENTORY", {"back": (1372, 2294)}, capacity=(capacity[0] - 11, capacity[1]),
                             cells=(cell(item, held - 11, 1445, 1844),)))
        return self.step(SaleScreen("CAMP"))


class SkillBlockedSale(_Flow):
    def test_skill_block_sells_eleven_with_plus10_once(self):
        message = self.sell((cell("greengrasscorn", 65, 1445, 1844),))
        taps = self.e.io.taps
        self.assertEqual(taps[0][:2], (1920, 2276))                       # 選單
        self.assertIn((1445, 1844, False), taps)                          # top non-tail cell
        self.assertEqual([t for t in taps if t[:2] == (2274, 1725)], [(2274, 1725, False)])  # +10 once
        self.assertIn((2198, 2018, True), taps)                           # 出售 (transaction)
        self.assertEqual(self.row["sale_quantity"], 11)
        self.assertEqual(self.row["sale_submission_status"], "CONFIRMED")
        self.assertIn("食材包包已有空間", message)

    def test_back_in_camp_zooms_far_and_does_not_seek_the_helper(self):
        self.sell((cell("greengrasscorn", 65, 1445, 1844),))
        self.assertTrue(self.e.cp.get("zoom_required"))
        self.assertIsNone(self.e.account.get("active_bag_event_id"))      # no retry of the original skill
        self.assertEqual(self.row["resolution_status"], "RESOLVED")
        self.assertNotIn("skill_retry_status", self.row)

    def test_tail_first_is_skipped(self):
        self.row["sale_phase"] = "SORT"
        self.step(SaleScreen("INVENTORY", cells=(cell("slowpoketail", 90, 1445, 1844),
                                                 cell("pureoil", 55, 1757, 1844)), **SORTED))
        self.assertEqual(self.e.io.taps, [(1757, 1844, False)])
        self.assertEqual(self.row["sale_item"], "pureoil")

    def test_unknown_cell_refuses(self):
        self.row["sale_phase"] = "SORT"
        self.step(SaleScreen("INVENTORY", cells=(cell("?", 90, 1, 1), cell("pureoil", 55, 2, 2)), **SORTED))
        self.assertFalse(self.e.io.taps)
        self.assertIn("拒絕", self.row["sale_skip_reason"])

    def test_triggered_sale_does_not_need_exactly_800(self):
        self.row["sale_phase"] = "SORT"
        self.step(SaleScreen("INVENTORY", cells=(cell("pureoil", 55, 1445, 1844),),
                             **dict(SORTED, capacity=(795, 800))))
        self.assertEqual(self.e.io.taps, [(1445, 1844, False)])
        self.assertNotIn("space_before_sale", self.row)

    def test_other_capacity_supported_and_invalid_zero_capacity_refuses(self):
        # v28d (2026-12-10 使用者最新明確規則 3.1 / 5.4 / 10.1 #4)：
        # 容量上限不得固定寫死為 800（例如 900/900 必須正常支援出售），僅不合理容量（如 0/0）才拒絕出售。
        self.row["sale_phase"] = "SORT"
        self.step(SaleScreen("INVENTORY", cells=(cell("pureoil", 55, 1445, 1844),),
                             **dict(SORTED, capacity=(900, 900))))
        self.assertEqual(self.e.io.taps, [(1445, 1844, False)])
        self.assertEqual(self.row["before_capacity"], 900)

        self.e.io.taps.clear()
        self.row.update(sale_phase="SORT", sale_item=None)
        self.step(SaleScreen("INVENTORY", cells=(cell("pureoil", 55, 1445, 1844),),
                             **dict(SORTED, capacity=(0, 0))))
        self.assertFalse(self.e.io.taps)

    def test_default_quantity_other_than_one_is_cancelled(self):
        self.row.update(sale_phase="ITEM", sale_item="pureoil", before_count=65)
        self.step(SaleScreen("QUANTITY", {"plus10": (2274, 1725), "cancel": (1634, 2018)}, selected_item="pureoil",
                             quantity=10, quantity_max=65, remaining=55))
        self.assertEqual(self.e.io.taps, [(1634, 2018, False)])

    def test_without_the_skill_block_record_nothing_is_sold(self):
        self.row.pop("skill_blocked")
        self.step(SaleScreen("CAMP", {"menu": (1920, 2276)}))
        self.assertFalse(self.e.io.taps)

    def test_cycle_cap_stops_and_blocks_the_helper_for_a_while(self):
        # v24 (#5): 取消每循環 6 次出售上限與 30 分鐘封鎖；即使已賣 8 次仍可繼續賣，
        # 且若未出售（例如通知未確認）回營即釋放索引，不再寫入 blocked_since。
        self.assertIsNone(SALE_CYCLE_LIMIT)
        for n in range(8):
            self.e.account["bag_events"][str(n)] = dict(sale_cycle="run", sale_intent_at="2025-01-01T00:00:00+08:00")
        self.step(SaleScreen("CAMP", {"menu": (1920, 2276)}))
        self.assertEqual(self.e.io.taps, [(1920, 2276, False)])
        self.assertEqual(self.row["sale_phase"], "MENU")
        # 驗證未出售結束回營時不再設 30 分鐘封鎖
        self.row.update(sale_phase="RETURN", sale_skip_reason="測試拒賣")
        self.step(SaleScreen("CAMP"))
        self.assertIsNone(self.e.account["active_bag_event_id"])
        self.assertIsNone(self.row.get("blocked_since"))
        self.assertEqual(self.row.get("resolution_status"), "SKIPPED")

    def test_landscape_menu_taps_bag_directly_without_scroll(self):
        # v23d (2026-12-04): 橫向主選單不需向上捲動，直接點擊「包包」。
        self.row.update(sale_phase="MENU")
        scrolls = []
        self.e.io.scroll_ingredients = lambda frame, a, b: scrolls.append((a, b))
        self.step(SaleScreen("MENU", {"close": (1910, 2314), "bag": (1608, 2117)}))
        self.assertEqual(scrolls, [])
        self.assertEqual(self.e.io.taps[-1], (1608, 2117, False))
        self.assertEqual(self.row["sale_phase"], "BAG")

    def test_landscape_audit_taps_bag_directly_without_scroll(self):
        # v23d (2026-12-04): 實機查帳（AUDIT）於未捲動橫向主選單同樣直接點擊「包包」。
        self.row.update(sale_phase="AUDIT", sale_budget_reserved=True, sale_submission_status="SUBMITTED",
                        audit_attempts=1, audit_steps=0)
        scrolls = []
        self.e.io.scroll_ingredients = lambda frame, a, b: scrolls.append((a, b))
        self.step(SaleScreen("MENU", {"close": (1910, 2314), "bag": (1608, 2117)}))
        self.assertEqual(scrolls, [])
        self.assertEqual(self.e.io.taps[-1], (1608, 2117, False))
        self.assertEqual(self.row["sale_phase"], "AUDIT")

    def test_hourly_cap(self):
        # v24 (#5): 取消每小時 6 次出售上限，1 小時內即使已賣 8 次仍持續出售。
        from datetime import datetime
        import patrol_guard as guard
        self.assertIsNone(SALE_HOURLY_LIMIT)
        stamp = datetime.now(guard.TZ).isoformat()
        for n in range(8):
            self.e.account["bag_events"]["h%d" % n] = dict(sale_intent_at=stamp)
        self.step(SaleScreen("CAMP", {"menu": (1920, 2276)}))
        self.assertEqual(self.e.io.taps, [(1920, 2276, False)])
        self.assertEqual(self.row["sale_phase"], "MENU")


class EngineSide(unittest.TestCase):
    def engine(self):
        e = FakeEngine(event(kind="A", phase=None, event_id="A-0"))
        e.account["cmd_ingredient_blocked"] = None
        e.io.adapter.landscape = True
        e.cycle_id = "run"
        e.own_trigger = "BODY"
        e.cp.update(last_target={"kind": "help", "label": "helper"})
        e.io.notify = lambda kind: "submitted"
        return e

    def test_bag_b_opens_a_sale_event(self):
        e = self.engine()
        Engine._bag(e, EventStep("BAG_B"), "frame")
        eid = e.account["active_bag_event_id"]
        row = e.account["bag_events"][eid]
        self.assertTrue(row["skill_blocked"])
        self.assertEqual(row["sale_phase"], "DISMISS")
        self.assertEqual(row["prompt_evidence"], "skill_bag_full_landscape_20261204")
        self.assertEqual(row["notification"]["status"], "submitted")

    def test_refused_helper_does_not_swallow_another_prompt(self):
        import patrol_guard as guard
        e = self.engine()
        def prompt():
            Engine._bag(e, EventStep("BAG_B"), "frame")
            return e.account["active_bag_event_id"]
        first = prompt()
        old = e.account["bag_events"][first]
        old.update(sale_phase=None, sale_skip_reason="preview", blocked_since=guard.now())
        self.assertEqual(prompt(), first)
        e.cp["last_target"]["label"] = "heracross"
        second = prompt()
        self.assertNotEqual(first, second)
        self.assertEqual(prompt(), second)
        row = e.account["bag_events"][second]
        self.assertEqual((row["sale_phase"],row["blocked_helper"]), ("DISMISS","heracross"))
        # v24 (#5): 取消 30 分鐘封鎖，_prior_helper_blocked 永遠回傳 False。
        self.assertFalse(Engine._prior_helper_blocked(row, "helper"))
        self.assertEqual(old["sale_skip_reason"], "preview")
        row.update(sale_phase=None, sale_skip_reason="preview", blocked_since=guard.now())
        e.cp["last_target"]["label"] = "helper"
        # v24 (#5): 取消 30 分鐘封鎖後，原 helper 再次觸發可正常開新事件，不再被舊紀錄阻擋。
        third = prompt()
        self.assertNotEqual(third, second)
        self.assertFalse(Engine._prior_helper_blocked(row, "helper"))

    def test_never_replace_pending_or_reserved_b(self):
        import patrol_guard as guard
        for fields in (dict(sale_phase="RETURN"),dict(sale_budget_reserved=True),
                       dict(sale_submission_status="SALE_UNCERTAIN"),dict(sale_intent_at=guard.now())):
            e = self.engine()
            Engine._bag(e, EventStep("BAG_B"), "frame")
            first = e.account["active_bag_event_id"]
            old = e.account["bag_events"][first]
            old.update(sale_phase=None, sale_skip_reason="preview", blocked_since=guard.now())
            old.update(fields)
            e.cp["last_target"]["label"] = "heracross"
            Engine._bag(e, EventStep("BAG_B"), "frame")
            self.assertEqual(e.account["active_bag_event_id"], first)

    def test_refill_repeats_with_a_new_event(self):
        e = self.engine()
        Engine._bag(e, EventStep("BAG_B"), "frame")
        first = e.account["active_bag_event_id"]
        e.account["bag_events"][first].update(sale_phase=None, resolution_status="RESOLVED",
                                              sale_submission_status="CONFIRMED")
        e.account["active_bag_event_id"] = None
        Engine._bag(e, EventStep("BAG_B"), "frame")
        second = e.account["active_bag_event_id"]
        self.assertNotEqual(first, second)
        self.assertEqual(e.account["bag_events"][second]["sale_phase"], "DISMISS")

    def test_dismissing_the_prompt_drops_the_owed_sweep(self):
        e = Engine.__new__(Engine)
        state = {"run": {}, "cp": {}, "account": {"bag_events": {"B-1": {"sale_phase": "DISMISS"}},
                                                    "active_bag_event_id": "B-1"}}

        @contextmanager
        def update():
            yield state["run"], state["cp"], state["account"], {}

        step = EventStep("BAG_B", (1920, 1421), reason="B", native=True)
        e.own_trigger = "BODY"
        e.events = SimpleNamespace(popup=lambda frame, trigger: step)
        e._state = lambda: (state["run"], state["cp"], state["account"])
        e._update = update
        e._bag = lambda b, frame: "B"
        e._exit_page = lambda frame, b, reader: None
        e.io = SimpleNamespace(wait=lambda s: None)
        e.pending_sweep = {"label": "helper", "point": [1, 1], "at": 0, "skill": True}
        e.skill_return = True
        e.skill_started = 1.0
        message = Engine._popup(e, "f1", "f2")
        self.assertIn("關閉", message)
        self.assertIsNone(e.pending_sweep)
        self.assertFalse(e.skill_return)
        self.assertEqual(state["account"]["bag_events"]["B-1"]["sale_phase"], "OPEN")


if __name__ == "__main__":
    unittest.main()
