"""v18 (2026-12-03 10:40 user rule): an open sale (SALE_UNCERTAIN / SUBMITTED)
is verified on the live screen and never stops the program.

Live cause (2026-12-03 06:12): the game's 「完成／出售食材，獲得了夢之碎片」
receipt names no ingredient, so it was read as UNKNOWN; VERIFY waited until
LOAD_STAGE_TIMEOUT, the static receipt was then taken for a frozen game and the
game was force-restarted, and back at the camp the open sale raised
SALE_UNCERTAIN (exit 2) on that run and on every restart (10:28, 10:29, 10:33)."""
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import patrol_guard as guard  # noqa: E402
import sleep_cmd  # noqa: E402
import sleep_events as ev  # noqa: E402
import sleep_loop  # noqa: E402
import sleep_sale  # noqa: E402
import sleep_sale_flow as sf  # noqa: E402
from sleep_sale import InventoryItem, SaleScreen  # noqa: E402

SAMPLES = ROOT / "patrol_data/datasets/popups_and_events/bag_sale_20261203"
CAMP = SimpleNamespace(camp=True)
PAGE = SimpleNamespace(camp=False)


class FakeIO:
    def __init__(self):
        self.adapter = SimpleNamespace(virtual=True)
        self.taps = []

    def native_for(self, frame):
        return frame

    def tap_native(self, frame, x, y, transaction=False):
        self.taps.append((x, y, transaction))

    def evidence(self, frame, label):
        return "proof-" + label

    def wait(self, seconds):
        pass


class FakeEngine:
    def __init__(self, events):
        self.account = {"bag_events": {e["event_id"]: e for e in events}}
        for e in events:
            self.account["active_bag_event_id" if e["kind"] == "B" else "cmd_ingredient_blocked"] = e["event_id"]
        self.cp, self.run = {}, {}
        self.io = FakeIO()
        self.own_trigger = ""
        self.halts = []

    @contextmanager
    def _update(self):
        yield self.run, self.cp, self.account, {}

    def _state(self):
        return self.run, self.cp, self.account

    def _bounded_wait(self, frame, key, reason):
        self.halts.append(reason)
        return reason


class FakeReader:
    def __init__(self, screen):
        self.current = screen

    def screen(self, frame, camp_ready=False):
        return self.current


def open_sale(kind="B", phase="VERIFY", status="SUBMITTED", **extra):
    """The 06:12 record: 11 純粹油 of 66, bag 800/800, budget reserved."""
    row = {"event_id": kind + "-1", "kind": kind, "sale_phase": phase, "notification": {"status": "submitted"},
           "sale_budget_total": 11, "sale_budget_reserved": True, "sale_submission_status": status,
           "sale_item": "pureoil", "sale_quantity": 11, "before_used": 800, "before_capacity": 800,
           "before_count": 66, "sale_intent_at": guard.now(), "opened_at": guard.now()}
    row.update(extra)
    return row


def inventory(used, cells, cap=800):
    return SaleScreen("INVENTORY", {"back": (209, 3326)}, capacity=(used, cap),
                      cells=tuple(InventoryItem(k, n, (212 + 330 * i, 1987)) for i, (k, n) in enumerate(cells)),
                      sort_label="按持有數", descending=True, at_top=True)


GENERIC_RECEIPT = SaleScreen("RECEIPT", {"ok": (720, 2141)}, reason="遊戲回執")


class Base(unittest.TestCase):
    def flow(self, screen, *events):
        engine = FakeEngine(events)
        return engine, sf.SaleFlow(engine, reader=FakeReader(screen))

    def row(self, e, eid="B-1"):
        return e.account["bag_events"][eid]


@unittest.skipUnless((SAMPLES / "receipt_061227_native_1440x3440.png").exists(), "receipt sample missing")
class RealReceiptTests(unittest.TestCase):
    def test_game_receipt_without_item_name_is_a_receipt(self):
        import cv2
        import numpy as np
        try:
            reader = sleep_sale.SaleReader()
            frame = cv2.imdecode(np.fromfile(str(SAMPLES / "receipt_061227_native_1440x3440.png"), np.uint8),
                                 cv2.IMREAD_COLOR)
            screen = reader.screen(frame, camp_ready=False)
        except ev.OcrUnavailable as exc:  # pragma: no cover
            raise unittest.SkipTest(str(exc))
        self.assertEqual(screen.kind, "RECEIPT")
        self.assertIn("ok", screen.buttons)
        x, y = screen.buttons["ok"]
        self.assertTrue(500 < x < 940 and 2000 < y < 2250, screen.buttons)


class Reproduce1028Tests(Base):
    def test_reentry_with_open_sale_audits_instead_of_stopping(self):
        e, flow = self.flow(SaleScreen("CAMP", {"menu": (710, 3313)}), open_sale())
        message = flow.on_camp_after_reentry(self.row(e))
        self.assertEqual(self.row(e)["sale_phase"], "AUDIT")
        self.assertEqual(self.row(e)["audit_attempts"], 1)
        self.assertIn("不重送", message)
        self.assertEqual(e.io.taps, [])                      # no input in the re-entry hook
        flow.step(self.row(e), "f1", CAMP, "f2", CAMP)        # was: EngineBlocked SALE_UNCERTAIN
        self.assertEqual(e.io.taps, [(710, 3313, False)])

    def test_verify_without_live_commit_audits(self):
        e, flow = self.flow(SaleScreen("CAMP", {"menu": (710, 3313)}), open_sale())
        flow.step(self.row(e), "f1", CAMP, "f2", CAMP)
        self.assertEqual(self.row(e)["sale_phase"], "AUDIT")
        self.assertEqual(e.halts, [])

    def test_restart_mid_flow_with_reserved_budget_audits(self):
        e, flow = self.flow(SaleScreen("CAMP", {"menu": (710, 3313)}), open_sale(phase="QUANTITY"))
        flow.step(self.row(e), "f1", CAMP, "f2", CAMP)
        self.assertEqual(self.row(e)["sale_phase"], "AUDIT")


class AuditNavigationTests(Base):
    def run_screen(self, screen, expected_tap):
        e, flow = self.flow(screen, open_sale(phase="AUDIT", audit_attempts=1))
        flow.step(self.row(e), "f1", PAGE, "f2", PAGE)
        self.assertEqual(e.io.taps, [expected_tap])
        self.assertEqual(self.row(e)["sale_phase"], "AUDIT")
        return e

    def test_menu_bag_and_ingredient_tab(self):
        self.run_screen(SaleScreen("MENU", {"bag": (720, 1500), "close": (720, 3300)}), (720, 1500, False))
        self.run_screen(SaleScreen("BAG", {"ingredients": (250, 440)}), (250, 440, False))

    def test_open_sale_sheet_is_cancelled_never_committed(self):
        sheet = SaleScreen("CONFIRM", {"commit": (1016, 2592), "cancel": (414, 2590)},
                           selected_item="pureoil", quantity=11, quantity_max=55, remaining=44)
        e = self.run_screen(sheet, (414, 2590, False))
        self.assertFalse(any(t[2] for t in e.io.taps))

    def test_unknown_screens_are_bounded_without_a_stop(self):
        e, flow = self.flow(SaleScreen("UNKNOWN"), open_sale(phase="AUDIT", audit_attempts=1))
        for _ in range(sf.SALE_AUDIT_STEPS):
            flow.step(self.row(e), "f1", PAGE, "f2", PAGE)
        self.assertEqual(self.row(e)["sale_phase"], "AUDIT")
        flow.step(self.row(e), "f1", PAGE, "f2", PAGE)
        row = self.row(e)
        self.assertEqual((row["sale_phase"], row["sale_submission_status"]), ("RETURN", "UNVERIFIED"))
        self.assertEqual(e.halts, [])
        self.assertEqual(e.io.taps, [])

    def test_third_audit_closes_as_unverified(self):
        e, flow = self.flow(SaleScreen("CAMP"), open_sale(audit_attempts=sf.SALE_AUDIT_LIMIT))
        flow.on_camp_after_reentry(self.row(e))
        row = self.row(e)
        self.assertEqual((row["sale_phase"], row["sale_submission_status"], row["sale_budget_reserved"]),
                         ("RETURN", "UNVERIFIED", False))


class AuditDecisionTests(Base):
    def decide(self, screen, **extra):
        e, flow = self.flow(screen, open_sale(phase="AUDIT", audit_attempts=1, **extra))
        message = flow.step(self.row(e), "f1", PAGE, "f2", PAGE)
        self.assertEqual(e.io.taps, [])
        return e, self.row(e), message

    def test_item_count_down_by_eleven_confirms(self):
        _, row, message = self.decide(inventory(789, [("tastymushroom", 59), ("slowpoketail", 58), ("pureoil", 55)]))
        self.assertEqual((row["sale_submission_status"], row["sale_result_basis"], row["sale_phase"]),
                         ("CONFIRMED", "audit-count", "RETURN"))
        self.assertEqual(row["observed_item_count_after"], 55)
        self.assertIn("已核對出售 11 個", message)

    def test_space_freed_confirms_when_item_not_visible(self):
        _, row, _ = self.decide(inventory(789, [("tastymushroom", 59)]))
        self.assertEqual((row["sale_submission_status"], row["sale_result_basis"]), ("CONFIRMED", "audit-space"))

    def test_unchanged_bag_and_item_is_not_applied_and_cools_down(self):
        e, row, message = self.decide(inventory(800, [("pureoil", 66), ("tastymushroom", 59)]))
        self.assertEqual((row["sale_submission_status"], row["sale_budget_reserved"], row["audit_result"]),
                         ("NOT_APPLIED", False, "NOT_APPLIED"))
        self.assertIn("不重送", message)
        until = datetime.fromisoformat(row["sale_retry_after"])
        self.assertGreater(until, datetime.now(guard.TZ) + timedelta(seconds=sf.SALE_RETRY_COOLDOWN_SECONDS - 30))
        # a new full-bag event inside the cool-down sells nothing
        new = {"event_id": "A-2", "kind": "A", "sale_phase": "OPEN", "notification": {"status": "submitted"},
               "sale_budget_total": 11, "sale_budget_reserved": False, "sale_submission_status": "NOT_SUBMITTED"}
        e.account["bag_events"]["A-2"] = new
        e.account["cmd_ingredient_blocked"] = "A-2"
        flow = sf.SaleFlow(e, reader=FakeReader(SaleScreen("CAMP", {"menu": (710, 3313)})))
        flow.step(new, "f1", CAMP, "f2", CAMP)
        self.assertEqual(e.io.taps, [])
        self.assertEqual(new["sale_phase"], "RETURN")
        self.assertIn("冷卻", new["sale_skip_reason"])

    def test_still_full_and_item_unread_is_unverified(self):
        _, row, _ = self.decide(inventory(800, [("tastymushroom", 59)]))
        self.assertEqual((row["sale_submission_status"], row["sale_budget_reserved"]), ("UNVERIFIED", False))

    def test_receipt_during_audit_confirms(self):
        _, row, _ = self.decide(GENERIC_RECEIPT)
        self.assertEqual((row["sale_submission_status"], row["sale_result_basis"]), ("CONFIRMED", "receipt"))
        self.assertEqual(row["available_space"]["used"], 789)


class LiveVerifyTests(Base):
    def test_generic_receipt_after_commit_confirms_then_ok(self):
        e, flow = self.flow(GENERIC_RECEIPT, open_sale())
        flow.live_commit = "B-1"
        flow.step(self.row(e), "f1", PAGE, "f2", PAGE)
        self.assertEqual(self.row(e)["sale_submission_status"], "CONFIRMED")
        flow.step(self.row(e), "f1", PAGE, "f2", PAGE)        # RETURN: OK on the receipt
        self.assertEqual(e.io.taps, [(720, 2141, False)])

    def test_unmatched_screens_after_commit_switch_to_audit_not_timeout(self):
        e, flow = self.flow(SaleScreen("UNKNOWN"), open_sale())
        flow.live_commit = "B-1"
        for _ in range(sf.VERIFY_LOOKS):
            flow.step(self.row(e), "f1", PAGE, "f2", PAGE)
        self.assertEqual(self.row(e)["sale_phase"], "AUDIT")
        self.assertEqual(e.halts, [])
        self.assertEqual(e.io.taps, [])


class FinishTests(Base):
    def test_b_unverified_finish_clears_event_and_continues(self):
        e, flow = self.flow(SaleScreen("CAMP"), open_sale(phase="RETURN", status="UNVERIFIED",
                                                          sale_budget_reserved=False, audit_result="UNVERIFIED"))
        message = flow.step(self.row(e), "f1", CAMP, "f2", CAMP)
        self.assertIsNone(e.account.get("active_bag_event_id"))
        self.assertEqual(self.row(e)["resolution_status"], "AUDIT_UNVERIFIED")
        self.assertIn("繼續巡場", message)

    def test_a_not_applied_block_can_expire(self):
        # v24 (#5): NOT_APPLIED 回營立即釋放 cmd_ingredient_blocked（不設 30 分鐘封鎖）；
        # 若舊版資料曾殘留封鎖，_expire_bag_blocks 仍會立即解除。
        e, flow = self.flow(SaleScreen("CAMP"), open_sale(kind="A", phase="RETURN", status="NOT_APPLIED",
                                                          sale_budget_reserved=False, audit_result="NOT_APPLIED"))
        flow.step(self.row(e, "A-1"), "f1", CAMP, "f2", CAMP)
        self.assertIsNone(e.account["cmd_ingredient_blocked"])
        self.assertEqual(self.row(e, "A-1")["resolution_status"], "AUDIT_NOT_APPLIED")
        # 驗證舊版殘留封鎖仍可由 _expire_bag_blocks 立即清除
        e.account["cmd_ingredient_blocked"] = "A-1"
        self.row(e, "A-1")["blocked_since"] = guard.now()
        engine = sleep_loop.Engine.__new__(sleep_loop.Engine)
        engine.cycle_id = "c"
        engine.io = mock.Mock()
        engine._update = e._update
        self.assertTrue(engine._expire_bag_blocks(e.account))
        self.assertIsNone(e.account["cmd_ingredient_blocked"])


class ConfirmMismatchTests(Base):
    def test_mismatch_cancels_instead_of_stopping(self):
        row = open_sale(kind="A", phase="QUANTITY", status="NOT_SUBMITTED", sale_budget_reserved=False,
                        sale_quantity=None)
        sheet = SaleScreen("CONFIRM", {"commit": (1016, 2592), "cancel": (414, 2590)},
                           selected_item="pureoil", quantity=11, quantity_max=60, remaining=49)   # held != 66
        e, flow = self.flow(sheet, row)
        flow.step(self.row(e, "A-1"), "f1", PAGE, "f2", PAGE)
        self.assertEqual(e.io.taps, [(414, 2590, False)])
        self.assertEqual(self.row(e, "A-1")["sale_phase"], "RETURN")
        self.assertEqual(self.row(e, "A-1")["sale_submission_status"], "NOT_SUBMITTED")


class RecoveryCodeTests(unittest.TestCase):
    def test_sale_uncertain_is_resumed_and_reset_eligible(self):
        exc = sleep_loop.EngineBlocked("SALE_UNCERTAIN：出售額度已保留，須核對上次提交結果")
        plan = sleep_cmd.recovery_plan(exc, sleep_cmd.AutoResume(), sleep_cmd.AutoResume(codes=()))
        self.assertEqual(plan, "resume")
        self.assertTrue(sleep_cmd.reset_eligible(exc))


class ReentryClosestViewTests(unittest.TestCase):
    """11:01 live: after an in-cycle game reopen the closest camp view (no island
    match) halted with UNSUPPORTED_CAMP_SCENE before the re-entry zoom."""

    def engine(self, cp):
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e.cycle_id, e.token = "c", "t"
        e._auto_zoom = None
        e.io = mock.Mock()
        e.zoom_pending = False
        e._state = lambda: ({"cmd_owner": "t"}, cp, {})
        e._expected_transition = lambda cp_, account: True
        e._first_observation = lambda: (0.0, "f1", SimpleNamespace(camp=False))
        view = SimpleNamespace(scene_status="UNSUPPORTED_CAMP_SCENE", hud_verified=True, camp=False)
        e._capture = lambda: ("f2", view)
        e._halt = mock.Mock(side_effect=sleep_loop.EngineBlocked("UNSUPPORTED_CAMP_SCENE：halt"))
        return e

    def test_fullscreen_reentry_refuses_an_uncalibrated_scene_before_pinch(self):
        import sleep_zoom
        e = self.engine({"game_reentry": {"phase": "LOAD"}})
        # FullScreen F.27 requires a verified, calibrated camera before a target pinch.
        with mock.patch.object(sleep_zoom, "_strip_pinch") as pinch, \
                self.assertRaisesRegex(sleep_loop.EngineBlocked, "UNSUPPORTED_CAMP_SCENE"):
            e._step_once()
        pinch.assert_not_called()
        e._halt.assert_called_once()

    def test_without_reentry_or_zoom_flag_still_halts(self):
        import sleep_zoom
        e = self.engine({})
        with mock.patch.object(sleep_zoom, "_strip_pinch") as pinch, \
                self.assertRaisesRegex(sleep_loop.EngineBlocked, "UNSUPPORTED_CAMP_SCENE"):
            e._step_once()
        pinch.assert_not_called()


class SuspendWaitStageTests(unittest.TestCase):
    def engine(self, cp):
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e.patrol_since = None
        e._auto_zoom = False
        e.io = SimpleNamespace()
        e.cycle_id = "c"
        e.session_id = "s"
        e.social_watch = None
        e.social_images = []

        @contextmanager
        def update():
            yield {}, cp, {}, {}
        e._update = update
        return e

    def test_load_stage_timeout_clears_the_spent_wait(self):
        cp = {"wait_stage": {"key": "sale-VERIFY", "count": 6, "started": 1.0}}
        self.engine(cp).suspend("LOAD_STAGE_TIMEOUT：等待兩張畫面確認食材包包或出售介面")
        self.assertEqual(cp["wait_stage"], {})

    def test_other_stops_keep_it(self):
        cp = {"wait_stage": {"key": "x", "count": 3, "started": 1.0}}
        self.engine(cp).suspend("PAUSED")
        self.assertEqual(cp["wait_stage"]["count"], 3)


if __name__ == "__main__":
    unittest.main()
