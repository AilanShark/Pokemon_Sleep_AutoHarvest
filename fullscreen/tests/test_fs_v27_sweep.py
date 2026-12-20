"""v26d tracks c6d9a48a / 9fe0a668: one lost row cannot fulfil a help tap."""
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from test_fs_skill_sweep_redo import FakeIO, engine, grid, tap_pending, VIEW, geo
import sleep_cmd
import sleep_loop
import test_fs_immediate as immediate
import test_sleep_loop as base
import test_fs_skill_blocked_sale as sale


class DurableSweep(unittest.TestCase):
    def setUp(self):
        self.case = immediate.ImmediateTests("test_skill_must_relocate_first")
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.e = self.case.engine
        self.case.tap_bubble(self.case.target, base.scene(camp=False))
        self.cycle = self.e.cycle_id

    def checkpoint(self):
        return self.case.case.data["runs"][self.cycle]["cmd_checkpoint"]

    def test_submitted_tap_is_recorded_without_replay_coordinates(self):
        owed = self.checkpoint()["pending_sweep"]
        self.assertEqual(owed["track"], self.e.pending_sweep["track"])
        self.assertTrue(owed["tap_ack"])
        self.assertFalse({"view", "point", "owner_box"} & owed.keys())
        self.e.skill_return = False
        stable = base.scene()
        self.e._pending_sweep(stable, stable, stable)
        self.assertNotIn("pending_sweep", self.checkpoint())

    def test_suspend_transfers_obligation_once_and_rescans(self):
        self.e.suspend("USER_PAUSE")
        cp = self.checkpoint()
        self.assertNotIn("pending_sweep", cp)
        self.assertEqual(cp["deferred_collection"][-1]["kind"], "sweep_residual")
        self.assertIsNone(self.e.pending_sweep)
        self.case.phone.frame = base.scene()
        self.e.start()
        with patch.object(self.e, "_social_due", return_value="schedule not under test"):
            self.e.step()
        self.assertEqual(self.checkpoint()["sweep_rescans"][-1]["result"], "RESCANNED_UNCONFIRMED")
        self.assertEqual(len(self.checkpoint()["sweep_rescans"]), 1)
        self.assertFalse(self.case.phone.sweeps)

    def test_crash_reconciliation_preserves_only_residual(self):
        cp = self.checkpoint()
        self.e._reconcile_page_checkpoint(cp, True, None)
        self.e._reconcile_page_checkpoint(cp, True, None)
        self.assertIsNone(self.e.pending_sweep)
        self.assertEqual(len(cp["deferred_collection"]), 1)
        self.assertNotIn("point", cp["deferred_collection"][0])
        self.assertFalse(self.case.phone.sweeps)

    def test_unacknowledged_tap_does_not_replay(self):
        cp = {"intent": {"kind": "help", "status": "PLANNED", "track": "t"}}
        self.e._reconcile_page_checkpoint(cp, True, None)
        self.assertEqual(cp["deferred_collection"][0]["track"], "t")
        self.assertNotIn("tap_ack", cp["deferred_collection"][0])
        self.assertFalse(self.case.phone.sweeps)

    def test_expired_pending_must_not_use_stable_image_to_send(self):
        self.e.pending_sweep["at"] -= sleep_loop.PENDING_SWEEP_SECONDS + 1
        self.e.skill_return = False
        stable = base.scene()
        with self.assertRaisesRegex(sleep_loop.EngineBlocked, "PROTECTED_REGION_UNCERTAIN"):
            self.e._pending_sweep(stable, stable, stable)
        self.assertFalse(self.case.phone.sweeps)

    def test_manual_wait_invalidates_input_only(self):
        self.e.enter_manual_wait("TRANSLATED")
        self.assertIsNone(self.e.pending_sweep)
        self.assertEqual(self.checkpoint()["manual_recovery"]["phase"], "WAITING")
        self.assertEqual(self.checkpoint()["deferred_collection"][-1]["kind"], "sweep_residual")
        self.assertFalse(self.case.phone.sweeps)

    def test_reentry_does_not_reuse_screen(self):
        self.e.game_restarted()
        self.assertIsNone(self.e.pending_sweep)
        self.assertEqual(self.checkpoint()["deferred_collection"][-1]["kind"], "sweep_residual")
        self.assertFalse(self.case.phone.sweeps)

    def test_skill_bag_block_closes_obligation_without_retry(self):
        e = sale.EngineSide("test_bag_b_opens_a_sale_event").engine()
        e.cp["pending_sweep"] = self.checkpoint()["pending_sweep"]
        e.pending_sweep = self.e.pending_sweep
        sleep_loop.Engine._bag(e, sale.EventStep("BAG_B"), "frame")
        self.assertNotIn("pending_sweep", e.cp)
        self.assertIsNone(e.pending_sweep)
        self.assertTrue(e.account["active_bag_event_id"])


class SweepCoverage(unittest.TestCase):
    def run_plan(self, sent, planned=16, blocked=False, subset=False, initial_single=False, redo=0):
        io = FakeIO(sent)
        e = engine(io)
        tap_pending(e, "helper")
        e.pending_sweep["redo_count"] = redo
        plan = grid()[:planned // 2] + grid()[8:8 + planned // 2]
        e._model_grid = lambda *args: (plan, 32, (2300, 1000, 2900, geo.to_virtual((0, 1486))[1]))
        if initial_single:
            e._safe_sweep_points = lambda v, ps: [p for p in ps if p[1] == plan[0][1]]
        original = io.sweep

        def send(frame, points, interval):
            n = original(frame, points, interval)
            if subset:
                io.sweep_sent = points[:4] + points[8:12]
            e._sweep_blocked = blocked
            return n

        io.sweep = send
        e._sweep("frame", VIEW, "helper", (2600, 1500), immediate=True)
        return e, e.state["cp"]["sweeps"][-1]

    def test_lost_row_without_adapter_flag_still_owes_full_redo(self):
        for got, planned in ((4, 12), (8, 16), (9, 16)):
            with self.subTest(sent=got):
                e, row = self.run_plan(got, planned)
                self.assertEqual(row["result"], "INTERRUPTED")
                self.assertEqual(row["planned"], planned)
                self.assertEqual(row["sent"], got)
                self.assertEqual(e.pending_sweep["redo_count"], 1)
                self.assertEqual(e.pending_sweep["view"].name, "pre-tap")

    def test_masked_points_with_two_valid_rows_do_not_cause_replay(self):
        e, row = self.run_plan(8, subset=True)
        self.assertEqual(row["result"], "SAFE_SUBSET")
        self.assertIsNone(e.pending_sweep)

    def test_initial_single_safe_row_is_not_reported_as_two(self):
        e, row = self.run_plan(8, initial_single=True)
        self.assertEqual(row["result"], "UI_PARTIAL")
        self.assertEqual(len(e.io.calls), 1)
        self.assertIsNone(e.pending_sweep)

    def test_bag_block_does_not_schedule_sweep(self):
        e, row = self.run_plan(8, blocked=True)
        self.assertEqual(row["result"], "BAG_BLOCKED")
        self.assertIsNone(e.pending_sweep)
        self.assertIsNone(e.last_help_sweep)

    def test_lost_row_redo_limit_preserved(self):
        e, row = self.run_plan(8, redo=2)
        self.assertEqual(row["result"], "INTERRUPTED")
        self.assertIsNone(e.pending_sweep)
        self.assertIsNone(e.last_help_sweep)


class PhoneRowGate(unittest.TestCase):
    def exercise(self, safe_counts=(8, 8), after=False, lose_at=None):
        p = sleep_cmd.Phone.__new__(sleep_cmd.Phone)
        frame = object()
        p.frames = [(frame, None)]
        p.owns_input = True
        p.manual_wait = False
        p.metrics = {"inputs": 0}
        p.input_serial = 0
        p.last_capture_at = time.monotonic()
        p.rule_hash = "h"
        p.sweep_ready_frame = frame
        p.adapter = NS(to_native=geo.to_native, input_args=lambda: [])
        def poll():
            if p.input_serial == lose_at:
                p.owns_input = False
        p.controls = NS(poll=poll, wait=lambda s: None)
        p.status = lambda: None
        p.check_safe_zone = lambda points: None
        p.capture = object
        counts = iter(safe_counts)
        p.before_sweep = lambda current, planned: planned[:next(counts)]
        p.after_sweep_row = lambda points: after
        with patch.object(sleep_cmd, "validate_fresh"), \
                patch.object(sleep_cmd.guard, "adb") as adb, \
                patch.object(sleep_cmd.guard, "owner_paths", return_value=[]), \
                patch.object(sleep_cmd.guard, "rules", return_value={"sha256": "h"}):
            sent = p.sweep(frame, grid(), 0.0)
        self.assertEqual(adb.call_count, sent)
        self.assertEqual(len(p.sweep_sent), sent)
        return sent, p.sweep_interrupted

    def test_refused_second_row(self):
        sent, reason = self.exercise((8, 1))
        self.assertEqual(sent, 8)
        self.assertTrue(reason)

    def test_first_row_refused_no_second_row_alone(self):
        self.assertEqual(self.exercise((1, 8))[0], 0)

    def test_probe_interrupts_remaining_row(self):
        sent, reason = self.exercise(after=True)
        self.assertEqual(sent, 8)
        self.assertTrue(reason)

    def test_lost_control_never_finishes_row(self):
        sent, reason = self.exercise(lose_at=3)
        self.assertEqual(sent, 3)
        self.assertTrue(reason)

    def test_one_point_avoided_per_row(self):
        self.assertEqual(self.exercise((7, 7)), (14, None))

    def test_native_hud_mask_removes_whole_second_row(self):
        with patch.object(geo, "in_hud_native", side_effect=lambda p, margin: p[1] == 1596):
            sent, reason = self.exercise()
        self.assertEqual(sent, 8)
        self.assertTrue(reason)
