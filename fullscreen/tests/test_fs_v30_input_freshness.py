"""v30 verifies the age of the actual checked frame immediately before dispatch."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sleep_cmd as cmd
import sleep_vision


class FreshnessTests(unittest.TestCase):
    def setUp(self):
        self.clock = 100.0
        self.frame = np.zeros((80, 80, 3), np.uint8)
        self.io = Mock(manual_wait=False, owns_input=True, frames=[(self.frame, None)],
                       camp_harvest=True, last_capture_at=100.0, rule_hash="fixture",
                       metrics={"inputs": 0}, input_serial=0, last_tap_timing=None)
        self.io.adapter.input_args.return_value = []
        self.io.adapter.to_native.side_effect = lambda p: p
        self.io.adapter.to_native_path.side_effect = lambda p: p
        self.io.capture.side_effect = self.capture
        self.io.before_harvest.return_value = (10, 10)
        self.io.before_swipe.return_value = True
        self.enterContext(patch.object(cmd.time, "monotonic", side_effect=lambda: self.clock))
        self.enterContext(patch.object(cmd, "verify_snapshot"))
        self.enterContext(patch.object(cmd.guard, "rules", return_value={"sha256": "fixture"}))
        self.enterContext(patch.object(cmd.guard, "owner_paths", return_value=[]))
        self.enterContext(patch.object(sleep_vision, "tappable", return_value=True))
        self.enterContext(patch.object(sleep_vision, "in_action", return_value=True))
        self.enterContext(patch.object(cmd.geo, "in_safe_zone_native", return_value=True))
        self.enterContext(patch.object(cmd.geo, "in_hud_native", return_value=False))
        self.adb = self.enterContext(patch.object(cmd.guard, "adb"))

    def capture(self):
        self.io.last_capture_at = self.clock
        return self.frame

    def advance(self, seconds):
        self.clock += seconds

    def test_slow_status_prevents_both_fast_path_and_renewed_ordinary_tap(self):
        for needs_fresh_frame in (False, True):
            with self.subTest(needs_fresh_frame=needs_fresh_frame):
                self.io.last_capture_at = self.clock - (1 if needs_fresh_frame else 0)
                self.io.status.side_effect = lambda: self.advance(5.1)
                with self.assertRaises(cmd.FrameChanged):
                    cmd.Phone._input(self.io, self.frame, [(10, 10)])
                self.adb.assert_not_called()
                self.assertEqual(self.io.input_serial, 0)

    def test_late_swipe_coordinate_conversion_cannot_move_a_stale_frame(self):
        def slow_conversion(points):
            self.advance(5.1)
            return points
        self.io.adapter.to_native_path.side_effect = slow_conversion
        with self.assertRaises(cmd.FrameChanged):
            cmd.Phone._input(self.io, self.frame, [(20, 10), (20, 40)], duration=180)
        self.adb.assert_not_called()

    def test_exactly_five_seconds_may_send(self):
        self.io.status.side_effect = lambda: self.advance(5)
        cmd.Phone._input(self.io, self.frame, [(10, 10)])
        self.assertEqual(self.io.metrics["inputs"], 1)
        self.adb.assert_called_once()

    def test_sweep_returns_only_dispatched_points_when_row_expires(self):
        # v31: an expiring row first samples and re-checks the display. When that
        # check fails, only the points already dispatched are reported.
        self.io.sweep_ready_frame = self.frame
        checks = []
        def check(fr, p):
            checks.append(list(p))
            if len(checks) > 1:
                raise cmd.FrameChanged("STALE_FRAME：連點前營地或鏡頭已改變")
            return p
        self.io.before_sweep.side_effect = check
        self.io.controls.wait.side_effect = lambda _: self.advance(5.1)
        sent = cmd.Phone.sweep(self.io, self.frame, [(100, 100), (200, 100)], .18)
        self.assertEqual((sent, self.io.input_serial, self.io.sweep_sent), (1, 1, [(100, 100)]))
        self.assertEqual(checks, [[(100, 100), (200, 100)], [(200, 100)]])
        self.assertIn("STALE_FRAME", self.io.sweep_interrupted)
        self.adb.assert_called_once()

    def test_native_drop_batch_stops_at_the_first_expired_remaining_point(self):
        self.io.adapter.native = (3840, 2400)
        points = [(1000, cmd.NATIVE_DROP_ROWS[0] + 1), (1100, cmd.NATIVE_DROP_ROWS[0] + 1)]
        self.io.controls.wait.side_effect = lambda _: self.advance(5.1)
        sent = cmd.Phone.native_drop_taps(self.io, self.frame, points, lambda _: points)
        self.assertEqual((sent, self.io.input_serial), (1, 1))
        self.adb.assert_called_once()

    def test_native_inventory_and_sale_command_preparation_remain_inside_budget(self):
        self.io.adapter.virtual = True
        self.io.adapter.native = (80, 80)
        self.io.native_for.return_value = self.frame
        def slow_display_args():
            self.advance(5.1)
            return []
        self.io.adapter.input_args.side_effect = slow_display_args
        for transaction in (False, True):
            with self.subTest(transaction=transaction):
                with self.assertRaises(cmd.FrameChanged):
                    cmd.Phone.tap_native(self.io, self.frame, 15, 15, transaction=transaction)
                self.adb.assert_not_called()

    def test_pinch_command_assembly_is_included_before_age_gate(self):
        self.io.adapter.android_display, self.io.adapter.touch_device = 18, "fixture"
        def slow_command(*_):
            self.advance(5.1)
            return "fixture-gesture"
        self.io.adapter.pinch_command.side_effect = slow_command
        with patch.object(cmd.subprocess, "run", return_value=Mock(returncode=0)), self.assertRaises(cmd.FrameChanged):
            cmd.Phone._send_pinch_frames(self.io, [b"fixture"], [(1, 1), (4, 1)], [(2, 1), (3, 1)])
        self.assertFalse(any("fixture-gesture" in call.args for call in self.adb.call_args_list))
        self.io.adapter.pinch_release.assert_not_called()
        self.assertEqual(self.io.input_serial, 0)

