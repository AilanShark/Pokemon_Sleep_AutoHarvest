"""v31：水平連點在 5 秒鮮度到期前重新擷取並重做安全核對（2026-12-11／12 實機中斷 5/16、8/18 點）。

5 秒鮮度規則本身不變。所有程序與裝置皆為隔離替身。
"""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sleep_cmd as cmd
import sleep_loop as loop


class SweepRefresh(unittest.TestCase):
    def setUp(self):
        self.clock = 100.0
        self.frame = np.zeros((80, 80, 3), np.uint8)
        self.io = Mock(manual_wait=False, owns_input=True, frames=[(self.frame, None)], last_capture_at=100.0,
                       rule_hash="fixture", metrics={"inputs": 0}, input_serial=0, sweep_ready_frame=self.frame,
                       after_sweep_row=None)
        self.io.adapter.input_args.return_value = []
        self.io.adapter.to_native.side_effect = lambda p: p
        self.io.capture.side_effect = self.capture
        self.captures = 0
        self.enterContext(patch.object(cmd.time, "monotonic", side_effect=lambda: self.clock))
        self.enterContext(patch.object(cmd, "verify_snapshot"))
        self.enterContext(patch.object(cmd.guard, "rules", return_value={"sha256": "fixture"}))
        self.enterContext(patch.object(cmd.guard, "owner_paths", return_value=[]))
        self.enterContext(patch.object(cmd.geo, "in_safe_zone_native", return_value=True))
        self.enterContext(patch.object(cmd.geo, "in_hud_native", return_value=False))
        self.adb = self.enterContext(patch.object(cmd.guard, "adb"))

    def capture(self):
        self.captures += 1
        self.io.last_capture_at = self.clock
        return self.frame

    def sweep(self, points, *, tap_seconds):
        self.io.controls.wait.side_effect = lambda _: setattr(self, "clock", self.clock + tap_seconds)
        return cmd.Phone.sweep(self.io, self.frame, points, .15)

    def test_long_row_is_rechecked_before_expiry_and_completes(self):
        checks = []
        self.io.before_sweep.side_effect = lambda fr, p: checks.append(list(p)) or list(p)
        row = [(x, 100) for x in range(100, 900, 100)]
        sent = self.sweep(row, tap_seconds=0.6)
        self.assertEqual((sent, self.io.sweep_sent, self.io.sweep_interrupted), (8, row, None))
        self.assertEqual(self.adb.call_count, 8)
        # Reused post-tap frame, then one re-check when the row reached 3.5 s.
        self.assertEqual(self.captures, 1)
        self.assertEqual(checks, [row, row[6:]])

    def test_points_no_longer_safe_after_the_recheck_are_skipped_not_replayed(self):
        def check(fr, p):
            return [q for q in p if q != (300, 100)] if len(p) < 4 else list(p)
        self.io.before_sweep.side_effect = check
        row = [(100, 100), (200, 100), (300, 100), (400, 100)]
        sent = self.sweep(row, tap_seconds=1.8)
        self.assertEqual(self.io.sweep_sent, [(100, 100), (200, 100), (400, 100)])
        self.assertEqual(sent, 3)

    def test_refresh_is_bounded_and_the_five_second_rule_still_ends_the_row(self):
        self.io.before_sweep.side_effect = lambda fr, p: list(p)
        row = [(x, 100) for x in range(100, 600, 100)]
        sent = self.sweep(row, tap_seconds=5.1)
        # Two refreshes per row, then the unchanged age gate stops dispatch.
        self.assertEqual((sent, self.captures), (3, 2))
        self.assertIn("STALE_FRAME", self.io.sweep_interrupted)
        self.assertEqual(self.adb.call_count, 3)

    def test_old_post_tap_frame_is_not_reused_for_a_row(self):
        self.io.last_capture_at = self.clock - 3.2
        self.io.before_sweep.side_effect = lambda fr, p: list(p)
        sent = self.sweep([(100, 100), (200, 100)], tap_seconds=0.5)
        self.assertEqual((sent, self.captures), (2, 1))


class ProbeMerge(unittest.TestCase):
    def test_refresh_keeps_the_rows_first_probe_and_adds_new_ingredients(self):
        engine = loop.Engine.__new__(loop.Engine)
        first = NS(label="a", point=(10, 10), kind="ingredient")
        later = NS(label="b", point=(300, 10), kind="ingredient")
        before = NS(camp=True)
        engine._sweep_probe = (before, [first], "pre-row-frame")
        engine._sweep_ready_frame = None
        engine._sweep_view = NS(camp=True)
        engine.io = NS(sweep_refreshing=True, adapter=NS(landscape=True))
        view = NS(camp=True, targets=[first, later], observed_drops=())
        engine.vision = NS(inspect_stationary_reuse=lambda frame, ref: view)
        with (patch.object(loop.Engine, "_collect_stationary", return_value=True),
              patch.object(loop.Engine, "_safe_sweep_points", side_effect=lambda v, p: list(p))):
            loop.Engine.before_sweep(engine, "refreshed-frame", [(300, 10), (350, 10)])
        probe_view, ingredients, pre_frame = engine._sweep_probe
        self.assertIs(probe_view, before)
        self.assertEqual(pre_frame, "pre-row-frame")
        self.assertEqual([t.label for t in ingredients], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
