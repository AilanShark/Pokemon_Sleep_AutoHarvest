import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sleep_manual as manual
import sleep_cmd as cmd


class FakeClock:
    def __init__(self):
        self.now = 0.0
    def __call__(self):
        return self.now
    def wait(self, seconds):
        self.now += seconds


class FakeEngine:
    def __init__(self, clock, changes=None, outcomes=None):
        self.clock = clock
        self.cp = {"attempts": {"drop": 2}, "completed_laps": 2}
        self.io = SimpleNamespace(controls=SimpleNamespace(poll=Mock()), manual_wait=False,
                                  wait=clock.wait, status=Mock(), record=Mock())
        self.vision = SimpleNamespace(background_change=Mock(
            side_effect=[{"kind": s} for s in changes] if changes else None,
            return_value={"kind": "STABLE"}))
        self.started = self.finished = False
        self.observations = []
        self.outcomes = iter(outcomes or ["READY"])
        self.recovery_times = []
    @contextmanager
    def _update(self):
        yield {}, self.cp, {}, {}
    def enter_manual_wait(self, reason):
        self.started = True
    def observe_manual_recovery(self):
        self.observations.append((self.clock(), self.io.manual_wait))
        return np.zeros((80, 60, 3), np.uint8), SimpleNamespace(camp=True)
    def recover_manual_camp(self, *pair):
        if self.io.manual_wait:
            raise AssertionError("recognized recovery must be deliberately enabled")
        self.recovery_times.append(self.clock())
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    def complete_manual_recovery(self):
        self.finished = True


class ManualRecoveryTest(unittest.TestCase):
    def run_recovery(self, engine, clock):
        with patch("builtins.print"):
            manual.ManualRecovery(engine, clock=clock).run("unexpected pan")

    def test_full_120_seconds_before_any_observation_or_recovery(self):
        clock = FakeClock()
        engine = FakeEngine(clock)
        self.run_recovery(engine, clock)
        self.assertEqual(engine.observations[0], (120.0, True))
        self.assertGreaterEqual(engine.recovery_times[0], 120.8)
        self.assertTrue(engine.finished)
        self.assertFalse(engine.io.manual_wait)
        self.assertEqual(engine.cp["attempts"], {"drop": 2})
        self.assertEqual(engine.cp["completed_laps"], 2)
        self.assertEqual(engine.cp["manual_recovery"]["elapsed_seconds"], 120.0)

    def test_foreground_checks_do_not_restart_countdown(self):
        clock = FakeClock()
        engine = FakeEngine(clock)
        self.run_recovery(engine, clock)
        self.assertEqual(engine.io.status.call_count, 24)
        self.assertAlmostEqual(clock(), 120.8)

    def test_fresh_motion_at_deadline_gets_a_new_complete_window(self):
        clock = FakeClock()
        engine = FakeEngine(clock, changes=["TRANSLATED", "STABLE"])
        self.run_recovery(engine, clock)
        self.assertAlmostEqual(engine.recovery_times[0], 241.6)
        self.assertEqual(engine.cp["manual_recovery"]["window"], 2)

    def test_persistent_new_motion_stops_after_three_windows_without_input(self):
        clock = FakeClock()
        engine = FakeEngine(clock, changes=["SCALE_CHANGED"] * 3)
        with self.assertRaisesRegex(manual.EngineBlocked, "HUMAN_ACTIVE"):
            self.run_recovery(engine, clock)
        self.assertFalse(engine.recovery_times)
        self.assertTrue(engine.io.manual_wait)
        self.assertGreaterEqual(clock(), 360)

    def test_unknown_geometry_is_not_assumed_to_be_manual_motion_or_safety(self):
        clock = FakeClock()
        engine = FakeEngine(clock, changes=["UNKNOWN"] * (2 * manual.MAX_WAIT_WINDOWS))
        with self.assertRaisesRegex(manual.EngineBlocked, "UNKNOWN"):
            self.run_recovery(engine, clock)
        # v17x: an unknown screen gets every fixed wait window before the stop
        # (which is then auto-resumable), never a stop after the first one.
        self.assertEqual(engine.cp["manual_recovery"]["window"], manual.MAX_WAIT_WINDOWS)
        self.assertFalse(engine.recovery_times)

    def test_pause_interrupts_wait_and_cannot_auto_resume(self):
        clock = FakeClock()
        engine = FakeEngine(clock)
        engine.io.status.side_effect = cmd.Paused
        with self.assertRaises(cmd.Paused):
            self.run_recovery(engine, clock)
        self.assertEqual(clock(), 5.0)
        self.assertTrue(engine.io.manual_wait)
        self.assertFalse(engine.finished)

    def test_owned_recovery_transition_does_not_repeat_wait(self):
        clock = FakeClock()
        engine = FakeEngine(clock, outcomes=["PROGRESS", "READY"])
        self.run_recovery(engine, clock)
        self.assertEqual(engine.cp["manual_recovery"]["window"], 1)
        self.assertEqual(len(engine.recovery_times), 2)
        self.assertLess(clock(), 123)

    def test_owned_exit_or_zoom_delayed_transition_settles_without_new_120_seconds(self):
        clock = FakeClock()
        engine = FakeEngine(clock, changes=["STABLE", "TRANSLATED", "STABLE"],
                            outcomes=["PROGRESS", "READY"])
        self.run_recovery(engine, clock)
        self.assertEqual(engine.cp["manual_recovery"]["window"], 1)
        self.assertLess(clock(), 125)

    def test_unrecognized_page_has_bounded_retry_and_never_finishes(self):
        clock = FakeClock()
        engine = FakeEngine(clock, outcomes=["UNKNOWN", "UNKNOWN"])
        with self.assertRaisesRegex(manual.EngineBlocked, "安全退出"):
            self.run_recovery(engine, clock)
        self.assertFalse(engine.finished)
        self.assertEqual(len(engine.recovery_times), 2)
        self.assertTrue(engine.io.manual_wait)

    def test_new_manual_movement_during_safe_recovery_gets_full_new_wait(self):
        clock = FakeClock()
        engine = FakeEngine(clock, outcomes=[manual.HumanIntervention("new movement"), "READY"])
        self.run_recovery(engine, clock)
        self.assertGreaterEqual(engine.recovery_times[-1] - engine.recovery_times[0], 120)
        self.assertEqual(engine.cp["manual_recovery"]["window"], 2)

    def test_input_gate_rejects_tap_swipe_sale_back_and_pinch(self):
        phone = cmd.Phone(cmd.Controls(), {}, {"sha256": "test"})
        phone.manual_wait = True
        frame = np.zeros((80, 60, 3), np.uint8)
        with patch.object(cmd.guard, "adb") as adb:
            actions = [lambda: phone.tap(frame, 10, 10),
                       lambda: phone.swipe(frame, 10, 10, 20, 20, 500),
                       lambda: phone.confirm_sale(frame, 10, 10),
                       lambda: phone.exit_page(frame, lambda f: None, android_back=True),
                       lambda: phone.pinch(frame, [], [], None)]
            for action in actions:
                with self.assertRaisesRegex(cmd.guard.GuardError, "HUMAN_WAIT"):
                    action()
            adb.assert_not_called()


if __name__ == "__main__":
    unittest.main()
