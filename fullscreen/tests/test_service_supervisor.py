"""v27 service isolation. Never connect to ADB, launch the game or use project state."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sleep_supervisor as sup


class HealthTests(unittest.TestCase):
    def test_pauses_old_samples_and_missing_files_break_continuity(self):
        for state in ("manual_wait", "auto_wait", "external_wait", "user_paused", "starting",
                      "stale", "missing", "epoch", "host_gap"):
            with self.subTest(state=state):
                health = sup.HealthyRun()
                for t in range(0, 316, 5):
                    if state == "host_gap" and 200 < t <= 250:
                        continue
                    msg = dict(state="running", updated=t, steps=t, inputs=t, health_epoch=0)
                    if t == 250:
                        if state == "stale":
                            msg["updated"] = 1
                        elif state == "missing":
                            msg = None
                        elif state == "epoch":
                            msg["health_epoch"] = 1
                        else:
                            msg["state"] = state
                    self.assertIsNone(health.observe(msg, t, t))

    def test_only_new_counters_after_wait(self):
        health = sup.HealthyRun()
        msg = dict(state="running", steps=120, inputs=60)
        for t in range(0, 610, 5):
            msg.update(state="user_paused" if t == 295 else "running", updated=t)
            self.assertIsNone(health.observe(msg, t, t))
        msg.update(steps=130, inputs=63, updated=610)
        self.assertEqual(health.observe(msg, 610, 610), dict(seconds=310, steps=10, inputs=3))

    def test_old_running_copy_never_clears_failures(self):
        clock = sup.HealthyRun()
        for t in range(0, 400, 2):
            self.assertIsNone(clock.observe(dict(updated=0, state="running", steps=t, inputs=t), t, t))


class ServiceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.tools = self.base / "tools"
        self.tools.mkdir()
        import sleep_reference as reference
        reference.freeze(Path(__file__).resolve().parents[1], self.base)
        (self.tools / "sleep_cmd.py").write_text("pass", encoding="utf-8")
        self.control = self.base / "control"
        self.control.mkdir()
        (self.base / "state").mkdir()
        env = mock.patch.dict(os.environ, {"PMS_BACKGROUND_SESSION": "v27-test"})
        env.start()
        self.addCleanup(env.stop)
        for obj, key, val in ((sup.guard, "DATA", self.base), (sup, "TOOLS", self.tools),
                              (sup, "STATE_PATH", self.base / "state" / "supervisor.json"),
                              (sup, "HEARTBEAT_PATH", self.base / "state" / "hb.json"),
                              (sup, "SNAPSHOT_ROOT", self.base / "code_snapshots")):
            patch = mock.patch.object(obj, key, val)
            patch.start()
            self.addCleanup(patch.stop)
        self.t = 0.
        self.log = mock.Mock(directory=self.base)
        self.popen = mock.Mock()
        self.sup = self.make()

    def make(self):
        return sup.Supervisor([], popen=self.popen, clock=lambda: self.t, wall=lambda: self.t,
                              sleep=self.advance, processes=lambda: [], log=self.log, interactive=False)

    def advance(self, seconds):
        self.t += seconds
        if self.t > 2000:
            self.fail("service loop did not yield")

    def test_snapshot_tampering_or_marker_divergence_denies_popen(self):
        self.sup.prepare()
        path = self.sup.child_path
        path.write_text("pass # altered", encoding="utf-8")
        with self.assertRaises(sup.SnapshotError):
            self.sup.launch(True)
        path.write_text("pass", encoding="utf-8")
        marker = path.parent.parent / sup.SNAPSHOT_MARKER
        marker.write_text("{}", encoding="utf-8")
        with self.assertRaises(sup.SnapshotError):
            self.sup.launch(True)
        self.popen.assert_not_called()

    def test_wrong_expected_code_or_rules_denies_popen(self):
        self.sup.prepare()
        self.sup.fingerprint = "not-the-snapshot"
        with self.assertRaises(sup.SnapshotError):
            self.sup.launch(True)
        self.sup.rules_hash = "different"
        with self.assertRaisesRegex(sup.SnapshotError, "RULES_CHANGED"):
            self.sup.launch(True)
        self.popen.assert_not_called()

    def test_wrapper_restart_pins_identity_and_counters(self):
        self.sup.prepare()
        self.sup.state.update(serial="device-A", consecutive_resets=5, launches=6)
        self.sup.save()
        second = self.make()
        second.prepare()
        self.assertEqual(second.child_path, self.sup.child_path)
        self.assertEqual(second.state["serial"], "device-A")
        self.assertEqual(second.state["consecutive_resets"], 5)
        (self.tools / "helper.py").write_text("pass", encoding="utf-8")
        with self.assertRaisesRegex(sup.SnapshotError, "SERVICE_SOURCE_CHANGED"):
            self.make().launch(True)
        self.popen.assert_not_called()

    def test_failure_after_popen_keeps_owned_watch(self):
        child = mock.Mock(pid=77)
        child.poll.return_value = 0
        self.popen.return_value = child
        self.sup.heartbeat = lambda pid: {"state": "stopped", "reason": "USER_Q"}
        original = self.sup.save

        def save():
            if self.sup.owned is not None:
                raise OSError("simulated state failure")
            original()

        def log(*args, **kwargs):
            if kwargs.get("kind") == "launch":
                raise OSError("simulated log failure")

        self.log.write.side_effect = log
        with mock.patch.object(self.sup, "save", side_effect=save), \
                mock.patch.object(self.sup, "diagnostic") as diag, \
                mock.patch.object(self.sup, "watch", wraps=self.sup.watch) as watch:
            self.assertEqual(self.sup.run(), 0)
        self.assertEqual(diag.call_count, 2)
        watch.assert_called_once_with(child)
        self.assertIsNone(self.sup.owned)
        child.kill.assert_not_called()
        self.popen.assert_called_once()

    def test_incompletely_persisted_state_blocks_popen(self):
        with mock.patch.object(self.sup, "save", side_effect=OSError("simulated")):
            with self.assertRaises(OSError):
                self.sup.launch(True)
        self.popen.assert_not_called()

    def test_unexpected_exception_reaps_only_owned_process(self):
        child = mock.Mock(pid=79)
        self.popen.return_value = child
        child.poll.return_value = None
        with mock.patch.object(self.sup, "watch", side_effect=RuntimeError("simulated")):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                self.sup.run()
        child.kill.assert_called_once_with()
        child.wait.assert_called_once_with(timeout=30)
        self.assertIsNone(self.sup.owned)
        self.popen.assert_called_once()

    def test_bad_heartbeat_stops_only_the_owned_handle(self):
        child = mock.Mock(pid=80)
        self.popen.return_value = child
        child.poll.side_effect = [None, None, 1]
        self.sup.launch(True)
        with mock.patch.object(self.sup, "heartbeat", return_value={"code": "mismatch"}):
            self.assertEqual(self.sup.watch(child)[0], "mismatch")
        child.kill.assert_called_once_with()
        self.assertIsNone(self.sup.owned)

    def test_crash_and_safety_backoff_continues_beyond_three(self):
        starts = []
        codes = iter([3, 2, 1, 3, 2, 0])

        def launch(cmd, env):
            starts.append(self.t)
            child = mock.Mock(pid=80 + len(starts))
            code = next(codes)
            child.poll.return_value = code
            if code == 0:
                self.sup.heartbeat = lambda pid: {"state": "stopped", "reason": "USER_Q"}
            return child

        self.popen.side_effect = launch
        self.assertEqual(self.sup.run(), 0)
        # v35e-03 (F.70): program errors (exit 3 / crash) wait a fixed 30 s;
        # safety re-checks (exit 2) keep the 60/120/180 s backoff by count.
        self.assertEqual(starts, [0, 30, 150, 180, 210, 390])
        self.assertEqual(self.sup.state["consecutive_resets"], 5)
        self.assertTrue(all("--resume" in c.args[0] for c in self.popen.call_args_list[1:]))

    def test_protection_survives_child_exit_without_reset_or_launch(self):
        protection = self.base / "state" / "protected_wait.json"
        child = mock.Mock(pid=90)
        self.popen.return_value = child

        def exit_child():
            if not protection.exists():
                protection.write_text(json.dumps(dict(started=0, until=120, kind="manual_wait")), encoding="utf-8")
            return 3

        def wait(seconds):
            self.advance(seconds)
            if self.t <= 120:
                self.assertEqual(self.sup.state["consecutive_resets"], 0)
            # v35e-03 (F.70): the time already held in the child's window
            # counts toward the relaunch wait, so stop inside the window.
            if self.t == 119:
                (self.control / "STOP").touch()

        child.poll.side_effect = exit_child
        self.sup.sleep = wait
        self.assertEqual(self.sup.run(), 0)
        self.assertEqual(self.t, 119)
        self.popen.assert_called_once()
        self.assertTrue((self.control / "STOP").exists())

    def test_pause_file_blocks_until_explicit_stop(self):
        (self.control / "PAUSE").touch()

        def wait(seconds):
            self.advance(seconds)
            if self.t == 190:
                (self.control / "STOP").touch()

        self.sup.sleep = wait
        self.assertEqual(self.sup.run(), 0)
        self.assertTrue((self.control / "PAUSE").exists())
        self.popen.assert_not_called()

    def test_interactive_p_then_q_during_cooldown(self):
        self.sup.interactive = True
        with mock.patch.object(sup.msvcrt, "kbhit", side_effect=[True, False, False, True]), \
                mock.patch.object(sup.msvcrt, "getwch", side_effect=["p", "q"]):
            self.assertFalse(self.sup.wait_before_reset(1))
        self.assertEqual(self.t, 2)
        self.assertTrue(self.sup.held())
        self.popen.assert_not_called()

    def test_lock_refusal_persists_without_launch_until_stop(self):
        def refuse():
            if self.t >= 60:
                (self.control / "STOP").touch()
            return ["locked"]
        self.sup.processes = refuse
        self.assertEqual(self.sup.run(), 0)
        self.assertEqual(self.t, 60)
        self.popen.assert_not_called()
