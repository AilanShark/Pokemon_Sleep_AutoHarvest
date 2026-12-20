"""v27 child gate, persisted waiting, supervisor lifetime and diagnostic tests. No ADB."""
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sleep_cmd as cmd
import sleep_manual
import patrol_guard as guard


class ChildTests(unittest.TestCase):
    def setUp(self):
        self.stack = s = ExitStack()
        self.addCleanup(s.close)
        self.root = Path(s.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.data = self.root / "patrol_data"
        self.tools = self.data / "code_snapshots" / "job" / "tools"
        self.tools.mkdir(parents=True)
        self.file = self.tools / "sleep_cmd.py"
        self.file.write_text("pass", encoding="utf-8")
        self.rules = self.root / "AGENTS.md"
        self.rules.write_text("SPEC_VERSION: 0.3\nAGENTS_END: POKEMON_SLEEP_V0_3_2026_11_16", encoding="utf-8")
        s.enter_context(patch.multiple(guard, ROOT=self.root, DATA=self.data))
        self.code = guard.code_fingerprint(self.tools)
        self.marker = self.tools.parent / "snapshot.json"
        ref = cmd.reference
        stored = ref.freeze(Path(__file__).resolve().parents[1], self.tools.parent)
        s.enter_context(patch.object(ref, "HOME", self.tools.parent / ref.RELATIVE))
        ref.pack.cache_clear()
        self.addCleanup(ref.pack.cache_clear)
        s.enter_context(patch.object(cmd, "LOADED_REFERENCE", None))
        guard.atomic_json(self.marker, {"job": "job", "source": str(self.root / "tools"),
                                        "fingerprint": self.code, "reference": stored})
        s.enter_context(patch.dict(os.environ, PMS_SUPERVISOR_JOB="job", PMS_BACKGROUND="1",
                     PMS_SUPERVISOR_PID=str(os.getppid()), PMS_CODE_FINGERPRINT=self.code,
                     PMS_RULES_SHA256=guard.rules()["sha256"]))
        self.hb = cmd.Heartbeat(self.root / "heartbeat.json")
        s.enter_context(patch.multiple(cmd, __file__=str(self.file), CODE_FINGERPRINT=self.code, HEARTBEAT=self.hb))
        self.adb = s.enter_context(patch.object(guard, "adb", side_effect=AssertionError("No ADB")))
        self.raw = s.enter_context(patch.object(subprocess, "run", side_effect=AssertionError("No device process")))
        s.enter_context(patch("builtins.print"))

    def controls(self):
        c = cmd.Controls()
        self.addCleanup(c.parent.close)
        return c

    def test_mismatched_prelaunch_never_gets_startup_or_phone(self):
        os.environ["PMS_CODE_FINGERPRINT"] = "000000000000"
        with patch.object(cmd, "startup_verify") as start, patch.object(cmd, "Phone") as phone:
            with self.assertRaisesRegex(guard.GuardError, "SNAPSHOT_MISMATCH"):
                cmd.run(NS())
            start.assert_not_called()
            phone.assert_not_called()

    def test_snapshot_changed_before_exclusive_never_takes_locks(self):
        cmd.verify_snapshot()
        self.file.write_text("pass # altered", encoding="utf-8")
        with patch.object(guard, "input_locks") as acquire, self.assertRaisesRegex(guard.GuardError, "SNAPSHOT_MISMATCH"):
            with cmd.Phone.exclusive(Mock()):
                self.fail("control granted")
        acquire.assert_not_called()

    def test_marker_and_rule_change_rejected(self):
        original = guard.read_json(self.marker)
        for field in ("job", "fingerprint", "source", "reference"):
            guard.atomic_json(self.marker, dict(original, **{field: "other"}))
            with self.assertRaisesRegex(guard.GuardError, "SNAPSHOT_MISMATCH"):
                cmd.verify_snapshot()
        guard.atomic_json(self.marker, original)
        self.rules.write_bytes(b"# changed\n" + self.rules.read_bytes())
        with self.assertRaisesRegex(guard.GuardError, "RULES_CHANGED"):
            cmd.verify_snapshot()

    def test_parent_handle_and_identity(self):
        c = self.controls()
        c.poll()
        with patch.object(c.parent.kernel, "WaitForSingleObject", return_value=0):
            with self.assertRaisesRegex(guard.GuardError, "SUPERVISOR_LOST"):
                c.poll()
        os.environ["PMS_SUPERVISOR_PID"] = "0"
        with self.assertRaisesRegex(guard.GuardError, "SUPERVISOR_LOST"):
            cmd.Controls()

    def test_heartbeat_observes_short_unhealthy_intervals(self):
        self.hb.step(1)
        for i, state in enumerate(("user_paused", "manual_wait", "auto_wait", "external_wait"), 1):
            self.hb.set(state)
            self.hb.step(1 + i)
            report = guard.read_json(self.hb.path)
            self.assertEqual((report["health_epoch"], report["state"]), (i, "running"))
            self.assertEqual(report["rules_sha256"], os.environ["PMS_RULES_SHA256"])

    def test_held_p_survives_new_controls_and_q_ends_wait(self):
        c = self.controls()
        c.toggle_pause()
        other = self.controls()
        with self.assertRaises(cmd.Paused):
            other.poll()
        other.toggle_pause()
        other.poll()
        self.assertFalse((other.control_dir / "USER_P").exists())
        with patch.object(cmd, "interactive", return_value=True), patch.object(cmd.msvcrt, "kbhit", side_effect=[True, False]), patch.object(cmd.msvcrt, "getwch", return_value="Q"):
            with self.assertRaises(cmd.Stopped):
                other.wait(120)
        self.assertEqual(guard.read_json(self.hb.path)["state"], "stopped")

    def test_interrupted_001100_wait_is_resumed_before_device_verification(self):
        c = self.controls()
        now = [15.]
        phone = NS(protect_manual=lambda seconds, dialog: c.protect("manual_wait", seconds, dialog),
                   manual_wait=False, record=Mock(), controls=c, status=Mock())
        engine = NS(io=phone, start_recovery={}, error_001100_state={"active": True}, enter_manual_wait=Mock())
        def interrupted(seconds):
            now[0] += seconds
            if now[0] >= 45:
                c.toggle_pause()
                c.poll()
        phone.wait = interrupted
        with patch.object(cmd.time, "monotonic", side_effect=lambda: now[0]), patch.object(cmd.time, "sleep", side_effect=lambda t: now.__setitem__(0, now[0] + t)):
            with self.assertRaises(cmd.Paused):
                sleep_manual.ManualRecovery(engine, clock=lambda: now[0]).run("001100")
            self.assertTrue(phone.manual_wait)
            self.assertEqual(now[0], 45.)
            self.assertTrue(c.wait_path.is_file())
            c.toggle_pause()
            with patch.object(cmd, "_run", side_effect=lambda args, controls: (now[0], controls.dialog_001100)):
                self.assertEqual(cmd.run(NS()), (135., True))
            self.assertFalse(c.wait_path.exists())
        self.adb.assert_not_called()
        self.raw.assert_not_called()

    def test_auto_wait_with_pause_and_stop_does_not_clear_files(self):
        c = self.controls()
        c.control_dir.mkdir(parents=True)
        self.hb.set("auto_wait", "stale")
        pause, stop = (c.control_dir / n for n in ("PAUSE", "STOP"))
        pause.touch()
        with self.assertRaises(cmd.Paused):
            c.wait(120)
        self.assertEqual(guard.read_json(c.wait_path)["kind"], "auto_wait")
        stop.touch()
        with self.assertRaises(cmd.Stopped):
            c.restore_protection()
        self.assertTrue(stop.exists() and pause.exists() and c.wait_path.exists())
        self.adb.assert_not_called()

    def test_corrupt_wait_record_refuses_startup(self):
        c = self.controls()
        guard.atomic_json(c.wait_path, {"until": 1})
        with self.assertRaisesRegex(guard.GuardError, "WAIT_STATE_INVALID"):
            cmd.run(NS())
        self.raw.assert_not_called()

    def test_battery_failure_keeps_return_code_response_and_services(self):
        phone = NS(controls=self.controls(), directory=self.root)
        self.raw.side_effect = [NS(returncode=1, stdout=b"service unavailable\n", stderr=b"error: offline\n")] + [
            NS(returncode=0, stdout=b"service present", stderr=b"") for _ in range(4)]
        with self.assertRaisesRegex(guard.GuardError, "PHONE_STATUS_FAILED"):
            cmd.Phone.battery_status(phone)
        detail = guard.read_json(next(self.root.glob("battery-failed-*.json")))
        self.assertEqual(detail["battery"]["rc"], 1)
        self.assertEqual(detail["battery"]["stdout"], "service unavailable\n")
        self.assertEqual(detail["battery"]["stderr"], "error: offline\n")
        self.assertEqual(len(detail["services"]), 4)
        self.assertTrue(all(call.args[0][1:4] == ["-s", guard.SERIAL, "shell"] for call in self.raw.call_args_list))

    def test_battery_timeout_and_level_check(self):
        phone = NS(controls=self.controls(), directory=self.root)
        self.raw.side_effect = [subprocess.TimeoutExpired("dumpsys", 15, output=b"partial")] + [
            NS(returncode=0, stdout=b"service present", stderr=b"") for _ in range(4)]
        with self.assertRaisesRegex(guard.GuardError, "timed out after"):
            cmd.Phone.battery_status(phone)
        data = guard.read_json(next(self.root.glob("battery-failed-*.json")))["battery"]
        self.assertIsNone(data["rc"])
        self.assertEqual(data["stdout"], "partial")
        self.raw.side_effect = [NS(returncode=0, stdout=b"  level: 50\n", stderr=b"")]
        self.assertIn("level: 50", cmd.Phone.battery_status(phone))

    def test_renew_blocked_stage_only_after_120s_rebind_and_fresh_start(self):
        import sleep_loop
        now = [0.]
        phone = Mock(metrics={})
        phone.exclusive.side_effect = lambda: nullcontext()
        engine = Mock(cycle_id="legal-cycle")
        calls = []
        engine.step.side_effect = [sleep_loop.blocked("BOUNDARY_UNCONFIRMED：patrol:lap-2-down", "reset_cycle"),
                                   cmd.Stopped()]
        engine.start.side_effect = lambda: calls.append(("start", now[0]))
        engine.renew_blocked_stage.side_effect = lambda reason: calls.append(("renew", now[0], reason))
        def verify():
            calls.append(("verify", now[0]))
            return ({"game_version": {"name": "offline"}}, {"foreground": guard.PACKAGE},
                    {"spec_version": "0.3", "sha256": "hash"})
        with (patch.object(cmd, "Phone", return_value=phone), patch.object(cmd, "host_keep_awake"),
              patch.object(cmd, "verify_binding", side_effect=verify), patch("sleep_vision.Vision"),
              patch.object(sleep_loop, "Engine", return_value=engine), patch("sleep_reconnect.ConnectionRecovery"),
              patch.object(cmd.time, "monotonic", side_effect=lambda: now[0]),
              patch.object(cmd.time, "sleep", side_effect=lambda t: now.__setitem__(0, now[0] + t))):
            with self.assertRaises(cmd.Stopped):
                cmd.run(NS(diagnose=False, cycles=None, resume=True))
        # v35e-03 (F.70): a program-error stage renewal follows the fixed 30 s wait.
        self.assertEqual(calls[-3:], [("verify", 30.), ("start", 30.),
                                     ("renew", 30., "BOUNDARY_UNCONFIRMED：patrol:lap-2-down")])
        engine.reset_pending_cycle.assert_not_called()
        engine.restart_lap_from_start.assert_not_called()

    def test_continuous_direct_launch_delegates_but_diagnosis_does_not(self):
        with (patch.dict(os.environ), patch("sleep_supervisor.main", return_value=9) as service,
              patch.object(cmd, "run", return_value=0) as direct):
            del os.environ["PMS_SUPERVISOR_JOB"]
            with patch.object(sys, "argv", ["sleep_cmd.py", "--resume"]):
                self.assertEqual(cmd.main(), 9)
            for switches in (["--diagnose"], ["--cycles", "1"], ["--verify-menu-return"], ["--verify-pokemon-return"]):
                with patch.object(sys, "argv", ["sleep_cmd.py", *switches]):
                    self.assertEqual(cmd.main(), 0)
        self.assertEqual(direct.call_count, 4)
        service.assert_called_once()

    def test_supervised_interactive_safety_fault_returns_for_recheck(self):
        phone = Mock(metrics={})
        phone.exclusive.side_effect = lambda: nullcontext()
        engine = Mock()
        engine.read.return_value = {"sessions": {}, "runs": {}}
        import sleep_loop
        engine.step.side_effect = sleep_loop.EngineBlocked("LOCK_HELD")
        with (patch.object(cmd, "Phone", return_value=phone), patch.object(cmd, "host_keep_awake"),
              patch.object(cmd, "verify_binding", return_value=(
                  {"game_version": {"name": "offline"}, "device_type":"emulator_mumu"}, {"foreground": guard.PACKAGE},
                  {"spec_version": "0.3", "sha256": "hash"})), patch("sleep_vision.Vision"),
              patch.object(sleep_loop, "Engine", return_value=engine), patch("sleep_reconnect.ConnectionRecovery"),
              patch.object(guard, "state_edit", side_effect=lambda: nullcontext({"devices": {}})),
              patch.object(cmd.Controls, "await_resume", side_effect=AssertionError("no artificial P"))):
            self.assertEqual(cmd.run(NS(diagnose=False, cycles=None, resume=True)), 2)
        engine.restart_lap_from_start.assert_not_called()
        engine.reset_pending_cycle.assert_not_called()
        self.assertEqual(self.hb.state, "safety_stop")


if __name__ == "__main__":
    unittest.main()
