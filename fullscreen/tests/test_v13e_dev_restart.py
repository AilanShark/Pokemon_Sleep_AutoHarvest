"""v13e (2026-11-26): code snapshots, loaded-code fingerprint and the developer restart helper."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dev_restart as dr  # noqa: E402
import patrol_guard as guard  # noqa: E402
import sleep_supervisor as sup  # noqa: E402

from test_v12_reset_and_rank_up import FakeChild, USER_STOP  # noqa: E402


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.source = self.base / "src"
        self.source.mkdir()
        (self.source / "sleep_cmd.py").write_text("X = 1\n", encoding="utf-8")
        (self.source / "helper.py").write_text("Y = 2\n", encoding="utf-8")
        (self.source / "sleep_ocr.ps1").write_text("Write-Output 1\n", encoding="utf-8")
        (self.source / "notes.md").write_text("not code\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_snapshot_copies_program_files_and_keeps_fingerprint(self):
        child, fingerprint = sup.make_snapshot("a" * 32, source=self.source, root=self.base / "snaps")
        self.assertEqual(child.name, "sleep_cmd.py")
        self.assertEqual(fingerprint, guard.code_fingerprint(self.source))
        self.assertEqual(sorted(p.name for p in child.parent.iterdir()), ["helper.py", "sleep_cmd.py", "sleep_ocr.ps1"])
        # editing the source afterwards does not change what the snapshot runs
        (self.source / "helper.py").write_text("Y = 3\n", encoding="utf-8")
        self.assertEqual((child.parent / "helper.py").read_text(encoding="utf-8"), "Y = 2\n")
        self.assertNotEqual(guard.code_fingerprint(self.source), fingerprint)
        self.assertEqual(guard.code_fingerprint(child.parent), fingerprint)

    def test_snapshot_refuses_code_that_does_not_compile(self):
        (self.source / "helper.py").write_text("def broken(:\n", encoding="utf-8")
        with self.assertRaises(sup.SnapshotError):
            sup.make_snapshot("b" * 32, source=self.source, root=self.base / "snaps")
        self.assertEqual(list((self.base / "snaps").iterdir()), [])

    def test_prune_keeps_newest_and_only_our_snapshots(self):
        root = self.base / "snaps"
        for i in range(5):
            folder = root / f"2026112{i}-000000-job{i}"
            (folder / "tools").mkdir(parents=True)
            (folder / sup.SNAPSHOT_MARKER).write_text("{}", encoding="utf-8")
        foreign = root / "00000000-user-folder"
        foreign.mkdir()
        sup.prune_snapshots(root, keep=2, current=root / "20261124-000000-job4")
        left = sorted(p.name for p in root.iterdir())
        self.assertEqual(left, ["00000000-user-folder", "20261123-000000-job3", "20261124-000000-job4"])

    def test_project_root_override_needs_real_project(self):
        default = Path("C:/somewhere")
        with mock.patch.dict(os.environ, {"PMS_PROJECT_ROOT": str(ROOT)}):
            self.assertEqual(guard.project_root(default), ROOT.resolve())
        with mock.patch.dict(os.environ, {"PMS_PROJECT_ROOT": str(self.base)}):
            self.assertEqual(guard.project_root(default), default)

    def test_real_snapshot_runs_against_project_data(self):
        """The patrol program imported from a snapshot still uses the real project folder."""
        child, fingerprint = sup.make_snapshot("c" * 32, source=sup.TOOLS, root=self.base / "snaps")
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import patrol_guard, sleep_events, sleep_cmd; "
                "print(patrol_guard.ROOT); print(sleep_events.ROOT); print(sleep_cmd.CODE_FINGERPRINT)")
        out = subprocess.run([sys.executable, "-c", code, str(child.parent)], capture_output=True, text=True,
                             encoding="utf-8", env=dict(os.environ, PMS_PROJECT_ROOT=str(ROOT), PYTHONUTF8="1"),
                             timeout=180)
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.strip().splitlines()
        self.assertEqual(Path(lines[0]), ROOT.resolve())
        self.assertEqual(Path(lines[1]), ROOT.resolve())
        self.assertEqual(lines[2], fingerprint)


class SupervisorSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.patches = [mock.patch.object(sup.guard, "DATA", base),
                        mock.patch.object(sup, "verify_snapshot"),
                        mock.patch.object(sup, "STATE_PATH", base / "supervisor.json"),
                        mock.patch.object(sup, "HEARTBEAT_PATH", base / "hb.json"),
                        mock.patch.object(sup, "RESET_WAITS", (0.0, 0.0, 0.0)),
                        mock.patch.object(sup, "PROGRAM_ERROR_WAIT", 0.0),
                        mock.patch.object(sup, "MANUAL_RESET_WAIT", 0.0),
                        mock.patch.object(sup, "POLL_SECONDS", 0.0)]
        for p in self.patches:
            p.start()
        self.base = base

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def make(self, scripts, snapshot):
        launched = []
        log = mock.Mock()
        log.directory = self.base

        def popen(cmd, env):
            launched.append((cmd, env))
            return FakeChild(scripts.pop(0), sup.HEARTBEAT_PATH, env["PMS_SUPERVISOR_JOB"])
        s = sup.Supervisor([], popen=popen, sleep=lambda s: None, processes=lambda exclude=(): [],
                           killer=lambda pid: None, log=log, interactive=False, snapshot=snapshot)
        return s, launched

    def test_every_launch_of_a_job_uses_the_same_snapshot(self):
        snap = self.base / "snap" / "tools" / "sleep_cmd.py"
        calls = []

        def snapshot(job):
            calls.append(job)
            return snap, "abc123"
        crash = [({"state": "running", "code": "abc123"}, None), (None, 1)]
        s, launched = self.make([crash, [({"state": "running", "code": "abc123"}, None), USER_STOP]], snapshot)
        self.assertEqual(s.run(), 0)
        self.assertEqual(len(calls), 1)  # one snapshot per supervisor job, reused by the Reset
        self.assertEqual([cmd[2] for cmd, _ in launched], [str(snap), str(snap)])
        for _, env in launched:
            self.assertEqual(env["PMS_PROJECT_ROOT"], str(guard.ROOT))
            self.assertEqual(env["PMS_CODE_FINGERPRINT"], "abc123")
        state = json.loads(sup.STATE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(state["code"], "abc123")
        logged = [c.kwargs.get("kind") for c in s.log.write.call_args_list]
        self.assertIn("code_loaded", logged)

    def test_snapshot_failure_refuses_to_start(self):
        def snapshot(job):
            raise sup.SnapshotError("helper.py 無法編譯")
        s, launched = self.make([], snapshot)
        with mock.patch.object(s, "wait_before_reset", side_effect=[True, False]):
            self.assertEqual(s.run(), 0)
        self.assertEqual(launched, [])

    def test_dev_stop_is_a_normal_end_not_a_reset(self):
        s, launched = self.make([[({"state": "running", "code": "x"}, None), USER_STOP]],
                                lambda job: (sup.CHILD, "x"))
        self.assertEqual(s.run(), 0)
        self.assertEqual(len(launched), 1)
        self.assertEqual(s.state["consecutive_resets"], 0)
        self.assertEqual(s.state["resets"], [])


class DevRestartTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.patches = [mock.patch.object(dr, "STOP", base / "STOP"), mock.patch.object(dr, "PAUSE", base / "PAUSE"),
                        mock.patch.object(sup, "HEARTBEAT_PATH", base / "hb.json")]
        for p in self.patches:
            p.start()
        self.base = base

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def hb(self, state):
        sup.HEARTBEAT_PATH.write_text(json.dumps({"state": state}), encoding="utf-8")

    def test_user_stop_and_pause_files_block_restart(self):
        dr.check_user_control()
        dr.PAUSE.write_text("", encoding="utf-8")
        with self.assertRaises(dr.Refused):
            dr.check_user_control()
        dr.PAUSE.unlink()
        dr.STOP.write_text("", encoding="utf-8")
        with self.assertRaises(dr.Refused):
            dr.check_user_control()
        dr.STOP.write_text("dev_restart abc 2026", encoding="utf-8")
        dr.check_user_control()

    def test_user_pause_is_never_resumed(self):
        self.hb("user_paused")
        with self.assertRaises(dr.Refused):
            dr.wait_until_interruptible(5, sleep=lambda s: None)

    def test_manual_wait_is_waited_out_not_interrupted(self):
        states = iter(["manual_wait", "manual_wait", "running"])
        t = [0.0]
        with mock.patch.object(dr, "heartbeat", lambda: {"state": next(states)}):
            self.assertEqual(dr.wait_until_interruptible(100, clock=lambda: t[0],
                                                         sleep=lambda s: t.__setitem__(0, t[0] + s)), "running")
        self.hb("manual_wait")
        t = [0.0]
        with self.assertRaises(dr.Refused):
            dr.wait_until_interruptible(10, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))

    def test_stop_uses_marked_stop_file_and_withdraws_it_on_timeout(self):
        running = iter([True, True, False])
        with mock.patch.object(dr, "controller_running", lambda: next(running)):
            dr.stop_old("tok1", 100, clock=lambda: 0.0, sleep=lambda s: None)
        self.assertTrue(dr.our_stop("tok1"))
        dr.STOP.unlink()
        t = [0.0]
        with mock.patch.object(dr, "controller_running", lambda: True):
            with self.assertRaises(dr.Refused):
                dr.stop_old("tok2", 5, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))
        self.assertFalse(dr.STOP.exists())  # old program keeps running

    def test_rules_check(self):
        good = (ROOT / "AGENTS.md").read_bytes().decode("utf-8-sig")
        self.assertTrue(dr.rules_ok(good))
        self.assertFalse(dr.rules_ok(good.replace("AGENTS_END: POKEMON_SLEEP_V0_3_2026_11_16", "")))
        self.assertFalse(dr.rules_ok(good.replace("SPEC_VERSION：0.3", "SPEC_VERSION：0.4")))


if __name__ == "__main__":
    unittest.main()
