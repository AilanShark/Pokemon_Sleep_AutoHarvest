"""v12 (2026-11-26): Reset watchdog, host-sleep recovery, rank-up card, display fix."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import sleep_cmd  # noqa: E402
import sleep_events as ev  # noqa: E402
import sleep_reconnect  # noqa: E402
import sleep_supervisor as sup  # noqa: E402

FRAMES = ROOT / "patrol_data/datasets/popups_and_events/snorlax_rank_up_video_20261126/frames"


USER_STOP = ({"state": "stopped", "reason": "USER_Q"}, 0)


class FakeChild:
    """A child process whose exit code / heartbeat is scripted."""
    pids = iter(range(1000, 2000))

    def __init__(self, script, hb_path, job):
        self.pid = next(self.pids)
        self.script = list(script)   # list of (heartbeat dict or None, exit code or None)
        self.hb_path, self.job = hb_path, job
        self.killed = False

    def poll(self):
        if self.killed:
            return 1
        if not self.script:
            return 0
        hb, code = self.script.pop(0)
        if hb is not None:
            data = dict(hb, pid=self.pid, job=self.job, updated=hb.get("updated", sup.time.time()))
            data.setdefault("code", "testcode")
            Path(self.hb_path).write_text(json.dumps(data), encoding="utf-8")
        return code

    def wait(self, timeout=None):
        return self.poll()


class SupervisorTests(unittest.TestCase):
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
        self.launched = []
        self.scripts = []

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def make(self, scripts, clock=None):
        self.scripts = list(scripts)
        log = mock.Mock()
        log.directory = Path(self.tmp.name)
        holder = {}

        def popen(cmd, env):
            self.launched.append((cmd, env))
            child = FakeChild(self.scripts.pop(0), sup.HEARTBEAT_PATH, env["PMS_SUPERVISOR_JOB"])
            holder["child"] = child
            return child

        killed = []
        s = sup.Supervisor([], popen=popen, sleep=lambda s: None, processes=lambda exclude=(): [],
                           killer=lambda pid: (killed.append(pid), setattr(holder["child"], "killed", True)),
                           log=log, interactive=False, snapshot=lambda job: (sup.CHILD, "testcode"),
                           **({"clock": clock} if clock else {}))
        s.killed = killed
        return s

    def test_user_stop_exit_zero_is_not_reset(self):
        s = self.make([[({"state": "running", "steps": 3, "inputs": 2}, None), USER_STOP]])
        self.assertEqual(s.run(), 0)
        self.assertEqual(len(self.launched), 1)
        self.assertEqual(s.state["consecutive_resets"], 0)

    def test_safety_stop_exit_two_waits_and_rechecks(self):
        s = self.make([[({"state": "safety_stop", "reason": "OTHER_APP_FOREGROUND"}, None), (None, 2)], [USER_STOP]])
        self.assertEqual(s.run(), 0)
        self.assertEqual(len(self.launched), 2)
        self.assertEqual(s.state["resets"][0]["kind"], "SAFETY_RECHECK")

    def test_four_failed_resets_keep_recovering(self):
        crash = [({"state": "running"}, None), (None, 1)]
        s = self.make([crash, crash, crash, crash, [USER_STOP]])
        self.assertEqual(s.run(), 0)
        self.assertEqual(len(self.launched), 5)
        self.assertEqual(json.loads(sup.STATE_PATH.read_text(encoding="utf-8"))["consecutive_resets"], 4)
        # every relaunch resumes the same progress; the serial is not switched
        self.assertTrue(all("--resume" in cmd for cmd, _ in self.launched[1:]))

    def test_reset_requested_then_stable_clears_counter(self):
        t = [0.]
        stable = [({"state": "running", "steps": i, "inputs": i, "updated": i * 10.,
                    "serial": "d70a3fe"}, None) for i in range(32)]
        s = self.make([[({"state": "reset_requested", "reason": "BOUNDARY_UNCONFIRMED", "serial": "d70a3fe"}, None),
                        (None, sleep_cmd.EXIT_RESET_REQUESTED)], stable + [USER_STOP]])
        s.clock = s.wall = lambda: t[0]
        s.sleep = lambda _: t.__setitem__(0, t[0] + 10.)
        self.assertEqual(s.run(), 0)
        self.assertEqual(s.state["consecutive_resets"], 0)
        self.assertEqual(s.state["resets"][-1]["result"], "RECOVERED")
        cmd, env = self.launched[1]
        self.assertIn("--serial", cmd)
        self.assertEqual(cmd[cmd.index("--serial") + 1], "d70a3fe")
        self.assertEqual(env["PMS_SUPERVISOR_LAUNCH"], "2")

    def test_hang_is_killed_and_reset(self):
        old = sup.time.time() - 10_000
        hung = [({"state": "running", "updated": old}, None)] * 3
        s = self.make([hung, [USER_STOP]])
        self.assertEqual(s.run(), 0)
        self.assertEqual(len(s.killed), 1)
        self.assertEqual(s.state["resets"][0]["kind"], "HANG")

    def test_user_pause_is_never_treated_as_hang(self):
        old = sup.time.time() - 10_000
        paused = [({"state": "user_paused", "updated": old}, None)] * 5 + [USER_STOP]
        s = self.make([paused])
        self.assertEqual(s.run(), 0)
        self.assertEqual(s.killed, [])

    def test_refuses_when_another_patrol_process_runs(self):
        s = self.make([[USER_STOP]])
        s.processes = lambda exclude=(): [4242]
        with mock.patch.object(s, "wait_before_reset", side_effect=[True, False]):
            self.assertEqual(s.run(), 0)
        self.assertEqual(self.launched, [])


class ClassificationTests(unittest.TestCase):
    def test_reset_eligibility(self):
        for reason in ("BOUNDARY_UNCONFIRMED：x", "PHONE_STATUS_FAILED: timed out", "UNEXPECTED_ERROR：ValueError",
                       "RANK_UP_UNRESOLVED：loop", "CAPTURE_INVALID：black", "SALE_UNCERTAIN",  # v18 audit only
                       "HUMAN_ACTIVE：x", "MANUAL_RECOVERY_UNKNOWN：x"):          # v17x
            self.assertTrue(sleep_cmd.reset_eligible(reason), reason)
        for reason in ("OTHER_APP_FOREGROUND: x", "LOCK_HELD",
                       "SCREEN_OFF_OR_LOCKED: x", "DEVICE_UNAVAILABLE", "USER_STOP",
                       "ADB_FAILED rc=1: device offline", "ACCOUNT_MISMATCH", "RULES_CHANGED"):
            self.assertFalse(sleep_cmd.reset_eligible(reason), reason)

    def test_status_timeout_after_host_sleep_is_transport_loss(self):
        text = ("PHONE_STATUS_FAILED: Command '['adb', 'shell', 'dumpsys', 'window']' timed out after "
                "-1228.186999999998 seconds")
        self.assertTrue(sleep_reconnect.transport_lost(sleep_cmd.guard.GuardError(text)))
        self.assertFalse(sleep_reconnect.transport_lost(sleep_cmd.guard.GuardError("PHONE_STATUS_FAILED: parse")))

    def test_display_keeps_stop_codes(self):
        self.assertEqual(sleep_cmd.display_step("UNKNOWN_SCREEN：正在重新辨識"), "UNKNOWN_SCREEN：正在重新辨識")
        self.assertIn("結果待確認", sleep_cmd.display_step("help helper 已送出單次點擊；結果 UNKNOWN"))

    def test_heartbeat_disabled_without_supervisor_and_atomic_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hb.json"
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(sleep_cmd.SUPERVISOR_ENV, None)
                hb = sleep_cmd.Heartbeat(path)
                hb.set("running")
                self.assertFalse(path.exists())
            with mock.patch.dict(os.environ, {sleep_cmd.SUPERVISOR_ENV: "job1"}):
                hb = sleep_cmd.Heartbeat(path)
                hb.manual = lambda: True
                hb.step(5)
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual((data["job"], data["state"], data["steps"]), ("job1", "manual_wait", 1))

    def test_other_app_passive_wait_returns_after_focus_comes_back(self):
        phone = mock.Mock()
        phone.owns_input = True
        phone.frames = []
        calls = [sleep_cmd.guard.GuardError("OTHER_APP_FOREGROUND: x (focus=com.miui.notes/A)")] * 2 + [None]

        def verify(*a, **k):
            value = calls.pop(0)
            if value:
                raise value
        rec = sleep_reconnect.ConnectionRecovery(phone, verify)
        with mock.patch.object(sleep_reconnect, "OTHER_APP_POLL_SECONDS", 0.0):
            self.assertEqual(rec._await_foreground_return(sleep_cmd.guard.GuardError("OTHER_APP_FOREGROUND: x")),
                             "OTHER_APP_CLOSED")
        phone.controls.assert_not_called()


def _phone_frame(path):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    scaled = cv2.resize(image, (1220, 2169), interpolation=cv2.INTER_CUBIC)
    top = (2712 - 2169) // 2
    return cv2.copyMakeBorder(scaled, top, 2712 - 2169 - top, 0, 0, cv2.BORDER_REPLICATE)


@unittest.skipUnless(FRAMES.is_dir(), "rank-up video frames missing")
class RankUpCardTests(unittest.TestCase):
    def reader(self, frame, *, header="卡比獸評價・大師6", calls=None):
        r = ev.EventReader(ocr=lambda f, **k: [])
        box = ev._Screen(frame, r.templates).dialog()

        def ocr(image, **k):
            if calls is not None:
                calls.append(1)
            g = (image[:, :, 1].astype(int) > 170) & (image[:, :, 1].astype(int) - image[:, :, 2] > 50)
            ys, xs = np.nonzero(g[1500:2200])
            lines = [ev.TextLine(header, box[0] + 100, box[1] - 110, 500, 50),
                     ev.TextLine("合計140種", box[0] + 300, box[1] + 300, 300, 60)]
            if len(xs) > 500:
                cx, cy = int(np.median(xs)), int(np.median(ys)) + 1500
                lines.append(ev.TextLine("OK", cx - 30, cy - 25, 60, 50))
            return lines
        r.ocr = ocr
        return r

    def test_card_with_ok_is_recognised_as_automatic_exit(self):
        for name in ("frame0360_card_with_ok.png", "frame0660_card_with_ok_repeat.png"):
            frame = _phone_frame(FRAMES / name)
            step = self.reader(frame).interruption(frame)
            self.assertEqual((step.kind, step.result), ("RECOVER_TAP", "RANK_UP_CARD"), name)
            self.assertTrue(1700 < step.point[1] < 2200 and abs(step.point[0] - 610) < 60)

    def test_no_ocr_and_no_tap_before_ok_or_outside_card(self):
        for name in ("frame0300_card_no_ok_counting.png", "frame0345_card_text_no_ok.png",
                     "frame0400_camp_after_ok.png", "frame0120_dim_camp_animation.png",
                     "frame0255_band_ok_repeat_bug.png", "frame0675_card_fading_after_ok.png"):
            frame = _phone_frame(FRAMES / name)
            calls = []
            step = self.reader(frame, calls=calls).interruption(frame)
            self.assertFalse(step and step.kind == "RECOVER_TAP" and step.result == "RANK_UP_CARD", name)
            self.assertEqual(calls, [], name)

    def test_other_header_text_is_not_accepted(self):
        frame = _phone_frame(FRAMES / "frame0360_card_with_ok.png")
        self.assertIsNone(self.reader(frame, header="購買鑽石").interruption(frame))

    def test_rank_up_card_is_automatic(self):
        import sleep_loop
        self.assertIn("RANK_UP_CARD", sleep_loop.AUTOMATIC_NOTICES)
        self.assertIn("RANK_UP_UNRESOLVED", sleep_cmd.AUTO_RESUME_CODES)


if __name__ == "__main__":
    unittest.main()
