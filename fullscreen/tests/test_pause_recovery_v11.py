"""v11 (2026-11-25): fewer full (P-to-resume) pauses, same safety rules.

Most recent full pause: 2026-11-25 06:37:02, cycle 19, lap 3 left, drags 7
and 8 (`BOUNDARY_UNCONFIRMED：相鄰兩次拖曳均無法可靠估算位移`). At the left
camera limit both drags made the view spring back 3 working px AGAINST the
drag. motion() classed that as UNKNOWN; two UNKNOWN drags stopped the CMD at
"按 P". Evidence: patrol_data/datasets/anomalies/edge_rebound_20261125/README.md.

Real-frame tests read the original screenshots in patrol_data/runs and skip
when the run folders are absent. No ADB is used anywhere in this file.
"""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import patrol_guard as guard  # noqa: E402
import sleep_cmd as cmd  # noqa: E402
import sleep_loop as loop  # noqa: E402
from sleep_loop import Engine, EngineBlocked, HumanIntervention  # noqa: E402
from test_sleep_loop import FakePhone, FakeVision, scene  # noqa: E402

RUNS = ROOT / "patrol_data" / "runs"
SHOTS = {
    # 06:37 stop (cmd-053607-6688989e): before, early (0.45 s), settled (1.1 s)
    "left7": ("2026-11-25/cmd-053607-6688989e", "f4035534e19df553a36ab2aa860780513901b2f63bcb447e3f1d70f60d94e1c2",
              "bbf3b95ce3e5c7bcd6021f2b62b6a41e22e6881a26d9a1cb6a8ad78fdd319ff9",
              "3a99339a77dc18353bccd9080e37f410cc3def8f34d6003f3f9dfe1fbe67eafb"),
    "left8": ("2026-11-25/cmd-053607-6688989e", "1e407f01f1ccdf79126d48064565322b0ceb9cf25d09f9966a6ac90ae5f0559d",
              "0eda29394596484dab6b4b87c3f23f93b6118ca71d874f12823e96c8c77dd476",
              "c09353fe8b0716321235239a7ad56f7b0a1eb533fed2d8ad43ba3db8caa66550"),
    # cycle 18 lap 3 down drag 6 (vertical rebound; final boundary = pre-drag view)
    "down6": ("2026-11-25/cmd-053607-6688989e", "7a7d72ca62b803bda21d40ae8366e8a9aaf57dd940af9201eed23d6b5617295a",
              "f718449c90c88d9e7120f374fbb23a6eb13ce7779d0af6df992594f46ff712d1",
              "655942c31f85cc727c41645de9758b150f7868e432800dd0489f659a2a7c4ec0"),
    # mid-map UNKNOWN (camera later moved 450 native px further left): never a rebound
    "midmap": ("2026-11-25/cmd-012910-55773035", "17349ee6e1b72db03e3457d474008672a78c6120efdcbc3532ebefed0346b38a",
               "8af3e9e37f0d2ce76e07cbc2b7eb3e277c3239440a5fbf442865b5d11e5fe8e2",
               "5add6a210a3cea7d0cd0c6f1749dd0ae63166e67df0fd8c05d3229517f4d3b95"),
}


class RealFrameReboundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sleep_vision import Vision, read_image
        cls.vision = Vision(ROOT)
        cls.views = {}
        for key, (folder, *names) in SHOTS.items():
            paths = [RUNS / folder / "screenshots" / (n + ".png") for n in names]
            if not all(p.exists() for p in paths):
                continue
            cls.views[key] = [cls.vision.inspect(read_image(p)) for p in paths]

    def frames(self, key):
        if key not in self.views:
            self.skipTest("本機未附原始執行截圖")
        return self.views[key]

    def test_0637_stop_frames_are_verified_left_rebounds(self):
        for key in ("left7", "left8"):
            before, early, late = self.frames(key)
            with self.subTest(drag=key):
                # Unchanged motion() semantics: still UNKNOWN for both frames.
                self.assertEqual(self.vision.motion(before, early, "left"), "UNKNOWN")
                self.assertEqual(self.vision.motion(before, late, "left"), "UNKNOWN")
                a = self.vision.edge_rebound(before, early, "left")
                b = self.vision.edge_rebound(before, late, "left")
                self.assertIsNotNone(a)
                self.assertIsNotNone(b)
                # Opposite to the left drag (background moved left), pure x axis.
                self.assertLess(b[0], 0)
                self.assertEqual(b[1], 0)
                self.assertLessEqual(abs(a[0] - b[0]), 4)

    def test_rebound_requires_reverse_direction(self):
        before, _, late = self.frames("left7")
        # The same pair seen as a forward displacement is not a rebound.
        self.assertIsNone(self.vision.edge_rebound(late, before, "left"))
        # Wrong axis is not a rebound either.
        self.assertIsNone(self.vision.edge_rebound(before, late, "up"))

    def test_vertical_rebound_at_lower_limit(self):
        before, early, late = self.frames("down6")
        b = self.vision.edge_rebound(before, late, "down")
        self.assertIsNotNone(b)
        self.assertEqual(b[0], 0)
        self.assertGreater(b[1], 0)
        self.assertIsNotNone(self.vision.edge_rebound(before, early, "down"))

    def test_mid_map_unknown_is_never_a_rebound(self):
        before, early, late = self.frames("midmap")
        self.assertIsNone(self.vision.edge_rebound(before, late, "left"))
        self.assertIsNone(self.vision.edge_rebound(before, early, "left"))


EDGE_BALLOONS = {
    # left screen edge, cycle 13 (2026-11-25 01:29 segment): help balloon over Heracross
    "left": ("2026-11-25/cmd-012910-55773035", "20a20974f2403a527078eab0a2a4438bb040bed65c20b539488bffda5ee83b6b", (0, 525, 27, 33)),
    # right screen edge (2026-11-24 23:48 segment): help balloon over Shuckle
    "right": ("2026-11-24/cmd-234856-ce53eabe", "3634890914bf9eff056cd12a61593137728b3fd7ddf5df3cecd2996d246c2d90", (463, 619, 25, 31)),
}


class EdgeBalloonTests(unittest.TestCase):
    """v11 help/candy sensitivity: balloons cut by the screen edge become
    reframe hints only (never a tap); thresholds per kind are recorded."""

    @classmethod
    def setUpClass(cls):
        from sleep_vision import Vision
        cls.vision = Vision(ROOT)

    def frame(self, key):
        from sleep_vision import read_image
        folder, name, box = EDGE_BALLOONS[key]
        path = RUNS / folder / "screenshots" / (name + ".png")
        if not path.exists():
            self.skipTest("本機未附原始執行截圖")
        return read_image(path), box

    def test_edge_balloon_is_a_reframe_hint_and_never_a_tap(self):
        import cv2
        import sleep_vision as sv
        for key in EDGE_BALLOONS:
            with self.subTest(edge=key):
                image, (x, y, w, h) = self.frame(key)
                small = cv2.resize(image, sv.WORK, interpolation=cv2.INTER_AREA)
                centre = (x + w // 2, y + h // 2)
                whole = self.vision._find_bubbles(small)
                self.assertFalse([b for b in whole if abs(b[1][0]-centre[0]) < 7 and abs(b[1][1]-centre[1]) < 7])
                edges = []
                self.vision._find_bubbles(small, edges)
                self.assertTrue([b for b in edges if b[0] == "help" and abs(b[1][0]-centre[0]) < 7
                                 and abs(b[1][1]-centre[1]) < 7])
                self.vision._inspection_key = None
                view = self.vision.inspect(image)
                hint = sv.native(*centre)
                self.assertTrue([r for r in view.reframe_bubbles
                                 if r[0] == "help" and r[2] is None and abs(r[1][0]-hint[0]) <= 20])
                self.assertFalse([t for t in view.targets if t.bubble and abs(t.bubble[0]-hint[0]) <= 40
                                  and abs(t.bubble[1]-hint[1]) <= 40])

    def test_edge_hints_can_be_switched_off(self):
        import cv2
        import sleep_vision as sv
        image, _ = self.frame("left")
        small = cv2.resize(image, sv.WORK, interpolation=cv2.INTER_AREA)
        with patch.object(sv, "BUBBLE_EDGE_REFRAME", False):
            edges = []
            self.vision._find_bubbles(small, edges)
        self.assertEqual(edges, [])

    def test_threshold_values_recorded(self):
        import sleep_vision as sv
        self.assertEqual(sv.BUBBLE_INK_OVERLAP, {"help": 0.68, "candy": 0.68})
        self.assertEqual(sv.BUBBLE_INK_ERROR, {"help": 48.0, "candy": 50.0})


class ReboundVision(FakeVision):
    def __init__(self):
        super().__init__()
        self.rebound = None

    def edge_rebound(self, before, after, direction):
        return self.rebound


class EngineRecoveryTests(unittest.TestCase):
    def setUp(self):
        # v15 early turn / start re-init are covered in test_v15_patrol_notices.py; these
        # tests keep checking the two-still-drag rule and the 24-drag halt.
        for name, value in (("VERIFIED_EDGE_TOLERANCE", -1.0), ("START_REINITS_PER_CYCLE", 0)):
            patcher = patch.object(loop, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.data = {"sessions": {}, "runs": {}, "devices": {"poco-f6-usb": {"binding_status": "VERIFIED"}},
                     "accounts": {"test-account": {"identity_status": "VERIFIED"}}}
        self.phone, self.vision = FakePhone(), ReboundVision()
        self.engine = Engine(self.vision, self.phone, state_edit=self.edit,
                             state_read=lambda: deepcopy(self.data), events=SimpleNamespace(popup=lambda *a: None))

    @contextmanager
    def edit(self):
        draft = deepcopy(self.data)
        yield draft
        self.data = draft

    def run_state(self):
        return self.data["runs"][self.engine.cycle_id]

    def to_lap_one(self):
        self.engine.start()
        for _ in range(4):  # seek-left and seek-down, two still drags each
            self.engine.step()
        self.assertEqual(loop.Engine._stage(self.run_state(), self.run_state()["cmd_checkpoint"])[0],
                         "patrol:lap-1-up")

    def test_two_verified_rebounds_complete_the_direction(self):
        self.to_lap_one()
        self.vision.motion_result = "UNKNOWN"
        self.vision.rebound = (0, -8)
        first = self.engine.step()
        self.assertIn("邊界回彈", first)
        self.assertIn("NO_MOVEMENT_CONFIRMED", first)
        cp = self.run_state()["cmd_checkpoint"]
        self.assertEqual(cp["still"], 1)
        self.assertEqual(cp["position"], [0.0, -8.0])
        self.assertEqual(cp["edge_rebounds"][-1]["stage"], "patrol:lap-1-up")
        self.assertFalse(cp.get("unresolved_motion"))
        self.engine.step()
        stage = self.run_state()["direction_stages"][-1]
        self.assertEqual((stage["lap"], stage["direction"]), (1, "up"))
        self.assertEqual(stage["boundary_basis"], "two_valid_still_drags_incl_edge_rebound")
        self.assertEqual(len(self.phone.swipes), 6)

    def test_unsettled_rebound_stays_unknown(self):
        self.to_lap_one()
        self.vision.motion_result = "UNKNOWN"
        with patch.object(self.vision, "edge_rebound", side_effect=[(0, -8), None]):
            message = self.engine.step()
        self.assertIn("UNKNOWN", message)
        self.assertEqual(self.run_state()["cmd_checkpoint"]["still"], 0)
        self.assertEqual(self.run_state()["cmd_checkpoint"]["unknown"], 1)

    def test_rebound_after_still_ends_stage_and_moved_resets(self):
        self.to_lap_one()
        self.vision.motion_result = "UNKNOWN"
        self.vision.rebound = (0, -30)
        self.engine.step()                      # rebound: still 1
        self.vision.motion_result, self.vision.last_shift = "MOVED", (0, 30)
        self.vision.rebound = None
        self.engine.step()                      # back to the limit: still 0
        self.assertEqual(self.run_state()["cmd_checkpoint"]["still"], 0)
        self.vision.motion_result = "NO_MOVEMENT_CONFIRMED"
        self.engine.step()                      # still 1
        self.vision.motion_result, self.vision.rebound = "UNKNOWN", (0, -29)
        self.engine.step()                      # rebound: still 2 -> boundary
        self.assertEqual(self.run_state()["direction_stages"][-1]["direction"], "up")

    def test_two_unknown_drags_reobserve_without_input_then_continue(self):
        self.to_lap_one()
        self.vision.motion_result = "UNKNOWN"
        swipes = len(self.phone.swipes)
        self.engine.step()
        message = self.engine.step()
        self.assertIn("停止拖曳，未送出操作", message)
        self.assertIn(f"1/{loop.MOTION_RECOVERY_PER_STAGE}", message)
        self.assertEqual(len(self.phone.swipes), swipes + 2)   # only the two real drags
        self.assertFalse(self.phone.taps)
        cp = self.run_state()["cmd_checkpoint"]
        self.assertEqual((cp["unknown"], cp["still"]), (0, 0))
        self.assertEqual(cp["motion_recovery"], {"patrol:lap-1-up": 1})
        self.assertEqual(self.run_state()["attempts"]["patrol:lap-1-up"], 2)  # attempts kept (AGENTS 14.6)
        # Same stage continues and can still complete from real still drags.
        self.vision.motion_result = "NO_MOVEMENT_CONFIRMED"
        self.engine.step()
        self.engine.step()
        self.assertEqual(self.run_state()["direction_stages"][-1]["direction"], "up")
        self.assertEqual(self.run_state()["attempts"]["patrol:lap-1-up"], 4)

    def test_recovery_budget_per_stage_then_host_resume_block(self):
        self.to_lap_one()
        self.vision.motion_result = "UNKNOWN"
        for _ in range(loop.MOTION_RECOVERY_PER_STAGE):
            self.engine.step()
            self.assertIn("停止拖曳", self.engine.step())
        self.engine.step()
        with self.assertRaisesRegex(EngineBlocked, "BOUNDARY_UNCONFIRMED：相鄰兩次") as caught:
            self.engine.step()
        self.assertEqual(caught.exception.recovery, "resume")
        self.assertFalse(self.run_state()["completed_laps"])
        self.assertFalse(self.run_state()["direction_stages"])

    def test_24_drag_limit_hints(self):
        self.to_lap_one()
        self.run_state()["attempts"]["patrol:lap-1-up"] = 24
        with self.assertRaisesRegex(EngineBlocked, "24") as caught:
            self.engine.step()
        self.assertEqual(caught.exception.recovery, "reset_cycle")
        self.assertEqual(self.engine._limit_recovery("home:right"), "resume")
        self.run_state()["home_searches"] = [{}] * (loop.HOME_RETURN_SEARCHES - 1)
        self.assertEqual(self.engine._limit_recovery("home:right"), "reset_cycle")

    def test_reframe_pans_capped_below_move_limit(self):
        self.engine.start()
        self.run_state()["attempts"]["reframe-bubble-help"] = loop.REFRAME_PANS_PER_CYCLE
        self.phone.frame = scene(edges=(("help", (500, 715), (500, 870)),))
        message = self.engine.step()
        self.assertIn("邊緣氣泡調整平移已達上限", message)
        self.assertEqual(self.run_state()["attempts"]["reframe-bubble-help"], loop.REFRAME_PANS_PER_CYCLE)

    def test_auto_reset_archives_unfinished_cycle_like_restart(self):
        self.to_lap_one()
        old = self.engine.cycle_id
        self.engine.suspend("BOUNDARY_UNCONFIRMED：patrol:lap-1-up 已達 24 次拖曳")
        self.assertEqual(self.engine.reset_pending_cycle("AUTO_RESET_AFTER_BLOCK：x"), old)
        self.assertEqual(self.data["runs"][old]["status"], "ABORTED")
        self.assertIsNone(self.data["runs"][old]["completed_at"])
        self.engine.start()
        self.assertNotEqual(self.engine.cycle_id, old)
        self.assertEqual(self.run_state()["completed_laps"], 0)
        self.assertEqual(self.run_state()["attempts"], {})


def blocked(reason, hint=None):
    exc = EngineBlocked(reason)
    exc.recovery = hint
    return exc


class RecoveryPlanTests(unittest.TestCase):
    def setUp(self):
        self.t = [1000.0]
        clock = lambda: self.t[0]  # noqa: E731
        self.auto = cmd.AutoResume(clock)
        self.reset = cmd.AutoResume(clock, limit=cmd.CYCLE_RESET_LIMIT, window=cmd.CYCLE_RESET_WINDOW_SECONDS,
                                    codes=cmd.CYCLE_RESET_CODES)

    def plan(self, exc):
        return cmd.recovery_plan(exc, self.auto, self.reset)

    def test_unchanged_stops_still_wait_for_p(self):
        for exc in (blocked("LOCK_HELD：先前的工作階段仍持有輸入權"),
                    blocked("SALE_UNCERTAIN：出售額度已保留"),
                    blocked("SCENE_CHANGED：原循環場景 cyan_grass 與目前 canyon 不同"),
                    blocked("RULES_CHANGED：x"),
                    guard.GuardError("OTHER_APP_FOREGROUND: Pokémon Sleep focus unconfirmed"),
                    guard.GuardError("SCREEN_OFF_OR_LOCKED: not confirmed Awake"),
                    guard.GuardError("DEVICE_UNAVAILABLE：找不到可用的裝置"),
                    HumanIntervention("非預期營地鏡頭變化：TRANSLATED")):
            with self.subTest(reason=str(exc)):
                self.assertIsNone(self.plan(exc))
        self.assertFalse(self.auto.used or self.reset.used)

    def test_v17x_unknown_manual_screens_are_resumed(self):
        # v17x (user rule 2026-12-01 15:03, 9 h goal): retried, not final stops.
        for reason in ("HUMAN_ACTIVE：x", "MANUAL_RECOVERY_UNKNOWN：x", "UNSUPPORTED_CAMP_SCENE：x"):
            self.assertEqual(self.plan(blocked(reason)), "resume", reason)

    def test_boundary_unknown_resumes_then_resets_then_pauses(self):
        exc = blocked("BOUNDARY_UNCONFIRMED：相鄰兩次拖曳均無法可靠估算位移（patrol:lap-3-left …）", "resume")
        for _ in range(cmd.AUTO_RESUME_LIMIT):
            self.assertEqual(self.plan(exc), "resume")
        for _ in range(cmd.CYCLE_RESET_LIMIT):
            self.assertEqual(self.plan(exc), "reset_cycle")
        self.assertIsNone(self.plan(exc))
        self.t[0] += cmd.AUTO_RESUME_WINDOW_SECONDS
        self.assertEqual(self.plan(exc), "resume")

    def test_patrol_drag_limit_goes_straight_to_reset(self):
        exc = blocked("BOUNDARY_UNCONFIRMED：patrol:lap-2-down 已達 24 次拖曳", "reset_cycle")
        self.assertEqual(self.plan(exc), "reset_cycle")
        self.assertFalse(self.auto.used)

    def test_legacy_codes_and_capture(self):
        self.assertEqual(self.plan(blocked("STALE_FRAME：三次重新定位仍無法在輸入前確認畫面")), "resume")
        self.assertEqual(self.plan(guard.GuardError("CAPTURE_INVALID：重新讀取三次仍無有效影像。")), "resume")
        self.t[0] += 10 * cmd.AUTO_RESUME_WINDOW_SECONDS
        # Unknown screens are not geometry: no cycle reset once resume is spent.
        for _ in range(cmd.AUTO_RESUME_LIMIT):
            self.assertEqual(self.plan(blocked("UNKNOWN_SCREEN：x")), "resume")
        self.assertIsNone(self.plan(blocked("UNKNOWN_SCREEN：x")))
        self.assertIsNone(self.plan(guard.GuardError("CAPTURE_INVALID：x")))


class HostLoopTests(unittest.TestCase):
    def run_cmd(self, engine, controls=None):
        phone = Mock(metrics={})
        phone.exclusive.side_effect = lambda: nullcontext()
        controls = controls or Mock()
        stdin = Mock()
        stdin.isatty.return_value = True
        with (patch.object(cmd, "Controls", return_value=controls), patch.object(cmd, "Phone", return_value=phone),
              patch.object(cmd, "verify_binding", return_value=(
                  {"game_version": {"name": "offline"}}, {"foreground": guard.PACKAGE},
                  {"spec_version": "offline", "sha256": "hash"})),
              patch("sleep_vision.Vision"), patch.object(loop, "Engine", return_value=engine),
              patch("sleep_reconnect.ConnectionRecovery") as connection, patch("sleep_manual.ManualRecovery"),
              patch.object(cmd.sys, "stdin", stdin), patch("builtins.print")):
            connection.return_value.recover.return_value = None
            with self.assertRaises(cmd.Stopped):
                cmd.run(SimpleNamespace(diagnose=False, cycles=None))
        return phone, controls

    def engine(self, *steps):
        engine = Mock()
        engine.start.return_value = "循環 1，已完成 0/3 圈"
        engine.reset_pending_cycle.return_value = None
        engine.read.return_value = {"sessions": {}, "runs": {}}
        engine.step.side_effect = [*steps, cmd.Stopped()]
        return engine

    def test_0637_class_stop_now_resumes_after_fixed_wait(self):
        engine = self.engine(blocked("BOUNDARY_UNCONFIRMED：相鄰兩次拖曳均無法可靠估算位移（x）", "resume"))
        phone, controls = self.run_cmd(engine)
        # v35e-03 (F.70): a program-error recovery waits the fixed 30 s.
        controls.wait.assert_called_once_with(cmd.PROGRAM_ERROR_WAIT_SECONDS)
        controls.await_resume.assert_not_called()
        self.assertEqual(engine.start.call_count, 2)          # same cycle resumed
        self.assertEqual(engine.reset_pending_cycle.call_count, 1)  # only the launch reset

    def test_reset_hint_archives_cycle_after_wait(self):
        engine = self.engine(blocked("BOUNDARY_UNCONFIRMED：patrol:lap-1-up 已達 24 次拖曳", "reset_cycle"))
        self.run_cmd(engine)
        reasons = [c.args[0] for c in engine.reset_pending_cycle.call_args_list]
        self.assertEqual(reasons[0], "CMD_RESTART_RESET")
        self.assertTrue(reasons[1].startswith("AUTO_RESET_AFTER_BLOCK：BOUNDARY_UNCONFIRMED"))

    def test_p_during_reset_wait_cancels_reset_and_keeps_cycle(self):
        controls = Mock()
        controls.wait.side_effect = cmd.Paused()
        engine = self.engine(blocked("BOUNDARY_UNCONFIRMED：patrol:lap-1-up 已達 24 次拖曳", "reset_cycle"))
        self.run_cmd(engine, controls)
        controls.await_resume.assert_called_once()
        self.assertEqual([c.args[0] for c in engine.reset_pending_cycle.call_args_list], ["CMD_RESTART_RESET"])

    def test_non_recoverable_stop_waits_for_p_with_full_record(self):
        engine = self.engine(blocked("LOCK_HELD：工作階段擁有權已改變"))
        phone, controls = self.run_cmd(engine)
        controls.wait.assert_not_called()
        controls.await_resume.assert_called_once()
        self.assertTrue(controls.paused)
        records = [c.args[0] for c in phone.record.call_args_list]
        record = next(r for r in records if r.startswith("完全暫停紀錄"))
        self.assertIn("需按 P 恢復", record)
        self.assertIn("LOCK_HELD", record)
        self.assertIn(cmd.PROGRAM_VERSION, record)
        self.assertIn("不屬自動復原範圍", record)

    def test_unexpected_fault_is_bounded_and_does_not_close_cmd(self):
        faults = [IndexError("odd frame")] * (cmd.AUTO_RESUME_LIMIT + 1)
        engine = self.engine(*faults)
        phone, controls = self.run_cmd(engine)
        self.assertEqual(controls.wait.call_count, cmd.AUTO_RESUME_LIMIT)
        controls.await_resume.assert_called_once()
        records = [c.args[0] for c in phone.record.call_args_list]
        self.assertTrue(any("UNEXPECTED_ERROR：IndexError" in r for r in records))
        self.assertTrue(any(r.startswith("完全暫停紀錄") and "額度已用完" in r for r in records))

    def test_user_p_pause_is_never_auto_resumed(self):
        engine = self.engine(cmd.Paused())
        phone, controls = self.run_cmd(engine)
        controls.wait.assert_not_called()
        controls.await_resume.assert_called_once()


class PathAndConstantTests(unittest.TestCase):
    def test_home_pc_evidence_maps_into_this_project(self):
        old = (r"C:\Users\example\old folder\Pokémon Sleep\patrol_data\runs\2026-11-25"
               r"\cmd-053607-6688989e\screenshots\abc.png")
        mapped = guard.local_path(old)
        self.assertEqual(mapped, guard.DATA / "runs" / "2026-11-25" / "cmd-053607-6688989e" / "screenshots" / "abc.png")
        current = guard.DATA / "runs" / "x.png"
        self.assertEqual(guard.local_path(str(current)), current)
        self.assertEqual(guard.local_path(r"C:\elsewhere\image.png"), Path(r"C:\elsewhere\image.png"))

    def test_protected_manual_wait_unchanged(self):
        import sleep_manual
        self.assertEqual(sleep_manual.MANUAL_WAIT_SECONDS, 120.0)
        self.assertEqual(sleep_manual.MAX_WAIT_WINDOWS, 3)
        self.assertEqual(cmd.AUTO_RESUME_WAIT_SECONDS, 120.0)


if __name__ == "__main__":
    unittest.main()
