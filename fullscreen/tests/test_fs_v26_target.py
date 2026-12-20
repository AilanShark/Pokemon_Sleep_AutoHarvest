"""v26: calibrated anti-rebound target camera, false-human cross-check and the
separate skill-zoom return budget. Real calibration frames from 2026-12-07
21:08-21:42 (patrol_data/datasets/fs_v26) and the 18:35:57 evidence."""
import json
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import ANY, Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import patrol_guard as guard
import sleep_camera as cam
import sleep_loop as loop

D = ROOT / "patrol_data" / "datasets" / "fs_v26"
S = ROOT / "patrol_data" / "runs" / "2026-12-07" / "cmd-111058-b0faaeaa" / "screenshots"
NIGHT = [S / "0dcfe08b8c52e03ee5b5d04485c5f78c8fa7c3eb560049dc6b0e84e96ac9f8b0.png",
         S / "18039ab1480b6c9075bd4ab98a276fed0892fba824bbf4ac255be0b0c58de91a.png"]


def read(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), 1)


def work(image):
    return cv2.resize(image, (1866, 1166), interpolation=cv2.INTER_AREA)


def profile_env():
    guard.PROFILE = "mumu-0-fs"
    profile = guard.read_json(guard.DATA / "config" / "devices.json")["profiles"][guard.PROFILE]
    profile["game_version"]["name"] = "3.10.0"
    return profile, cam.environment("taupe_hollow", profile)


class TargetGeometry(unittest.TestCase):
    def test_pinch_is_mirrored_about_the_zoom_centre(self):
        veto = np.zeros((1166, 1866), np.uint8)
        start, end = cam.target_pinch(veto)
        self.assertEqual(start, [(170, 1350), (3670, 1350)])
        self.assertEqual(end, [(235, 1350), (3605, 1350)])
        for (a, b) in zip(start, end):
            self.assertEqual(abs(a[0] - b[0]), cam.TARGET_TRAVEL)
        self.assertEqual((start[0][0] + start[1][0]) / 2, cam.TARGET_CENTER_X)
        # A blocked calibrated row falls back to another clear row, still mirrored.
        veto[round(1300 * 1166 / 2400):round(1400 * 1166 / 2400), :200] = 255
        start, end = cam.target_pinch(veto)
        self.assertNotEqual(start[0][1], 1350)
        self.assertEqual(start[0][0] + start[1][0], 2 * cam.TARGET_CENTER_X)
        self.assertIsNone(cam.target_pinch(np.full((1166, 1866), 255, np.uint8)))

    def test_alignment_bounds(self):
        self.assertTrue(cam.target_aligned(dict(scale=1.01, dx=-20, dy=600)))
        self.assertFalse(cam.target_aligned(dict(scale=1.01, dx=-20, dy=600), True))
        self.assertTrue(cam.target_aligned(dict(scale=.99, dx=5, dy=-150), True))
        self.assertFalse(cam.target_aligned(dict(scale=1.149, dx=155, dy=0)))
        self.assertFalse(cam.target_aligned(dict(scale=1.0, dx=-310, dy=0)))
        self.assertFalse(cam.target_aligned(None))

    def test_only_the_calibrated_area_has_a_target(self):
        self.assertIsNone(cam.target_environment({"scene": "cyan_grass"}))
        self.assertIsNone(cam.target_environment(None))
        self.assertEqual(cam.target_environment({"scene": "taupe_hollow"})["camera"], cam.TARGET_TAG)


class TargetAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = guard.PROFILE
        cls.profile, cls.env = profile_env()
        cls.camera = cam.Camera(cam.target_environment(cls.env))

    @classmethod
    def tearDownClass(cls):
        guard.PROFILE = cls.saved

    def test_hash_checked_assets_load_both_ends(self):
        c = self.camera
        self.assertIsNotNone(c.reference)
        self.assertEqual(set(c.turns), {"up", "down"})
        spec = json.loads((cam.TARGET_FOLDER / "bounds.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["target"]["scale_vs_default"], .870)
        self.assertEqual(guard.digest((cam.TARGET_FOLDER / "bounds.json").read_bytes()), cam.TARGET_BOUNDS_SHA256)
        with patch.object(cam, "TARGET_BOUNDS_SHA256", "0" * 64):
            with self.assertRaises(guard.GuardError):
                cam.Camera(cam.target_environment(self.env))
        # Another game version never reuses this calibration.
        other = cam.Camera(dict(cam.target_environment(self.env), version="9.9.9"))
        self.assertIsNone(other.reference)

    def test_real_frames_measure_and_prove_only_hard_clamped_ends(self):
        c = self.camera
        expected = {"T870_a": (0, None), "L3_up_final": (392.6, "up"), "L3_up_0": (337.3, None),
                    "L3_down_6": (-407.2, None), "L3_down_7": (-753.1, None),
                    "L3_down_8": (-779.2, "down"), "L3_downB_final": (-779.6, "down")}
        for name, (dy, side) in expected.items():
            image = read(D / (name + ".png"))
            m = c.measure(image)
            self.assertTrue(cam.target_aligned(m), name)
            self.assertAlmostEqual(m["dy"], dy, delta=2, msg=name)
            for direction in ("up", "down"):
                self.assertEqual(bool(c.turn_proof(direction, work(image), image, m)), direction == side, name)
        self.assertAlmostEqual(c.remaining("down", c.measure(read(D / "L3_down_7.png"))), 26.5, delta=2)
        # The page-return default camera and the failing 0.920 level are not the target.
        for name in ("L0_reload7", "L920_up_final", "L4_c970"):
            self.assertFalse(cam.target_aligned(c.measure(read(D / (name + ".png")))), name)

    def test_real_default_frame_has_a_clear_calibrated_pinch(self):
        from sleep_vision import Vision
        from sleep_zoom import landscape_zoom_veto
        native = read(D / "L0_reload7.png")
        plan = cam.target_pinch(landscape_zoom_veto(Vision(guard.ROOT), native))
        self.assertIsNotNone(plan)
        self.assertEqual(plan[0][0][0] + plan[0][1][0], 2 * cam.TARGET_CENTER_X)


class Flow(unittest.TestCase):
    def engine(self, cp=None, manual=False):
        e = loop.Engine.__new__(loop.Engine)
        self.run, self.cp = {}, dict(cp or {})
        @contextmanager
        def edit():
            yield self.run, self.cp, {}, {}
        e._update = edit
        e._state = lambda: (self.run, self.cp, {})
        e.io = NS(native_for=lambda f: f, native_pinch=Mock(), evidence=Mock(return_value="proof"),
                  wait=Mock(), manual_wait=manual, adapter=NS(landscape=True), record=Mock())
        e.vision = Mock()
        e._request_center = Mock(return_value="center")
        e._bounded_wait = Mock(return_value="wait")
        e._record_screen = Mock()
        e.zoom_pending = True
        return e

    def camera(self, match):
        return NS(measure=lambda image: match, path=Path("t.json"), env={"camera": cam.TARGET_TAG}, data={})

    def test_target_releases_the_latch(self):
        e = self.engine(dict(zoom_required=True, camera_attempts=2, target_pinches=1))
        note = e._confirm_target_zoom("frame", {}, self.camera(dict(scale=1.0, dx=0.1, dy=380.0)))
        self.assertIn("防回彈目標鏡頭已核對", note)
        self.assertFalse(e.zoom_pending)
        for key in ("zoom_required", "camera_attempts", "target_pinches"):
            self.assertNotIn(key, self.cp)
        e.io.native_pinch.assert_not_called()

    def default(self, match):
        return Mock(return_value=NS(reference=object(), measure=lambda image: match))

    @patch("sleep_zoom.landscape_zoom_veto", return_value=np.zeros((1166, 1866), np.uint8))
    def test_centred_default_gets_one_calibrated_pinch(self, _veto):
        e = self.engine(dict(zoom_required=True))
        with patch.object(cam, "Camera", self.default(dict(scale=1.0, dx=0.3, dy=0.6))):
            note = e._confirm_target_zoom("frame", {}, self.camera(dict(scale=1.149, dx=155, dy=0)))
        e.io.native_pinch.assert_called_once_with("frame", [(170, 1350), (3670, 1350)],
                                                  [(235, 1350), (3605, 1350)], recheck=ANY)
        self.assertEqual(self.cp["target_pinches"], 1)
        self.assertTrue(self.cp["zoom_required"])
        self.assertIsNone(self.cp["intent"])
        self.assertIn("1/2", note)

    @patch("sleep_zoom.landscape_zoom_veto", return_value=np.zeros((1166, 1866), np.uint8))
    def test_no_zoom_during_manual_wait_and_bounded_pinches(self, _veto):
        e = self.engine(manual=True)
        with patch.object(cam, "Camera", self.default(dict(scale=1.0, dx=0.3, dy=0.6))):
            e._confirm_target_zoom("frame", {}, self.camera(None))
        e.io.native_pinch.assert_not_called()
        self.assertTrue(self.cp["zoom_required"])
        # The post-wait recovery check defers the zoom to the normal step.
        e = self.engine()
        with patch.object(cam, "Camera", self.default(dict(scale=1.0, dx=0.3, dy=0.6))):
            e._confirm_target_zoom("frame", {}, self.camera(None), True)
        e.io.native_pinch.assert_not_called()
        self.assertTrue(self.cp["zoom_required"])
        self.assertFalse(e.zoom_pending)
        # After two pinches without reaching the target: back through the page.
        e = self.engine(dict(target_pinches=2))
        with patch.object(cam, "Camera", self.default(dict(scale=1.0, dx=0.3, dy=0.6))):
            self.assertEqual(e._confirm_target_zoom("frame", {}, self.camera(None)), "center")
        e.io.native_pinch.assert_not_called()
        self.assertNotIn("target_pinches", self.cp)

    def test_unknown_camera_returns_through_the_page(self):
        e = self.engine()
        with patch.object(cam, "Camera", self.default(dict(scale=1.0, dx=-310, dy=0))):
            self.assertEqual(e._confirm_target_zoom("frame", {}, self.camera(None)), "center")
        e.io.native_pinch.assert_not_called()

    def test_skill_zoom_has_its_own_bounded_budget(self):
        for match, cp, budget in ((dict(scale=1.216, dx=40, dy=0), {}, "zoom_realignments"),
                                  (dict(scale=1.0, dx=-300, dy=0), {}, "edge_realignments")):
            e = self.engine(cp)
            e.camera = NS(measure=lambda image, m=match: m)
            e._collect_stationary = lambda a, b: True
            first = NS(image=np.zeros((4, 4, 3), np.uint8))
            self.assertEqual(e._move(first, "frame", first, {}, self.cp, "patrol:lap-1-up", "up"), "center")
            self.assertEqual(self.cp[budget], 1)
        e = self.engine(dict(edge_realignments=3, zoom_realignments=5))
        e.camera = NS(measure=lambda image: dict(scale=1.216, dx=40, dy=0))
        e._collect_stationary = lambda a, b: True
        e._move(first, "frame", first, {}, self.cp, "patrol:lap-1-up", "up")
        self.assertEqual(self.cp["zoom_realignments"], 6)
        e._halt = Mock(side_effect=loop.EngineBlocked("halt"))
        with self.assertRaisesRegex(loop.EngineBlocked, "halt"):
            e._move(first, "frame", first, {}, self.cp, "patrol:lap-1-up", "up")
        self.assertIn("技能縮放", e._halt.call_args[0][1])
        cp = dict(seek="down", edge_realignments=3, zoom_realignments=4, position=[0, -700])
        loop.Engine._advance(dict(completed_laps=0, direction_stages=[]), cp, "down", "frame")
        self.assertNotIn("zoom_realignments", cp)


class StageOrigin(unittest.TestCase):
    """v26b (22:31:51 live, v25d 18:35:53): a skill zoom -> 寶可夢-page return
    cleared edges, so the lap end restarted the lap (2 per cycle, then
    BOUNDARY_UNCONFIRMED). The stage origin survives the return."""
    engine = Flow.engine

    def target(self, dy, side, is_target=True):
        return NS(measure=lambda image: dict(scale=1.0, dx=0.2, dy=dy), target=is_target,
                  remaining=lambda d, m: 0 if d == side else 1000,
                  turn_proof=lambda d, a, b, m: {"side": d} if d == side else None)

    def at_end(self, cp, direction, key, is_target=True):
        e = self.engine(cp)
        self.run.update(completed_laps=0, direction_stages=[], lap_evidence=[])
        e.camera = self.target(392.5 if direction == "up" else -779.4, direction, is_target)
        e._collect_stationary = lambda a, b: True
        e._record_boundary_view = Mock()
        e._recover_missing_edge = Mock(return_value="restart")
        first = NS(image=np.zeros((4, 4, 3), np.uint8))
        return e, e._move(first, "frame", first, self.run, self.cp, key, direction)

    def test_origin_survives_the_page_return_and_allows_the_turn(self):
        cp = dict(seek="down", position=[0, -700], edges={}, first_boundary_evidence="seek-proof")
        run = dict(completed_laps=0, direction_stages=[], lap_evidence=[])
        loop.Engine._advance(run, cp, "down", "seek-end")
        self.assertEqual(cp["target_origin"]["stage"], "patrol:lap-1-up")
        self.assertEqual(cp["target_origin"]["side"], "down")
        e = self.engine(cp)
        e.registrations = {}
        e._mark_camp_return(self.cp, "skill-zoom")
        self.assertEqual(self.cp["edges"], {})
        self.assertFalse(loop.Engine._crossed_from_opposite(self.cp, "up"))
        e, note = self.at_end(self.cp, "up", "patrol:lap-1-up")
        self.assertIn("換向（0/4 圈）", note)
        e._recover_missing_edge.assert_not_called()
        self.assertEqual([s["direction"] for s in self.run["direction_stages"]], ["up"])
        self.assertEqual(self.cp["target_origin"], dict(stage="patrol:lap-1-down", side="up",
                                                        evidence="proof", at=self.cp["target_origin"]["at"]))

    def test_origin_is_only_honoured_for_its_stage_side_and_the_target_camera(self):
        origin = dict(stage="patrol:lap-1-up", side="down")
        for cp, direction, key, is_target in (
                (dict(target_origin=origin), "up", "patrol:lap-1-up", False),   # default camera
                (dict(target_origin=dict(origin, side="up")), "up", "patrol:lap-1-up", True),
                (dict(target_origin=dict(origin, stage="patrol:lap-2-up")), "up", "patrol:lap-1-up", True),
                ({}, "up", "patrol:lap-1-up", True)):
            cp.update(seek=None, position=[0, 0], edges={})
            e, note = self.at_end(cp, direction, key, is_target)
            self.assertEqual(note, "restart")
            self.assertEqual(self.run["direction_stages"], [])

    def test_pre_move_check_and_end_turn_after_the_page_return(self):
        """v26c (22:56:44 live): the step's pre-move edge check runs first."""
        for is_target in (True, False):
            run = dict(completed_laps=1, direction_stages=[], lap_evidence=[])
            cp = dict(seek=None, position=[0, 392], edges={"down": -780}, first_boundary_evidence="p")
            loop.Engine._advance(run, cp, "up", "up-end")
            self.assertEqual(cp["target_origin"]["stage"], "patrol:lap-2-down")
            e = self.engine(cp)
            self.run.update(run)
            e.registrations = {}
            e._mark_camp_return(self.cp, "skill-zoom")
            self.assertEqual(self.cp["edges"], {})
            e.camera = self.target(-779.4, "down", is_target)
            e._collect_stationary = lambda a, b: True
            e._record_boundary_view = Mock()
            e._recover_missing_edge = Mock(return_value="restart")
            first = NS(image=np.zeros((4, 4, 3), np.uint8))
            note = e._patrol_move(first, "frame", first, self.run, self.cp)
            if not is_target:
                self.assertEqual(note, "restart")
                continue
            e._recover_missing_edge.assert_not_called()
            self.assertIn("patrol:lap-2-down 雙幀核對垂直端點 down", note)
            self.assertIn("換向（2/4 圈）", note)
            self.assertEqual(self.run["completed_laps"], 2)
            self.assertEqual(self.cp["target_origin"]["stage"], "patrol:lap-3-up")

    def test_no_origin_after_the_last_lap(self):
        run = dict(completed_laps=3, direction_stages=[dict(lap=4, direction="up")], lap_evidence=[])
        cp = dict(seek=None, position=[0, -700], edges={}, first_boundary_evidence="p",
                  target_origin=dict(stage="patrol:lap-4-down", side="up"))
        loop.Engine._advance(run, cp, "down", "end")
        self.assertEqual(run["completed_laps"], 4)
        self.assertNotIn("target_origin", cp)


class SocialFriendship(unittest.TestCase):
    """v26d (2026-12-08 00:00:40 live): after the candy receipt the game showed
    「友誼度提升／友誼度提升了！／友誼度達到5了。」 with one OK. The reader only
    knew 親密度, so the social flow waited until LOAD_STAGE_TIMEOUT."""

    def test_live_friendship_notice_is_acknowledged(self):
        from sleep_events import EventReader
        reader = EventReader()
        notice = read(D / "social_friendship_000040.png")
        receipt = read(D / "social_receipt_000024.png")
        step = reader.social(receipt, "RESULT")
        self.assertEqual((step.kind, step.result), ("CONFIRMED", "REWARD_CONFIRMED"))
        self.assertEqual(reader.social(receipt, "ACK").next_phase, "RETURN")
        for phase in ("RETURN", "AFTER_FRIENDSHIP"):
            step = reader.social(notice, phase)
            self.assertEqual((step.kind, step.next_phase), ("TAP", "AFTER_FRIENDSHIP"), phase)
            self.assertTrue(step.native)
            # The single green OK of the notice (1280x800 capture: 640, 578).
            self.assertLess(abs(step.point[0] - 1920), 30)
            self.assertLess(abs(step.point[1] - 1734), 30)
        # The receipt is not a friendship notice, and a notice never confirms a receipt.
        self.assertEqual(reader.social(receipt, "RETURN").kind, "WAIT")
        self.assertIsNone(reader.social(notice, "RESULT").result)


class FalseHuman(unittest.TestCase):
    def engine(self, kind, landscape=True):
        e = loop.Engine.__new__(loop.Engine)
        e.io = NS(adapter=NS(landscape=landscape), record=Mock())
        e.vision = NS(background_change=lambda a, b: {"kind": kind, "shift": (0.0, -30.0), "scale": 1.0})
        return e

    def test_night_pair_with_a_still_camera_is_not_a_person(self):
        a, b = [NS(camp=True, image=work(read(p))) for p in NIGHT]
        change = self.engine("TRANSLATED")._guard_geometry(a, b)
        self.assertEqual(change["kind"], "STABLE")
        self.assertEqual(change["vision_kind"], "TRANSLATED")
        self.assertGreaterEqual(change["camera"]["inliers"], loop.CAMERA_STILL_INLIERS)

    def test_real_pan_zoom_and_portrait_keep_the_manual_rule(self):
        pan = [NS(camp=True, image=work(read(D / (n + ".png")))) for n in ("L3_down_5", "L3_down_6")]
        zoom = [NS(camp=True, image=work(read(D / (n + ".png")))) for n in ("T870_a", "L0_reload7")]
        night = [NS(camp=True, image=work(read(p))) for p in NIGHT]
        for kind, pair, landscape in (("TRANSLATED", pan, True), ("SCALE_CHANGED", zoom, True),
                                      ("TRANSLATED", night, False)):
            with self.assertRaises(loop.HumanIntervention):
                self.engine(kind, landscape)._guard_geometry(*pair)


if __name__ == "__main__":
    unittest.main()
