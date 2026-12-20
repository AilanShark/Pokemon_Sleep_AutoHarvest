"""ISS-25. Replay HUD pan accounting in memory without a phone, state file or live camera."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sleep_loop import Engine, EngineBlocked, FrameChanged
from sleep_vision import Target, View


# ledger-465-early.json, 2026-12-14 02:27:05.558, revision 126804.
# These are virtual patrol coordinates. The camera's centre-relative offset
# has a different origin and must not be used as the patrol position.
GREEN = "greengrass_isle"
EDGES = {"up": 1044.0, "down": -1107.4725}
REFERENCE = "58f395fd69281d2982a5ee7f1e6ea5bf67610296a60824b9b53913adc6a41b73"
DOWN = Target("help", "helper", (965, 2211), (993, 1921), owner_box=(798, 2031, 1108, 2578))
UP = Target("help", "helper", (2010, 715), (2030, 472), owner_box=(1830, 538, 2170, 929))


class HudEdgeReplay(unittest.TestCase):
    def prepare(self, side="down", scene=GREEN):
        self.side, self.scene = side, scene
        opposite = "up" if side == "down" else "down"
        self.stage = "patrol:lap-1-" + side
        self.key = "hud-reframe:" + side
        stages = [dict(lap=1, direction="up")] if side == "down" else []
        self.run = dict(trigger_count=465, completed_laps=0, direction_stages=stages,
                        attempts={self.stage: 1})
        self.cp = dict(scene_key=scene, position=[0.0, EDGES[opposite]], edges=dict(EDGES),
                       seek=None, tracks=[], pending_drops=[], still=0, last_stage=self.stage,
                       last_motion="NO_MOVEMENT_CONFIRMED", target_origin=dict(
                           stage=self.stage, side=opposite, evidence="origin.png"))
        self.target = DOWN if side == "down" else UP
        engine = self.engine = Engine.__new__(Engine)

        @contextmanager
        def edit():
            yield self.run, self.cp, {}, {}

        engine._update = edit
        engine.io = NS(adapter=NS(landscape=True), native_for=lambda frame: frame,
                       swipe=Mock(return_value=None), wait=Mock(), evidence=Mock(return_value="pan.png"))
        engine.camera = NS(env={"scene": scene}, data={"sha256": REFERENCE}, target=False,
                           measure=lambda _: dict(scale=1.0, dx=1, dy=677 if side == "down" else -800))
        path = ((1570, 1891), (1570, 1357))
        engine.vision = NS(drag=lambda view, direction, offset: path if direction == "down" else path[::-1],
                           ground=lambda *args: True, motion=Mock(return_value="NO_MOVEMENT_CONFIRMED"))
        engine._capture = lambda: ("after", View(True, scene_key=scene))
        engine._remember_drops = Mock()
        engine.captured_at = 0

    def pan(self, target=None):
        target = target or self.target
        self.assertEqual(self.engine._hud_row_side(target), self.side)
        first = View(True, (target,), scene_key=self.scene)
        current = View(True, (target,), scene_key=self.scene)
        self.engine._hud_decoded_this_step = False
        return self.engine._hud_reframe(first, "before", current, self.run, self.cp, target)

    def test_still_at_opposite_edge_never_proves_requested_edge_or_turn(self):
        for side in ("down", "up"):
            with self.subTest(side=side):
                self.prepare(side)
                original = deepcopy(self.run["direction_stages"])
                pos = self.cp["position"][:]
                self.assertIsInstance(self.pan(), str)
                self.assertEqual(self.cp["last_motion"], "NO_MOVEMENT_CONFIRMED")
                self.assertNotIn(side, self.cp.get("hud_pan_edges", {}))
                self.assertEqual(self.cp["position"], pos)
                self.assertEqual(self.cp["edges"], EDGES)
                self.assertEqual(self.run["direction_stages"], original)
                self.assertEqual(self.run["completed_laps"], 0)
                self.assertEqual(self.run["attempts"][self.key], 1)
                self.assertEqual(self.cp["hud_pan_stage_counts"][self.stage], 1)
                self.assertIn(side + ":1", self.cp["hud_pan_receipts"])
                self.assertIsNone(self.cp["intent"])
                self.engine.io.swipe.assert_called_once()

    def test_v33h_matching_false_receipt_does_not_skip_a_new_pan_or_refund_the_old_one(self):
        self.prepare()
        old = dict(stage=self.stage, side="down", source="3290497297b3a6950c501f13339b628502af81274d26b340c9fbc697568de7a9.png",
                   camera=dict(reference=REFERENCE, offset=[1, 823]),
                   owners=[dict(label="helper", kind="help", body=[965, 2211], bubble=[993, 1921],
                                box=[798, 2031, 1108, 2578], apart=True, isolated=True, peers=[])])
        self.run["attempts"][self.key] = 1
        self.cp.update(hud_pan_edges={"down": old}, hud_pan_receipts={"down:1": old},
                       hud_pan_stage_counts={self.stage: 1}, last_stage=self.key, last_start=[1570, 1891])
        self.cp = json.loads(json.dumps(self.cp))
        # The old camera registration really matches. Only the edge claim is false.
        _, anchor = self.engine._hud_camera("before")
        self.assertEqual(self.engine._hud_shift(old, anchor, None), (0, 0))
        self.engine.vision.motion.return_value = "MOVED"
        self.engine.vision.last_shift = (0, -291)
        self.assertIsInstance(self.pan(), str)
        self.engine.io.swipe.assert_called_once()
        self.assertEqual(self.cp["position"], [0.0, 753.0])
        self.assertEqual(self.cp["edges"], EDGES)
        self.assertEqual(self.run["attempts"][self.key], 2)
        self.assertEqual(self.cp["hud_pan_stage_counts"][self.stage], 2)
        self.assertEqual(self.cp["hud_pan_receipts"]["down:1"], old)
        self.assertIn("down:2", self.cp["hud_pan_receipts"])

    def test_still_patrol_on_left_selects_the_other_open_hud_corridor(self):
        self.prepare()
        self.cp["last_vertical_path"] = [[1545, 1898], [1545, 1364]]
        # Both strips are clear in the two planning frames. The previous
        # patrol trial was on the left, despite its independent counter.
        ground = np.zeros((1166, 1866), dtype=np.uint8)
        ground[500:800, 600:660] = 255
        ground[500:800, 1400:1460] = 255
        def choose(view, direction, offset):
            for x in (1570, 3570):
                if view.ground_mask[640, round(x * .4)]:
                    return ((x, 1891), (x, 1357))
            return None
        self.engine.vision.drag = choose
        first, current = (View(True, (DOWN,), scene_key=GREEN, ground_mask=ground.copy())
                          for _ in range(2))
        self.engine._hud_reframe(first, "before", current, self.run, self.cp, DOWN)
        self.engine.io.swipe.assert_called_once()
        _, x, start, end_x, end, _ = self.engine.io.swipe.call_args.args
        self.assertEqual((x, end_x), (3570, 3570))
        self.assertGreater(start, end)
        self.assertEqual(self.run["attempts"][self.stage], 1)
        self.assertEqual(self.run["attempts"][self.key], 1)
        self.assertNotIn("down", self.cp.get("hud_pan_edges", {}))

    def test_actual_destination_still_avoids_outward_swipes(self):
        for side in ("down", "up"):
            with self.subTest(side=side):
                self.prepare(side)
                self.cp["position"][1] = EDGES[side]
                self.assertIsNone(self.pan())
                self.engine.io.swipe.assert_not_called()
                self.assertNotIn(self.key, self.run["attempts"])

    def test_still_attempts_remain_bounded_per_helper_stage_and_cycle(self):
        self.prepare()
        for label in ("heracross", "pikachu"):
            target = replace(DOWN, label=label)
            for _ in range(3):
                self.assertIsInstance(self.pan(target), str)
            self.assertIsNone(self.pan(target))
        self.assertIsNone(self.pan(replace(DOWN, label="shuckle")))
        self.assertEqual(self.engine.io.swipe.call_count, 6)
        self.assertEqual(self.cp["hud_pan_stage_counts"][self.stage], 6)
        self.assertEqual(len(self.cp["hud_pan_receipts"]), 6)
        self.prepare()
        self.run["attempts"].update({"hud-reframe:down": 9, "hud-reframe:up": 9})
        self.assertIsNone(self.pan())
        self.engine.io.swipe.assert_not_called()

    def test_unsafe_corridor_or_rejected_input_cannot_prove_edge_or_consume_attempt(self):
        self.prepare()
        self.engine.vision.ground = lambda *args: False
        self.assertIsInstance(self.pan(), str)
        self.engine.io.swipe.assert_not_called()
        self.assertEqual(self.run["attempts"].get(self.key, 0), 0)
        self.engine.vision.ground = lambda *args: True
        self.engine.io.swipe.side_effect = FrameChanged("stale")
        with self.assertRaises(FrameChanged):
            self.pan()
        self.assertEqual(self.run["attempts"][self.key], 0)
        self.assertEqual(self.cp["hud_pan_stage_counts"][self.stage], 0)
        self.assertFalse(self.cp["hud_pan_receipts"])
        self.assertFalse(self.cp.get("hud_pan_edges"))
        self.assertIsNone(self.cp["intent"])

    def test_patrol_24_drag_safety_limit_is_unchanged(self):
        self.prepare()
        self.run["attempts"][self.stage] = 24
        self.engine._restart_from_start = lambda *args: False
        self.engine._limit_recovery = lambda key: "test"
        self.engine._halt = Mock(side_effect=EngineBlocked("24"))
        with self.assertRaises(EngineBlocked):
            self.engine._move(View(True), "before", View(True), self.run, self.cp, self.stage, "down")
        self.engine.io.swipe.assert_not_called()

    def test_other_scene_keeps_its_existing_pose_based_fallback(self):
        self.prepare(scene="taupe_hollow")
        self.assertIsInstance(self.pan(), str)
        self.assertIn("down", self.cp["hud_pan_edges"])
        self.assertIsNone(self.pan())
        self.engine.io.swipe.assert_called_once()

    def test_stale_scene_key_alone_does_not_change_corridor_order(self):
        ground = np.full((1166,1866), 255, dtype=np.uint8)
        for before, after in (("taupe_hollow",GREEN), (GREEN,"taupe_hollow"), (None,GREEN)):
            self.prepare()
            self.cp["last_vertical_path"] = [[1545,1898],[1545,1364]]
            self.engine._green_retry_right = Mock(side_effect=AssertionError("mixed terrain"))
            first = View(True, (DOWN,), scene_key=before, ground_mask=ground.copy())
            current = View(True, (DOWN,), scene_key=after, ground_mask=ground.copy())
            self.engine._hud_reframe(first, "before", current, self.run, self.cp, DOWN)
            self.engine._green_retry_right.assert_not_called()
