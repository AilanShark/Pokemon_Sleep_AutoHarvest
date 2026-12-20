"""Cycle 470. A short upward move cannot replace a verified Greengrass boundary."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sleep_loop import Engine
from sleep_vision import View


GREEN = "greengrass_isle"
STILL = "NO_MOVEMENT_CONFIRMED"
EDGES = {"up": 2173.0, "down": 19.0}


class GreenBoundaryGuard(unittest.TestCase):
    def prepare(self, side="up", scene=GREEN):
        # cmd-040843-b61c7973, lines 319, 329-331. The 569 virtual pixel
        # advance exceeded 80 but ended 1,585 short of the known top.
        self.side, self.key = side, "patrol:lap-4-" + side
        opposite = "down" if side == "up" else "up"
        self.stages = [dict(lap=n, direction=d) for n in range(1, 4) for d in ("up", "down")]
        if side == "down":
            self.stages.append(dict(lap=4, direction="up"))
        self.run = dict(trigger_count=470, completed_laps=3, attempts={},
                        direction_stages=deepcopy(self.stages),
                        lap_evidence=[dict(lap=i, evidence=f"lower-{i}.png") for i in range(1, 4)])
        self.cp = dict(scene_key=scene, seek=None, position=[0.0, EDGES[opposite]],
                       edges=dict(EDGES), still=0, unknown=0, tracks=[], pending_drops=[],
                       edge_evidence=dict(up="0f486e213dc0.png", down="f55b6bde3796.png"),
                       first_boundary_evidence="previous.png",
                       vertical_calibration=dict(span=2154.0,
                           up=dict(position_y=2173.0), down=dict(position_y=19.0)),
                       target_origin=dict(stage=self.key, side=opposite, evidence="origin.png"))
        self.saved = {k: deepcopy(self.cp[k]) for k in (
            "edges", "edge_evidence", "first_boundary_evidence", "vertical_calibration", "target_origin")}
        self.laps = deepcopy(self.run["lap_evidence"])
        self.before, self.after, self.ref = (View(True, scene_key=scene) for _ in range(3))
        e = self.e = Engine.__new__(Engine)

        @contextmanager
        def edit():
            yield self.run, self.cp, {}, {}

        e._update = edit
        e.captured_at = 0
        e.io = NS(adapter=NS(landscape=True), swipe=Mock(return_value=None), wait=Mock(),
                  evidence=Mock(return_value="after.png"))
        self.drag_motion = "MOVED"
        self.reference_motion = "UNKNOWN"
        path = ((1240, 1248), (1240, 1942))
        e.vision = NS(ground=lambda *args: True, last_shift=(0, 569 if side == "up" else -569),
                      drag=lambda *args: path if side == "up" else path[::-1],
                      motion=lambda a, b, d: self.reference_motion if a is self.ref else self.drag_motion,
                      register=Mock())
        e._capture = Mock(return_value=("after", self.after))
        e._remember_drops = Mock()
        e.boundary_views = {(scene, side): self.ref}
        e.registrations = {}
        # Replay the old false positive from the horizontal landmark fallback.
        e._registered_shift = Mock(return_value=(15, 5))
        e._green_edge_image = Mock(return_value=True)

    def move(self):
        return self.e._move(View(True, scene_key=GREEN), "before", self.before,
                            self.run, self.cp, self.key, self.side)

    def assert_uncredited(self):
        self.assertEqual(self.run["completed_laps"], 3)
        self.assertEqual(self.run["direction_stages"], self.stages)
        self.assertEqual(self.run["lap_evidence"], self.laps)
        self.assertEqual(self.e._stage(self.run, self.cp), (self.key, self.side))
        for k, expected in self.saved.items():
            self.assertEqual(self.cp[k], expected, k)
        self.assertIs(self.e.boundary_views[(GREEN, self.side)], self.ref)
        self.assertEqual(self.run["attempts"][self.key], 1)
        self.assertIsNone(self.cp["intent"])
        self.e.io.swipe.assert_called_once()

    def test_lap_four_moved_to_588_does_not_overwrite_top_or_turn(self):
        self.prepare()
        self.move()
        self.assertEqual(self.cp["position"], [0.0, 588.0])
        self.assertTrue(self.e._crossed_from_opposite(self.cp, "up"))
        self.assertFalse(self.e._verified_edge(self.cp, "up"))
        self.assert_uncredited()

    def test_false_downward_match_cannot_complete_lap_four(self):
        self.prepare("down")
        self.move()
        self.assertEqual(self.cp["position"], [0.0, 1604.0])
        self.assert_uncredited()

    def test_still_with_an_apparent_reference_match_cannot_turn_at_midpoint(self):
        for side in ("up", "down"):
            for still in (0, 1):
                with self.subTest(side=side, prior_still=still):
                    self.prepare(side)
                    self.cp.update(position=[0.0, 588.0], still=still, last_stage=self.key)
                    self.drag_motion = STILL
                    self.reference_motion = STILL
                    self.move()
                    self.assertEqual(self.cp["still"], 0)
                    self.assert_uncredited()

    def test_true_arrival_preserves_immediate_turn_and_only_down_counts(self):
        for side in ("up", "down"):
            with self.subTest(side=side):
                self.prepare(side)
                dy = self.e.vision.last_shift[1]
                self.cp["position"][1] = EDGES[side] - dy
                self.e._registered_shift.return_value = (0, 0)
                self.move()
                self.e._green_edge_image.assert_called()
                self.assertEqual(self.cp["position"][1], EDGES[side])
                self.assertEqual(self.cp["edge_evidence"][side], "after.png")
                self.assertEqual(self.run["direction_stages"][-1]["boundary_basis"],
                                 "arrived_at_recorded_boundary")
                self.assertEqual(len(self.run["direction_stages"]), len(self.stages) + 1)
                self.assertEqual(self.run["completed_laps"], 4 if side == "down" else 3)
                self.e.io.swipe.assert_called_once()

    def test_image_veto_blocks_all_three_legacy_matches_even_at_expected_y(self):
        for route in ("static", "still", "registered"):
            with self.subTest(route=route), patch("sleep_loop.static_world", return_value=route == "static"):
                self.prepare()
                self.cp["position"][1] = EDGES["up"] - 569
                self.reference_motion = STILL if route == "still" else "UNKNOWN"
                self.e._green_edge_image.return_value = False
                self.move()
                self.assert_uncredited()

    def test_wrong_or_unidentified_current_scene_cannot_reuse_a_cached_endpoint(self):
        for scene in ("taupe_hollow", None):
            with self.subTest(scene=scene):
                self.prepare()
                self.cp["position"][1] = EDGES["up"]
                self.after.scene_key = scene
                self.e._boundary_view_ref = Mock(return_value=self.ref)
                self.assertFalse(self.e._boundary_view_matches(self.cp, "up", self.after))

    def test_hud_matching_receipt_requires_a_consistent_endpoint(self):
        self.prepare()
        self.cp["position"][1] = 588.0
        self.assertFalse(self.e._hud_edge_supported(self.cp, "up", self.after))
        # After an interrupted stage, the numeric destination can be missing.
        # A saved file name and an apparently small shift are still insufficient.
        self.cp["edges"].pop("up")
        self.e._green_edge_image.return_value = False
        self.assertFalse(self.e._hud_edge_supported(self.cp, "up", self.after))
        self.e._registered_shift.return_value = (0, 0)
        self.e._green_edge_image.return_value = True
        self.assertTrue(self.e._hud_edge_supported(self.cp, "up", self.after))

    def test_numeric_tolerance_is_symmetric_and_image_alone_never_proves_a_match(self):
        for side, sign in (("up", -1), ("down", 1)):
            with self.subTest(side=side):
                self.prepare(side)
                self.cp["position"][1] = EDGES[side] + sign * 40
                self.assertTrue(self.e._boundary_view_matches(self.cp, side, self.after))
                self.cp["position"][1] = EDGES[side] + sign * 41
                self.assertFalse(self.e._boundary_view_matches(self.cp, side, self.after))
                self.cp["position"][1] = EDGES[side]
                self.e._registered_shift.return_value = (25, 0)
                self.assertFalse(self.e._boundary_view_matches(self.cp, side, self.after))

    def test_other_scene_retains_legacy_registration(self):
        self.prepare(scene="taupe_hollow")
        self.e._green_edge_image.return_value = False
        self.assertTrue(self.e._boundary_view_matches(self.cp, "up", self.after))
        self.e._green_edge_image.assert_not_called()
