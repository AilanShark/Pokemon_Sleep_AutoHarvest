"""F.27 — a calibrated turn needs fresh double proof even after a reference match."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_fs_v24b_boundary_and_hcheck as legacy
from sleep_camera import Camera


class CalibratedTurns(unittest.TestCase):
    def approach(self, direction, motion, calibrated=True, still=0):
        sign = 1 if direction == "up" else -1
        dest = 638 if direction == "up" else 0
        key = "patrol:lap-1-" + direction
        shift = sign * 80 if motion == "MOVED" else 0
        e = legacy.VerticalBoundaryTurnTests()._make_engine(position=[0, dest - shift])
        if direction == "down":
            e.run["direction_stages"].append(dict(lap=1, direction="up"))
        e.cp.update(last_stage=key, still=still, first_boundary_evidence="old")
        e.camera = Camera.__new__(Camera)
        e.camera.env = dict(scene="taupe_hollow")
        e.camera.target = True
        e.camera.turns = {direction: (dict(rebound=dict(dy=dest)), None, None)} if calibrated else {}
        e.camera.measure = Mock(return_value=dict(scale=1., dx=0, dy=dest-sign*80))
        e.camera.turn_proof = Mock(return_value=None)
        e.camera.boundary = Mock()
        e.io.native_for = lambda frame: frame
        e.vision = NS(ground=lambda *a: True, motion=Mock(return_value=motion),
                      last_shift=(0, shift), drag=lambda *a: ((1900, 1050), (1900, 1050+sign*300)))
        e._boundary_view_matches = Mock(return_value=True)
        e._collect_stationary = Mock(return_value=True)
        e._capture = lambda: ("after", NS(camp=True, scene_key="taupe_hollow"))

        def step():
            return e._move(NS(image="first"), "second", NS(camp=True, scene_key="taupe_hollow"),
                           e.run, e.cp, key, direction)

        step()
        return e, step, dest

    def check_wait(self, direction, motion, still=0):
        e, step, dest = self.approach(direction, motion, still=still)
        count = int(direction == "down")
        self.assertEqual(len(e.run["direction_stages"]), count)
        self.assertEqual(e.run["completed_laps"], 0)
        e.camera.turn_proof.assert_not_called()
        e.camera.boundary.assert_not_called()
        e.camera.measure.return_value["dy"] = dest
        step()  # Remaining zero, but no double proof yet.
        self.assertEqual(len(e.run["direction_stages"]), count)
        self.assertEqual(e.run["completed_laps"], 0)
        e.camera.turn_proof.assert_called_once_with(direction, "first", "second", e.camera.measure.return_value)
        e.camera.turn_proof.return_value = {"side": direction}
        step()
        self.assertEqual(len(e.run["direction_stages"]), count+1)
        self.assertEqual(e.run["direction_stages"][-1]["boundary_basis"], "centred_edge_double_match")
        self.assertEqual(e.run["completed_laps"], count)
        self.assertEqual(e.io.swipe.call_count, 1)

    def test_moved_match_cannot_turn_or_count_a_lap(self):
        for side in ("up", "down"):
            with self.subTest(side=side):
                self.check_wait(side, "MOVED")

    def test_one_or_two_still_drags_cannot_replace_double_proof(self):
        for side in ("up", "down"):
            for still in (0, 1):
                with self.subTest(side=side, still=still):
                    self.check_wait(side, "NO_MOVEMENT_CONFIRMED", still)

    def test_no_calibration_retains_legacy_turns(self):
        for motion, basis in (("MOVED", "arrived_at_recorded_boundary"),
                              ("NO_MOVEMENT_CONFIRMED", "one_still_plus_verified_edge")):
            with self.subTest(motion=motion):
                e, _, _ = self.approach("up", motion, calibrated=False)
                self.assertEqual(e.run["direction_stages"][-1]["boundary_basis"], basis)
                e.camera.turn_proof.assert_not_called()
