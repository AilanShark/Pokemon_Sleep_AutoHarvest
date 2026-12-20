"""Cycle 438. Exercise the actual return planner with in-memory frames and no ADB."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_fs_v24b_boundary_and_hcheck as legacy
from sleep_loop import LAPS, EngineBlocked
from sleep_camera import Camera


class CalibratedReturn(unittest.TestCase):
    def setUp(self):
        e = self.e = legacy.VerticalBoundaryTurnTests()._make_engine(position=[0, 459])
        e.cp.update(edges={}, home_search_index=0, home_position=None)
        e.run.update(trigger_count=438, completed_laps=LAPS,
                     attempts={"home-interior:up": 4, "home:up": 1},
                     direction_stages=[dict(lap=n, direction=side) for n in range(1, LAPS + 1)
                                       for side in ("up", "down")],
                     lap_evidence=list(range(1, LAPS + 1)))
        self.stages = deepcopy(e.run["direction_stages"])
        e.camera = Camera.__new__(Camera)
        e.camera.env = {"scene": "taupe_hollow"}
        e.camera.turns = {side: (dict(rebound=dict(dy=y)), None, None)
                          for side, y in (("up", 392.6), ("down", -779.6))}
        e.camera.measure = Mock(return_value=dict(scale=1., dx=0., dy=392.3))
        e.camera.turn_proof = Mock(return_value="reference")
        e._state = lambda: (e.run, e.cp, {})
        e._complete = Mock(return_value="COMPLETE")
        e._collect_stationary = Mock(return_value=True)
        e._capture = lambda: ("after", NS(camp=True, scene_key="taupe_hollow"))
        e.io.native_for = lambda frame: frame
        e.io.native_pinch = Mock(side_effect=AssertionError("zoom not allowed"))
        e.vision = NS(ground=lambda *args: True, motion=Mock(return_value="MOVED"),
                      last_shift=(0, -390),
                      drag=lambda view, direction, alt: ((1900, 1440), (1900, 1050))
                      if direction == "down" else ((1900, 1050), (1900, 1440)))
        self.first = NS(image="first", home=False, camp=True)
        self.view = NS(home=False, camp=True, scene_key="taupe_hollow")

    def step(self):
        return self.e._return_home(self.first, "frame", self.view, self.e.run, self.e.cp)

    def test_cycle_438_uses_the_proven_upper_edge_then_searches_down(self):
        e = self.e
        self.assertIn("回營雙幀確認上端", self.step())
        self.assertEqual(e.cp["edges"], {"up": 459})
        self.assertIsNone(e.recent_view)
        self.assertEqual(e.run["attempts"], {"home-interior:up": 4, "home:up": 1})
        e.io.swipe.assert_not_called()
        e.camera.turn_proof.assert_called_once_with("up", "first", "frame", e.camera.measure.return_value)
        self.step()
        self.assertEqual(e.run["attempts"]["home:down"], 1)
        frame, x1, y1, x2, y2, _ = e.io.swipe.call_args.args
        self.assertEqual(x1, x2)
        self.assertLess(y2, y1)
        self.assertEqual(e.run["direction_stages"], self.stages)
        self.assertEqual(e.run["completed_laps"], LAPS)
        e._complete.assert_not_called()
        e.io.native_pinch.assert_not_called()

    def test_interior_limit_closes_probe_even_without_spending_four_drags(self):
        self.e.run["attempts"].clear()
        self.step()
        self.assertTrue(self.e.cp["home_interior_closed"])
        self.assertFalse(self.e.run["attempts"])
        self.step()
        self.assertEqual(self.e.run["attempts"], {"home:down": 1})

    def test_lower_limit_then_scan_inward_without_counting_another_lap(self):
        e = self.e
        e.cp.update(edges={"up": 459}, position=[0, -951])
        e.camera.measure.return_value["dy"] = -779.5
        e.vision.last_shift = (0, 390)
        self.assertIn("回營雙幀確認下端", self.step())
        self.assertEqual(e.cp["edges"], {"up": 459, "down": -951})
        e.io.swipe.assert_not_called()
        self.step()
        _, x1, y1, x2, y2, _ = e.io.swipe.call_args.args
        self.assertEqual(x1, x2)
        self.assertGreater(y2, y1)
        self.assertEqual(e.run["lap_evidence"], list(range(1, LAPS + 1)))
        self.assertEqual(e.run["direction_stages"], self.stages)

    def test_missing_or_moving_proof_stays_in_recheck(self):
        e = self.e
        e.camera.turn_proof.return_value = None
        self.assertIn("待複核", self.step())
        e.camera.turn_proof.return_value = "reference"
        e._collect_stationary.return_value = False
        self.assertIn("待複核", self.step())
        self.assertFalse(e.cp["edges"])
        self.assertEqual(e.cp["turn_rechecks"], 2)
        e.io.swipe.assert_not_called()
        e.io.evidence.assert_not_called()

    def test_obsolete_home_target_is_not_reused_or_charged_as_scan_point(self):
        self.e.cp["home_position"] = [0, 800]
        self.step()
        self.assertIsNone(self.e.cp["home_position"])
        self.assertEqual(self.e.cp["home_search_index"], 0)
        self.assertEqual(self.e.cp["edges"], {"up": 459})

    def test_bounded_scan_advances_when_target_is_beyond_verified_limit(self):
        e = self.e
        e.cp.update(edges={"up": 1400, "down": 0}, home_search_index=4)
        self.step()
        self.assertEqual(e.cp["home_search_index"], 5)
        e._halt = Mock(side_effect=EngineBlocked("CAMP_RETURN_UNCONFIRMED"))
        with self.assertRaisesRegex(EngineBlocked, "CAMP_RETURN_UNCONFIRMED"):
            self.step()
        e.io.swipe.assert_not_called()
        e._complete.assert_not_called()

    def test_hud_and_recovery_dont_change_home_search_or_advance_patrol(self):
        e = self.e
        e.cp.update(pending_drops=[dict(id="missed")], home_position=[0, 800])
        for key, kwargs in (("hud-reframe:up", dict(observation_swipe=True, hud_receipt={})),
                            ("recover-drop:missed", dict(recover_drops=["missed"]))):
            e._move(self.first, "frame", self.view, e.run, e.cp, key, "up", returning=True, **kwargs)
        self.assertFalse(e.cp["edges"])
        self.assertEqual(e.cp["pending_drops"][0]["visibility"], "AT_CALIBRATED_LIMIT")
        self.assertEqual(e.cp["home_position"], [0, 800])
        self.assertEqual(e.run["direction_stages"], self.stages)

    def test_completion_still_requires_two_home_views(self):
        self.first.home = True
        self.step()
        self.e._complete.assert_not_called()
        self.view.home = True
        self.assertEqual(self.step(), "COMPLETE")
        self.e.io.swipe.assert_not_called()

    def test_greengrass_default_without_calibration_remains_vertical(self):
        e = self.e
        e.camera.turns = {}
        e.camera.env["scene"] = e.cp["scene_key"] = self.view.scene_key = "greengrass_isle"
        e.vision.last_shift = (0, 390)
        self.step()
        e.camera.turn_proof.assert_not_called()
        _, x1, y1, x2, y2, _ = e.io.swipe.call_args.args
        self.assertEqual(x1, x2)
        self.assertGreater(y2, y1)
        self.assertFalse(e.cp["edges"])
        e.io.native_pinch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
