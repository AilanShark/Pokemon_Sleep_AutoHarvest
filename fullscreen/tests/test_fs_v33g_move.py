"""Exercise the movement gate on in-memory observations without device or file I/O."""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sleep_camera as camera
from sleep_loop import Engine, EngineBlocked, LAPS


GREEN = "greengrass_isle"


def measurement(scale=1.0, dx=0.0):
    return dict(scale=scale, dx=dx, dy=375.0, inliers=145)


class MoveCameraGate(unittest.TestCase):
    def prepare(self, old, latest, *, scene=GREEN, stable=True):
        e = self.engine = Engine.__new__(Engine)
        self.first = NS(camp=True, scene_key=scene, image=np.zeros((12, 16, 3), np.uint8))
        self.current = NS(camp=True, scene_key=scene, image=np.full((12, 16, 3), 11, np.uint8))
        self.frame = self.current.image
        self.run = dict(trigger_count=462, completed_laps=1, attempts={},
                        direction_stages=[dict(lap=1, direction=side) for side in ("up", "down")],
                        lap_evidence=["lap-1"])
        self.before = deepcopy(self.run)
        self.cp = dict(scene_key=scene, camera_key="default.json", position=[0, -231],
                       edges={"down": -231}, seek=None, intent=None, wait_stage={})
        self.measurements = []

        def measure(image):
            if image is self.first.image:
                self.measurements.append("first")
                return old
            self.assertIs(image, self.frame)
            self.measurements.append("current")
            return latest

        def forbidden(*args, **kwargs):
            self.fail("No touch, camera gesture, or drag planning while rechecking the camera")

        profile = dict(model="SM-A546E", game_version={"name": "3.10.0"})
        env = camera.environment(scene, profile)
        e.camera = NS(env=env, measure=measure, target=False, path=Path(self.cp["camera_key"]),
                      reference=object())
        e.io = NS(profile=profile, adapter=NS(landscape=True), manual_wait=False,
                  native_for=lambda frame: frame, wait=Mock(), record=Mock(),
                  swipe=forbidden, tap=forbidden, tap_native=forbidden,
                  native_pinch=forbidden, sweep=forbidden)
        e.vision = NS(drag=forbidden)
        e._state = lambda: (self.run, self.cp, {})
        e._update = lambda: nullcontext((self.run, self.cp, {}, {}))
        e._collect_stationary = Mock(return_value=stable)
        e._halt = Mock(side_effect=EngineBlocked("guarded"))
        e._request_center = Mock(return_value="calibrate")
        e._record_screen = Mock()
        e.zoom_pending = False
        e.recent_view = None

    def step(self, **options):
        return self.engine._move(self.first, self.frame, self.current, self.run,
                                 self.cp, "patrol:lap-2-up", "up", **options)

    def assert_reobserve(self, **options):
        # Use the real bounded wait, including any initial missing-feature retries.
        # No wall-clock sleeps: io.wait is a mock.
        e = self.engine
        for index in range(10):
            try:
                self.step(**options)
            except EngineBlocked:
                e._halt.assert_called_once()
                self.assertGreater(index, 0)
                break
            e._request_center.assert_not_called()
        else:
            self.fail("Repeated inconclusive camera measurements did not reach the safety limit")
        self.assertEqual(self.run, self.before)
        self.assertIsNone(self.cp.get("pokemon_reload"))
        self.assertFalse(self.cp.get("edge_realignments"))
        self.assertFalse(self.cp.get("zoom_realignments"))
        e._request_center.assert_not_called()

    def test_horizontal_drift_at_normal_scale_cannot_open_pokemon_page(self):
        self.prepare(measurement(dx=70), measurement(dx=70))
        self.assert_reobserve()

    def test_hud_measurement_cannot_bypass_scale_gate(self):
        self.prepare(measurement(dx=70), measurement(dx=70))
        self.assert_reobserve(hud_measurement=measurement(dx=70))

    def test_missing_first_second_or_both_never_falls_through_to_recenter(self):
        zoom = measurement(1.058)
        for old, latest in ((None, zoom), (zoom, None), (None, None)):
            with self.subTest(old=old, latest=latest):
                self.prepare(old, latest)
                self.assert_reobserve()

    def test_opposite_zoom_directions_are_not_corroboration(self):
        for old, latest in ((1.058, .943), (.943, 1.058)):
            with self.subTest(old=old):
                self.prepare(measurement(old), measurement(latest))
                self.assert_reobserve()

    def test_one_default_observation_is_not_two_zoom_observations(self):
        self.prepare(measurement(), measurement(1.058))
        self.assert_reobserve()

    def test_unsettled_pair_cannot_authorize_calibration(self):
        self.prepare(measurement(1.058), measurement(1.0581), stable=False)
        self.assert_reobserve()

    def test_one_frame_reused_twice_cannot_authorize_calibration(self):
        self.prepare(measurement(1.058), measurement(1.058))
        self.current = self.first
        self.frame = self.first.image
        self.assert_reobserve()

    def test_other_island_in_either_observation_invalidates_green_zoom(self):
        for which in ("first", "current"):
            with self.subTest(which=which):
                self.prepare(measurement(1.058), measurement(1.0581))
                getattr(self, which).scene_key = "cyan_beach"
                self.assert_reobserve()

    def test_two_magnifications_that_disagree_do_not_authorize_a_page_visit(self):
        self.prepare(measurement(1.058), measurement(1.092))
        self.assert_reobserve()

    def test_two_independent_stable_green_zoom_observations_allow_calibration(self):
        self.prepare(measurement(1.058), measurement(1.0581))
        self.assertIsNot(self.first.image, self.current.image)
        self.assertEqual(self.step(), "calibrate")
        self.engine._request_center.assert_called_once()
        self.assertIs(self.engine._request_center.call_args.args[0], self.frame)
        self.assertIn("first", self.measurements)
        self.assertIn("current", self.measurements)
        self.engine._collect_stationary.assert_called_with(self.first, self.current)
        self.assertEqual(self.cp["zoom_realignments"], 1)
        self.assertEqual(self.run, self.before)

    def test_zoom_budget_still_applies(self):
        self.prepare(measurement(1.058), measurement(1.0581))
        self.cp["zoom_realignments"] = 6
        with self.assertRaises(EngineBlocked):
            self.step()
        self.engine._halt.assert_called_once()
        self.engine._request_center.assert_not_called()
        self.assertEqual(self.run, self.before)

    def test_non_green_default_camera_keeps_existing_horizontal_recovery(self):
        self.prepare(measurement(dx=70), measurement(dx=70), scene="cyan_beach")
        self.assertEqual(self.step(), "calibrate")
        self.engine._request_center.assert_called_once()
        self.assertEqual(self.cp["edge_realignments"], 1)
        self.assertEqual(self.run, self.before)
        self.assertEqual(LAPS, 4)
