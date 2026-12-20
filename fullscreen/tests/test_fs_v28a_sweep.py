"""Offline v28 replay. These two archives are not a live input authorization."""
import hashlib
from pathlib import Path
import sys
import unittest
from copy import copy
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import patrol_guard as guard
import sleep_camera as cam
import sleep_vision as sv
import test_fs_skill_sweep_redo as fixture


class NightSkillSweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = ROOT / "patrol_data/runs/2026-12-08/cmd-210125-80b88ee3/screenshots"
        bind = patch.object(guard, "PROFILE", "mumu-0-fs")
        bind.start()
        cls.addClassCleanup(bind.stop)
        cls.vision = sv.Vision(ROOT)
        cls.addClassCleanup(cls.vision._pool.shutdown)
        cls.vision.bind_scene_profile(dict(model="SM-A546E", game_version=dict(name="3.10.0")))
        cls.camera = cam.Camera(cls.vision._scene_env)
        views = []
        for digest in ("d8fff9a0832f187929322999a5e1d85a90d57c8bc19375ddf5f491144cca7e7b",
                       "a1525a79f9d14f4f82a56662f734c7f5c8a81e9d2a6604baba16e2f3374da5be",
                       "cf96a2352e7976cb17dfd22eccc235e06650467c1874f1053ca34a9ace31b4ea"):
            path = base / (digest + ".png")
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("changed event evidence")
            views.append(cls.vision.inspect(sv.read_image(path)))
        cls.before, cls.first, cls.last = views
        cls.target = next(t for t in cls.before.targets if t.kind == "help" and t.point == (4191, 488))

    def setUp(self):
        e = self.e = fixture.engine(fixture.FakeIO(sent=20))
        e.vision, e.camera, e.registrations = self.vision, self.camera, {}
        del e._model_grid, e._safe_sweep_points, e._sweep_drops
        fixture.tap_pending(e, "helper")
        e.pending_sweep.update(view=self.before, point=self.target.point, owner_box=self.target.owner_box,
                               skill=True, track="ba6e2cad")
        e._record_screen = lambda message: None

    def test_real_unknown_recovers_both_rows_even_without_drop_detections(self):
        e = self.e
        for current in (self.first, self.last):
            self.assertEqual(e._background_change(self.before, current)["kind"], "UNKNOWN")
        self.assertTrue(e._collect_stationary(self.first, self.last))
        self.assertIsNone(e._scaled_sweep_projection(e.pending_sweep, self.first, self.last))
        first, last = copy(self.first), copy(self.last)
        for frame in (first, last):
            frame.targets = frame.observed_drops = ()
        e._pending_sweep(first, "offline", last)
        self.assertEqual(len(e.io.calls), 1)
        points = e.io.calls[0]
        self.assertEqual(len(points), 20)
        self.assertEqual(len({p[1] for p in points}), 2)
        self.assertTrue(all(y > 1027 for _, y in points))
        self.assertEqual(e._safe_sweep_points(last, points), points)
        self.assertEqual(e.state["cp"]["sweeps"][-1]["result"], "SENT")
        self.assertIsNone(e.pending_sweep)

    def test_no_wide_fallback_for_wrong_area_profile_or_non_skill(self):
        e = self.e
        wrong = copy(self.first)
        wrong.scene_key = "cyan_grass"
        with patch.object(cam, "features", side_effect=AssertionError("unverified camera")):
            self.assertIsNone(e._wide_skill_sweep(e.pending_sweep, wrong, self.last))
            for changes in (dict(skill=False), dict(full_bag_failure=True), dict(owner_box=None)):
                self.assertIsNone(e._wide_skill_sweep(dict(e.pending_sweep, **changes), self.first, self.last))
            with patch.object(e.vision, "_scene_env", None):
                self.assertIsNone(e._wide_skill_sweep(e.pending_sweep, self.first, self.last))
            with patch.object(e.camera, "target", False):
                self.assertIsNone(e._wide_skill_sweep(e.pending_sweep, self.first, self.last))

    def test_missing_fit_on_either_frame_or_excessive_zoom_preserves_obligation(self):
        e = self.e
        source = dict(scale=1., dx=0., dy=-633.)
        fit = dict(scale=1.0508, dx=-.1, dy=-.3, inliers=530)
        for side_effect in ([None], [source, None], [source, fit, None],
                            [source, fit, dict(fit, scale=1.07)],
                            [source, fit, dict(fit, dx=55.)]):
            with self.subTest(results=side_effect), patch.object(cam, "register", side_effect=side_effect):
                self.assertIn("待補發", e._pending_sweep(self.first, "offline", self.last))
                self.assertTrue(e.pending_sweep)
                self.assertFalse(e.io.calls)

    def test_missing_model_on_second_frame_rejects_even_if_terrain_matches(self):
        e = self.e
        lost = copy(self.last)
        lost.image = lost.image.copy()
        lost.image[95:430, 1590:1840] = 0
        self.assertIsNone(e._wide_skill_sweep(e.pending_sweep, self.first, lost))
        self.assertFalse(e.io.calls)

    def test_duplicate_frame_and_unsettled_camera_never_dispatch(self):
        e = self.e
        for first in (self.before, self.last):
            self.assertIn("待補發", e._pending_sweep(first, "offline", self.last))
        self.assertFalse(e.io.calls)

    def test_full_veto_still_blocks_dispatch(self):
        e = self.e
        blocked = copy(self.last)
        blocked.sweep_block = np.full_like(blocked.sweep_block, 255)
        e._pending_sweep(self.first, "offline", blocked)
        self.assertFalse(e.io.calls)
