"""Cycle 336, FullScreen v27b. Archived inputs only, no device or state writes."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import patrol_guard as guard
import sleep_camera as cam
import sleep_loop as loop
import sleep_vision as sv


class NightCave(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = sv.Vision(ROOT)
        cls.addClassCleanup(cls.v._pool.shutdown)
        cls.profile = dict(model="SM-A546E", game_version=dict(name="3.10.0"))
        bind = patch.object(guard, "PROFILE", "mumu-0-fs")
        bind.start()
        cls.addClassCleanup(bind.stop)
        cls.v.bind_scene_profile(cls.profile)
        cls.samples = []
        source = ROOT / "patrol_data/runs/2026-12-08/cmd-192103-24105266/screenshots"
        for name in ("7313b1f200cc580c4c2a99dfa37d8845bdf620ae0f7fe56811e639d9d27ad996",
                     "60cdca79b938992b7ecb95ce1e9c5e3cbf505b31eca27cc3c10fe0603f2fa902"):
            raw = (source / (name+".png")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != name:
                raise ValueError("archived evidence changed")
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            cls.samples.append(cv2.resize(image, sv.NATIVE, interpolation=cv2.INTER_AREA))

    def test_two_independent_archives_yield_a_verified_vertical_path(self):
        first, second = [self.v.inspect(frame) for frame in self.samples]
        for frame in (first, second):
            self.assertTrue(frame.camp)
            self.assertEqual(frame.scene_key, "taupe_hollow")
            self.assertGreater(frame.island_match[2], sv.ISLAND_MAX_DIST)
        mask = first.ground_mask & second.ground_mask
        width = mask.shape[1]
        mask[:, :width//7] = mask[:, width//2:] = 0
        path = self.v.drag(replace(second, ground_mask=mask), "down")
        self.assertIsNotNone(path)
        self.assertEqual(path[0][0], path[1][0])
        self.assertGreater(path[0][1], path[1][1])
        for frame in (first, second):
            self.assertTrue(loop.clear_path(self.v, frame, path))
        # A single new obstacle still vetoes the route.
        x, y = sv.reduced(path[0])
        mask[y, x] = 0
        self.assertFalse(loop.clear_path(self.v, replace(second, ground_mask=mask), path))

    def test_ambiguous_night_without_geometry_is_not_lapis(self):
        with patch.object(cam, "register", return_value=None):
            view = self.v._inspect_frame(self.samples[0])
            self.assertFalse(view.camp)
            self.assertEqual(view.scene_status, "UNSUPPORTED_CAMP_SCENE")

    def test_mismatched_game_cannot_borrow_the_cave_reference(self):
        self.v.bind_scene_profile(dict(self.profile, game_version=dict(name="other")))
        try:
            view = self.v._inspect_frame(self.samples[1])
            self.assertFalse(view.camp)
            self.assertIsNone(self.v._scene_camera.wide_reference)
        finally:
            self.v.bind_scene_profile(self.profile)

    def test_missing_database_and_other_islands_do_not_use_cave_fallback(self):
        img = cv2.resize(self.samples[0], sv.WORK, interpolation=cv2.INTER_AREA)
        with patch.object(self.v, "_night_cave_match") as match:
            with patch.object(self.v, "island_db", None):
                self.assertIsNone(self.v.island_of(img))
            db = dict(self.v.island_db)
            db["meta"] = [dict(m, island="cyan_grass") for m in db["meta"]]
            with patch.object(self.v, "island_db", db):
                self.assertIsNone(self.v.island_of(img))
            match.assert_not_called()

    def test_old_centre_must_register_before_correcting_label(self):
        e = loop.Engine.__new__(loop.Engine)
        e.io = NS(profile=self.profile, adapter=NS(landscape=True))
        state = dict(scene_key="cyan_grass", camera_key="prior.json", seek="down",
                     island_changes=[{"from": "taupe_hollow", "to": "cyan_grass"}],
                     tracks=[{"id":"saved"}], pending_drops=[{"id":"owed"}],
                     target_origin={"stage":"patrol:lap-1-down"}, edge_realignments=2,
                     edges={"up":120}, pan_gain={"up":1.1})
        old = NS(path=Path("prior.json"), wide_reference="old")
        target = NS(target=True, env=dict(scene="taupe_hollow"), wide_reference="new",
                    path=Path("target.json"), data={})
        @contextmanager
        def update():
            yield {}, state, {}, {}
        e._update = update
        e._record_screen = lambda text: None
        with patch.object(cam, "Camera", return_value=old), patch.object(cam, "register", return_value=None) as reg:
            self.assertFalse(e._correct_night_scene(state, target))
            self.assertEqual(state["scene_key"], "cyan_grass")
            reg.return_value = dict(inliers=207, scale=1.14935)
            e._release_camera(target, "verified")
            reg.assert_called_with("new", "old", wide=True)
        self.assertEqual(state["scene_key"], "taupe_hollow")
        self.assertEqual(state["camera_key"], "target.json")
        self.assertEqual(state["scene_verification"]["result"], "CORRECTED_NIGHT_SCENE")
        self.assertEqual(state["edges"], {})
        self.assertNotIn("pan_gain", state)
        self.assertTrue(state["tracks"][0]["unlocated"])
        self.assertTrue(state["pending_drops"][0]["unlocated"])
        self.assertEqual(state["target_origin"]["stage"], "patrol:lap-1-down")
        self.assertEqual(state["edge_realignments"], 2)
        self.assertEqual(state["seek"], "down")
