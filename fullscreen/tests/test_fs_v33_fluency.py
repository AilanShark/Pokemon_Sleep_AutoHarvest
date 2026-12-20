"""Historical registration and residual-drop diagnostics. No ADB or disk state."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock
import weakref

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from sleep_loop import Engine, FrameChanged
from sleep_vision import Target, View, Vision


class HistoricalLandmarks(unittest.TestCase):
    def setUp(self):
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.addCleanup(self.pool.shutdown)
        self.gray = np.random.default_rng(456).integers(0, 255, (210, 246), dtype=np.uint8)
        self.mask = np.full_like(self.gray, 255)
        self.mask.setflags(write=False)
        self.ref = View(True, motion_mask=self.mask)
        self.ref._historical_view = True
        self.ref.background_cache["gray"] = self.gray
        self.fresh = View(True, motion_mask=self.mask)

    def shift(self, after, axis, pool=None):
        return Vision._landmark_shift(self.ref, self.fresh, [self.gray, after], axis, pool=pool)

    def test_matching_both_axes_keeps_all_points_and_only_two_grids(self):
        for direction, xy in (("left", (-9, 0)), ("right", (6, 0)), ("down", (0, 7)), ("up", (0, -11))):
            with self.subTest(direction=direction):
                sample = np.roll(self.gray, xy[::-1], axis=(0, 1))
                self.ref._historical_view = False
                live = self.shift(sample, direction)
                self.assertEqual(live, xy)
                self.ref._historical_view = True
                self.assertEqual(self.shift(sample, direction, self.pool), live)
                key = ("landmark_grid", direction in ("up", "down"))
                grid = self.ref.background_cache[key]
                self.assertEqual(self.shift(sample, direction, self.pool), live)
                self.assertIs(grid, self.ref.background_cache[key])
        self.assertEqual(len(self.ref.background_cache), 3)
        self.assertFalse(self.fresh.background_cache)

    def test_different_destination_is_rechecked_and_reference_changes_invalidate_grid(self):
        self.assertEqual(self.shift(self.gray, "left", self.pool), (0, 0))
        key = ("landmark_grid", False)
        original = self.ref.background_cache[key]
        self.assertIsNone(self.shift(np.zeros_like(self.gray), "left", self.pool))
        self.assertIs(original, self.ref.background_cache[key])
        self.ref.motion_mask = np.zeros_like(self.mask)
        self.ref.motion_mask.setflags(write=False)
        self.assertIsNone(self.shift(self.gray, "left", self.pool))
        self.assertFalse(self.ref.background_cache[key][1])
        self.ref.motion_mask = self.mask
        self.assertEqual(self.shift(self.gray, "left", self.pool), (0, 0))
        self.gray.fill(123)
        self.assertIsNone(self.shift(self.gray, "left", self.pool))
        self.assertFalse(self.ref.background_cache[key][1])

    def test_no_historical_grid_on_live_frames_or_writable_masks(self):
        self.ref._historical_view = False
        self.assertEqual(self.shift(self.gray, "left", self.pool), (0, 0))
        self.ref._historical_view = True
        self.ref.motion_mask = self.mask.copy()
        self.assertEqual(self.shift(self.gray, "left", self.pool), (0, 0))
        self.assertEqual(set(self.ref.background_cache), {"gray"})

    def test_preflight_requires_the_same_live_objects_at_both_ends(self):
        e = Engine.__new__(Engine)
        e.registrations = {}
        e._source_view_cached = lambda src: self.ref
        e._source_view = Mock(side_effect=AssertionError("re-read during preflight"))
        anchor = View(True)
        e._preflight_anchor = (anchor, self.fresh, (1, 2))
        track = {"unlocated": True, "source": "old.png", "source_point": (300, 400)}
        e._cache_registration(self.ref, anchor, (10, 20))
        self.assertEqual(e._project_track(track, {}, self.fresh), (311, 422))
        stale = View(True)
        dead = weakref.ref(stale)
        del stale
        for a, b in ((self.ref, self.fresh), (dead, anchor), (self.fresh, anchor)):
            e.registrations[(id(self.ref), id(anchor))] = (a, b, (88, 99))
            with self.assertRaisesRegex(FrameChanged, "配準依據"):
                e._project_track(track, {}, self.fresh)
        e._source_view.assert_not_called()


class YieldEvidence(unittest.TestCase):
    def setUp(self):
        self.drop = Target("ingredient", "honey", (803, 2198))
        self.helper = Target("help", "helper", (3166, 1968), (3153, 1771))
        self.old = View(True, (self.drop, self.helper))
        self.fresh = View(True, self.old.targets)
        self.fresh._stationary_ref_id = id(self.old)
        self.before_frame, self.fresh_frame = object(), object()
        self.cp = {"position": [0, -497], "tracks": [], "pending_drops": []}
        self.saved, self.log = [], []
        e = self.e = Engine.__new__(Engine)
        e.io = SimpleNamespace(evidence=self.evidence, record=self.log.append,
                               tap=lambda frame, *args: e.before_harvest(frame, self.fresh_frame))
        e.vision = SimpleNamespace(inspect=lambda frame: self.fresh)
        e._drop_fallback_over_walking = True
        e._cache_source_view = lambda *a: None
        e._guard_manual_page = lambda *a: None
        e._remember_drops = lambda *a: None
        e._state = lambda: ({}, self.cp, {})
        e._update = lambda: nullcontext(({}, self.cp, {}, {}))
        e._eligible = lambda *a: True

    def evidence(self, frame, label):
        if label == "drop-yield":
            self.assertIsNone(self.cp["intent"])
            self.assertEqual(self.cp["tracks"], [])
        self.saved.append((frame, label))
        return label + ".png"

    def assert_yield(self, reason):
        with self.assertRaisesRegex(FrameChanged, "出現優先度更高的目標"):
            self.e._harvest(self.before_frame, self.drop, self.old)
        self.assertEqual(self.saved, [(self.before_frame, "before-ingredient"), (self.fresh_frame, "drop-yield")])
        self.assertIn("DROP_YIELD " + reason, self.log[0])
        self.assertIn("before-ingredient.png", self.log[0])
        self.assertIn("drop-yield.png", self.log[0])
        self.assertIsNone(self.cp["intent"])
        self.assertEqual(self.cp["tracks"], [])

    def test_settled_charged_after_no_input(self):
        self.assert_yield("settled")
        self.assertTrue(self.e._fallback_yielded(self.helper))

    def test_new_helper_not_charged(self):
        self.fresh.targets += (Target("help", "heracross", (1318, 1953), (1318, 1598)),)
        self.assert_yield("new")
        self.assertFalse(self.e._fallback_yielded(self.helper))

    def test_ordinary_drop_not_charged(self):
        self.e._drop_fallback_over_walking = False
        self.assert_yield("ordinary")
        self.assertFalse(self.e._fallback_yielded(self.helper))

    def test_unmatched_drop_preserves_other_cancel_cause(self):
        self.fresh.targets = (self.helper,)
        with self.assertRaisesRegex(FrameChanged, "目標無法"):
            self.e._harvest(self.before_frame, self.drop, self.old)
        self.assertEqual(self.saved, [(self.before_frame, "before-ingredient")])
        self.assertFalse(self.log)
        self.assertIsNone(self.cp["intent"])


if __name__ == "__main__":
    unittest.main()
