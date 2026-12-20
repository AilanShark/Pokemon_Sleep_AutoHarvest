import hashlib
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sleep_history as history
from sleep_vision import Target, View, WORK


class Recognizer:
    def __init__(self):
        self._scene_env = {"scene":"taupe_hollow"}
        self._history_environment = "1" * 64
        self._scene_reference = self._lighting_reference = None
        self._inspection_view = self._inspection_key = None
        self.calls = 0
        self.exposure = False

    def _normalise_illumination(self, frame, work):
        return (frame.copy(), ("adjusted",)) if self.exposure else (frame, ())

    def inspect(self, frame):
        self.calls += 1
        work = cv2.resize(frame, WORK, interpolation=cv2.INTER_AREA)
        mask = np.zeros(work.shape[:2], np.uint8)
        mask[1::2, 2::3] = 255
        target = Target("help", "helper", (101, 205), (112, 161), owner_box=(40, 115, 160, 229))
        dropped = Target("ingredient", "tastymushroom", (177, 214))
        return View(True, image=work, targets=(target,), observed_drops=(dropped,),
                    ground_mask=mask, motion_mask=np.flipud(mask), visible_floor=mask, sweep_block=mask,
                    helpers=(("helper", target.point),), scene_key="taupe_hollow", scene_status="CAMP_READY",
                    hud_verified=True, unresolved_bubble_points=(("help", (55, 99)),),
                    illumination=("adjusted",) if self.exposure else ())


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache"
        image = np.zeros((64, 96, 3), np.uint8)
        image[8:22, 13:33] = (18, 52, 91)
        ok, raw = cv2.imencode(".png", image)
        self.assertTrue(ok)
        self.source = self.root / (hashlib.sha256(raw).hexdigest() + ".png")
        self.source.write_bytes(raw.tobytes())
        self.vision = Recognizer()

    def test_new_recognizer_rebuilds_exact_geometry_and_identity(self):
        original = history.observe(self.vision, self.source, self.cache)
        another = Recognizer()
        loaded = history.observe(another, self.source, self.cache)
        self.assertEqual(another.calls, 0)
        self.assertTrue(history.verify_entry(another, self.source, self.cache))
        self.assertEqual(loaded.helpers, original.helpers)
        self.assertEqual(loaded.unresolved_bubble_points, original.unresolved_bubble_points)
        self.assertEqual(loaded.targets[0].owner_box, original.targets[0].owner_box)
        self.assertEqual(loaded.observed_drops, original.observed_drops)
        for name in ("image", *history._MASKS):
            np.testing.assert_array_equal(getattr(loaded, name), getattr(original, name))
            self.assertFalse(getattr(loaded, name).flags.writeable)
        self.assertIsNone(another._inspection_view)
        self.assertIsNone(loaded._verified_by)

    def test_changed_source_cannot_supply_a_historical_coordinate(self):
        history.prepare(self.vision, self.source, self.cache)
        self.source.write_bytes(self.source.read_bytes() + b"changed")
        self.assertFalse(history.verify_entry(self.vision, self.source, self.cache))
        self.assertIsNone(history.observe(self.vision, self.source, self.cache))

    def test_corrupt_data_or_different_environment_requires_recognition(self):
        history.prepare(self.vision, self.source, self.cache)
        path = history.entry_path(self.vision, self.source, self.cache)
        path.write_bytes(path.read_bytes()[:-8])
        self.assertFalse(history.verify_entry(self.vision, self.source, self.cache))
        self.assertTrue(history.prepare(self.vision, self.source, self.cache))
        another = Recognizer()
        another._history_environment = "2" * 64
        other = history.entry_path(another, self.source, self.cache)
        other.parent.mkdir()
        other.write_bytes(path.read_bytes())
        self.assertFalse(history.verify_entry(another, self.source, self.cache))
        self.assertTrue(history.prepare(another, self.source, self.cache))
        self.assertEqual(another.calls, 1)

    def test_exposure_adjustment_and_scene_reference_keep_original_inspection(self):
        history.prepare(self.vision, self.source, self.cache)
        self.vision.exposure = True
        self.assertFalse(history.prepare(self.vision, self.source, self.cache))
        self.assertEqual(self.vision.calls, 2)
        self.vision.exposure = False
        self.vision._scene_reference = object()
        self.assertFalse(history.prepare(self.vision, self.source, self.cache))
        self.assertEqual(self.vision.calls, 3)

    def test_legacy_filename_and_missing_source(self):
        legacy = self.root / "old-evidence.png"
        legacy.write_bytes(self.source.read_bytes())
        self.assertTrue(history.observe(self.vision, legacy, self.cache).camp)
        self.assertFalse(self.cache.exists())
        self.assertIsNone(history.observe(self.vision, self.root / "missing.png", self.cache))

    @unittest.skipUnless(os.name == 'nt', "Windows candidate path")
    def test_long_candidate_directory(self):
        folder = self.root / ("comparison-" * 9) / ("release-" * 10) / "cache"
        self.assertTrue(history.prepare(self.vision, self.source, folder))
        entry = history.entry_path(self.vision, self.source, folder)
        self.addCleanup(entry.parent.rmdir)
        self.addCleanup(entry.unlink)
        self.assertTrue(history.verify_entry(self.vision, self.source, folder))

    def test_step_summary_timing_preserves_original_three_counters(self):
        from sleep_cmd import step_timing
        from types import SimpleNamespace
        phone = SimpleNamespace(metrics={'capture_seconds': 2})
        engine = SimpleNamespace(vision_seconds=3, state_seconds=4, history_seconds=5)
        self.assertEqual(step_timing(phone, engine), (2, 3, 4, 5))

    def test_capture_path_does_not_persist_a_preflight_or_wrong_image(self):
        frame, _ = history._image(self.source)
        view = self.vision.inspect(frame)
        self.vision._inspection_view = view
        self.vision._inspection_key = b"wrong pixels"
        view._preflight_static = object()
        history.remember(self.vision, self.source, view, self.cache)
        self.assertFalse(self.cache.exists())
        self.vision._inspection_key = hashlib.blake2b(memoryview(frame), digest_size=16).digest()
        fast = replace(view)
        fast._preflight_static = object()
        history.remember(self.vision, self.source, fast, self.cache)
        self.assertFalse(self.cache.exists())
        history.remember(self.vision, self.source, view, self.cache)
        self.assertTrue(history.verify_entry(self.vision, self.source, self.cache))
