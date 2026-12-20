"""Offline FullScreen helper profiles, large-owner recovery and false-positive controls."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from sleep_vision import Vision, Object, WORK, balloon_owners, helper_profiles


class OwnerTests(unittest.TestCase):
    def test_large_owner_corridor_is_size_gated(self):
        big = Object("large", (300, 270), (200, 190, 400, 350), .98, "helper")
        small = Object("small", (240, 210), (225, 190, 255, 230), .98, "helper")
        self.assertEqual(balloon_owners([big, small], (235, 80), 100, 32), [big])
        self.assertFalse(balloon_owners([big], (195, 80), 100, 32))
        self.assertEqual(len(balloon_owners([big, big], (235, 80), 100, 32)), 2)

    def test_deep_large_contour_with_empty_centre_and_protected_mask(self):
        img = np.full((400, 500, 3), (40, 70, 205), np.uint8)
        floor = np.full(img.shape[:2], 255, np.uint8)
        floor[150:310, 130:370] = 0
        # The historic fixed sample below the tail lands on floor.
        mask = np.zeros_like(floor)
        def segment():
            return Vision._segment_bubble_body(img, floor, mask, (250, 80), 100, 36, 'taupe_hollow')
        obj = segment()
        self.assertIsNotNone(obj)
        x, y = obj.point
        self.assertLessEqual(abs(x-250), 35)
        self.assertGreaterEqual(y, 157)
        mask[150:310, 130:370] = 255
        self.assertIsNone(segment())

    def test_sparkles_and_orange_dots_are_not_help(self):
        v = Vision(ROOT)
        img = np.zeros((WORK[1], WORK[0], 3), np.uint8)
        for x in (100, 300, 500):
            cv2.circle(img, (x, 250), 18, (255,255,255), -1)
            cv2.circle(img, (x, 250), 10, (0,130,240), -1)
        self.assertFalse(v._find_bubbles(img))

    def test_profile_native_conversion_and_hash_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "patrol_data/datasets/helper_profiles/test_species"
            folder.mkdir(parents=True)
            image = np.random.default_rng(44).integers(0, 255, (200,300,3), dtype=np.uint8)
            data = cv2.imencode(".png", image)[1].tobytes()
            (folder / 'pose.png').write_bytes(data)
            pose = dict(file="pose.png", point=[130, 120], sha256=hashlib.sha256(data).hexdigest())
            pack = dict(version=1, scene="taupe_hollow", poses=[pose])
            profile = folder / "profile.json"
            profile.write_text(json.dumps(pack))
            (_, patch, scale, spec), = list(helper_profiles(tmp))
            self.assertEqual(spec["label"], "test_species")
            self.assertEqual(patch.shape[:2], (round(200*scale),round(300*scale)))
            self.assertEqual(spec["min_score"], .92)
            pose["min_score"] = .7
            profile.write_text(json.dumps(pack))
            with self.assertRaises(ValueError):
                list(helper_profiles(tmp))
            pose["min_score"] = .93
            pose["sha256"] = "0"*64
            profile.write_text(json.dumps(pack))
            with self.assertRaises(ValueError):
                list(helper_profiles(tmp))


if __name__ == "__main__":
    unittest.main()
