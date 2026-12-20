"""Greengrass terrain distribution. No ADB, state, or game input."""
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import sleep_camera as cam


class SupportTests(unittest.TestCase):
    def setUp(self):
        col = np.arange(16)*14.
        self.left = np.column_stack((12+col, 100+col))
        self.right = np.column_stack((600+col, 250+col))

    def test_two_broad_sides(self):
        self.assertTrue(cam._green_distributed(np.vstack((self.left,self.right))))

    def test_one_actor_and_one_stray_landmark(self):
        left = self.left*.2
        left[-1] = [320, 410]
        self.assertFalse(cam._green_distributed(np.vstack((left,self.right))))

    def test_multiple_descriptors_per_keypoint_do_not_qualify(self):
        right = np.repeat(self.right[::4], 10, axis=0)
        self.assertFalse(cam._green_distributed(np.vstack((self.left,right))))

    def test_one_sided(self):
        self.assertFalse(cam._green_distributed(np.vstack((self.left,self.left+100))))

    def test_support_too_sparse(self):
        self.assertFalse(cam._green_distributed(np.vstack((self.left[:11],self.right[:12]))))

    def test_combined_span_too_small(self):
        left = np.column_stack((np.full(16,350), self.left[:,1]))
        right = np.column_stack((np.full(16,612), self.right[:,1]))
        self.assertFalse(cam._green_distributed(np.vstack((left,right))))

    def test_missing_correspondence_does_not_invent_scale(self):
        for wide in (True,False):
            self.assertIsNone(cam.register(([],None),([],None),wide=wide,green_camera=True))

    def test_only_default_on_this_island(self):
        c = cam.Camera.__new__(cam.Camera)
        for scene, target, wanted in [('taupe_hollow',False,False), ('greengrass_isle',True,False),
                                      ('greengrass_isle',False,True), (None,False,False)]:
            c.env = {"scene":scene}
            c.target = target
            self.assertEqual(c._green_default(),wanted)
