"""Replay real independent returns and a simulated shift. No device access."""
import sys
from pathlib import Path
import unittest
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import sleep_camera as cam
import sleep_geometry as geo


class CameraTest(unittest.TestCase):
    def test_three_returns_and_social(self):
        ref = cam.features(cv2.imread(str(cam.BASE/"center0.png")))
        for name in ("center1", "center2", "social_return"):
            image = cv2.imread(str(cam.BASE/(name+".png")))
            self.assertTrue(cam.aligned(cam.register(ref,cam.features(image)),True))

    def test_drift_and_vertical(self):
        image = cv2.imread(str(cam.BASE/"center0.png"))
        ref = cam.features(image)
        for dx, dy, scale, expected in ((100,0,1,False),(0,300,1,True),(0,0,1.1,False)):
            shifted = cv2.warpAffine(image,np.float32([[scale,0,dx],[0,scale,dy]]),geo.NATIVE_SCREEN)
            m = cam.register(ref,cam.features(shifted))
            self.assertEqual(cam.aligned(m),expected)
            self.assertFalse(cam.aligned(m,True))
        self.assertFalse(cam.aligned(None))
        self.assertTrue(geo.in_hud_native((1500,1720)))
        self.assertTrue(geo.in_hud_native((2450,380)))

    def test_scope(self):
        self.assertNotEqual(cam.Camera(cam.environment("a",{})).path,cam.Camera(cam.environment("b",{})).path)
        self.assertNotEqual(cam.Camera(cam.environment("a",{})).path,
                            cam.Camera(cam.environment("a",{"model":"other"})).path)

