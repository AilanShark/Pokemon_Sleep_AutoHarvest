import unittest
import cv2
import numpy as np
from sleep_cmd import fixed_landmarks, pinch_disagreement


class PinchMotion(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(45).integers(0,255,(600,960,3),dtype=np.uint8)

    def test_moving_helper_static_world(self):
        b = self.a.copy()
        b[120:350,300:510] = 0
        self.assertTrue(pinch_disagreement((self.a,b,self.a)))

    def test_persistent_pan_or_scale_stays_protected(self):
        for b in (np.roll(self.a,3,axis=0),cv2.warpAffine(self.a,cv2.getRotationMatrix2D((480,300),0,1.08),(960,600))):
            self.assertFalse(pinch_disagreement((self.a,b,b)))
            self.assertFalse(pinch_disagreement((self.a,self.a,b)))

    def test_hud_and_empty_floor_do_not_prove_stillness(self):
        self.a[100:470] = 0
        self.assertFalse(fixed_landmarks(self.a,self.a))


class PostSweepMotion(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace as NS
        from sleep_loop import Engine
        import time
        self.e = Engine.__new__(Engine)
        self.e.io = NS(adapter=NS(landscape=True), evidence=lambda *a: None)
        self.e._record_screen = lambda msg: None
        self.e.last_help_sweep = {"swept_at": time.monotonic()}
        self.a = np.random.default_rng(45).integers(0,255,(600,960,3),dtype=np.uint8)
        self.view = NS(camp=True)
        self.e.observation_baseline = (self.a,self.view)
        self.e._background_change = lambda *a: dict(kind="TRANSLATED",shift=(12,0),scale=1.)

    def test_static_landmarks_discard_once(self):
        from sleep_loop import HumanIntervention
        b = self.a.copy()
        b[140:340,355:575] = 0
        self.assertFalse(self.e._guard_patrol_pair(b,self.view,self.a.copy(),self.view))
        with self.assertRaises(HumanIntervention):
            self.e._guard_patrol_pair(b,self.view,self.a.copy(),self.view)

    def test_real_pan_scale_and_expired_window_still_wait(self):
        from sleep_loop import HumanIntervention
        pan = np.roll(self.a,8,axis=0)
        with self.assertRaises(HumanIntervention):
            self.e._guard_patrol_pair(pan,self.view,pan.copy(),self.view)
        self.e.last_help_sweep["swept_at"] -= 30
        with self.assertRaises(HumanIntervention):
            self.e._guard_patrol_pair(self.a.copy(),self.view,self.a.copy(),self.view)
        self.e.last_help_sweep["swept_at"] += 30
        self.e._background_change = lambda *a: dict(kind="SCALE_CHANGED",scale=1.1)
        with self.assertRaises(HumanIntervention):
            self.e._guard_patrol_pair(self.a.copy(),self.view,self.a.copy(),self.view)
