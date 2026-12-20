"""Two observed anchors, two returns and four corners of a real lower traverse."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cv2
import sleep_skill_zoom as z
import sleep_observations as book
from test_fs_v35_environment import ROOT, REAL, sv

class DistributedRebounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f = ROOT/"tests/v35/rebound521.json"
        cls.case = json.loads(f.read_bytes())
        cp = cls.case["cp"]
        for step in cp["island_observations"]["settling"]:
            step["before_after"] = [str(REAL/p) for p in step["before_after"]]
        tmp = Path(cls.enterClassContext(TemporaryDirectory()))
        p = tmp/cp["camera_key"]
        p.write_text(json.dumps(cls.case["camera"]), encoding="utf8")
        read = z.guard.run_image
        cls.enterClassContext(patch.object(z.guard,"run_image",side_effect=lambda p: read(p,data=REAL/"patrol_data")))
        with patch.object(z.camera,"STORE",tmp):
            cls.cam = z.camera.Camera(cls.case["camera"]["environment"])
        cls.cam.base_environment = cp["field_binding"]["base"]
        cls.t = cls.case["at"]

    def setUp(self):
        self.cp = copy.deepcopy(self.case["cp"])
        self.run = copy.deepcopy(self.case["run"])
        self.link = self.cp["field_binding"]
        self.h = [r["dy"] for r in self.cp["island_observations"]["traversal"]]

    def window(self):
        return z._seek_window(self.run,self.cp,98,self.t,REAL/self.case["segment"])

    def test_real_displaced_scale_and_independent_live_ground(self):
        cam = self.cam
        initial = copy.deepcopy(cam.data)
        book.calibrate_local(cam)
        proof = cam._helper_calibration
        self.assertEqual(proof["basis"], "two_returns_two_local")
        self.assertAlmostEqual(proof["gain"], 1.28602, places=4)
        self.assertEqual(cam.data,initial)
        self.assertFalse(cam.data["absolute_default_known"])
        pixels = z.field.image_record(cam.data["center"])[1]
        img = cv2.resize(pixels,(1866,1166),interpolation=cv2.INTER_AREA)
        view = sv.View(True,image=img,scene_key="greengrass_isle",scene_status="CAMP_READY",hud_verified=True)
        self.assertAlmostEqual(book._camera(cam,view)[0],proof["gain"],delta=.005)
        with patch.object(z.field,"_fixed_link",return_value=None):
            self.assertIsNone(book._camera(cam,view)[0])
        with patch.object(cam,"measure",return_value=dict(scale=1.2,dx=0,dy=0,inliers=80)):
            self.assertIsNone(book._camera(cam,view)[0])

    def test_oscillation_is_not_a_turn_or_an_edge(self):
        prior = copy.deepcopy(self.cp)
        self.assertEqual(z._rebound_turns(self.h),(2,4,8,9))
        self.assertIsNone(z._turns(self.h))
        self.assertFalse(z._alternating(self.h))
        rows = self.window()
        self.assertEqual(len(rows),10)
        known,picks = z._seek_evidence(self.cam,self.link,rows)
        self.assertEqual(len(set(known["hashes"])),2)
        self.assertEqual([a["serial"] for a,_ in picks],[91,93,97,98])
        self.assertEqual(len(picks[0][0]["links"]),6)
        self.assertTrue(all(a["rebound"] and a["origin"]["inliers"]>=50 for a,_ in picks))
        pair = [z.camera.features(z.field.image_record(photo)[1],wide=True) for photo in self.case["pair"]]
        with patch.object(z.ident,"_sites",side_effect=pair):
            result = z._seek_scale(picks,object(),object())
        self.assertEqual(len(result),8)
        self.assertTrue(all(r.get("basis")=="local" and abs(r["scale"]-1)<.004 for r in result))
        self.assertEqual(self.cp,prior)
        self.assertEqual(self.run["completed_laps"],0)

    def test_ordinary_motion_disagreement_and_short_windows_refused(self):
        h = self.h
        for values in (h[:9],h[:-1]+[-1490],h[:2]+[-1497]+h[3:],
                       [i*11 for i in range(10)], [0,220]*5,
                       h[:4]+[None]+h[5:], h[:-1]+[float("nan")],h[:7]+[-800]+h[8:]):
            self.assertIsNone(z._rebound_turns(values),values)
        self.cp["island_observations"]["settling"][-3]["rechecked"]=False
        self.assertIsNone(self.window())

    def test_wrong_binding_stale_frame_and_camera_key_veto(self):
        rows = self.window()
        for field,changed in (("key","other.json"),("mode","adjusted"),("source","x"),("at",self.t)):
            self.assertIsNone(z._seek_evidence(self.cam,{**self.link,field:changed},rows))
        self.cp["island_observations"]["traversal"][-1]["scale"]=1.1
        self.assertIsNone(self.window())
        self.assertIsNone(z._enlarged_reference(self.cam,self.link["base"],({"hashes":["x","x"]},(1,2))))

    def test_no_fallback_via_adjacent_view_on_conflict(self):
        with patch.object(z.field,"_fixed_link",return_value=None), \
             patch.object(z.camera,"register",return_value=dict(dx=26,dy=0,scale=1,inliers=90)):
            self.assertEqual(z._origin_link(self.cam,object(),{}),(None,None))
        with patch.object(z.field,"_fixed_link",return_value=None), \
             patch.object(z.camera,"register",return_value=None):
            self.assertEqual(z._origin_link(self.cam,object(),{}),(None,None))

    def test_fresh_checks_cannot_grant_scale_on_a_single_anchor(self):
        picks=[(dict(local=True,rebound=True,dy=-1300),object()) for _ in range(4)]
        shift=dict(scale=1.,dx=0,dy=0,inliers=105)
        for bad in (None,dict(shift,inliers=46),dict(shift,dx=6),dict(shift,dy=11),dict(shift,scale=1.02)):
            with patch.object(z.ident,"_sites",return_value=True), \
                 patch.object(z.field,"_fixed_link",side_effect=[shift]*8+[bad]):
                self.assertIsNone(z._seek_scale(picks,object(),object()))
