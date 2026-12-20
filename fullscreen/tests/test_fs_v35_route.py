"""Only the subsequent drag length may change. Never infer an edge."""
from pathlib import Path
import copy
import json
import sys
import unittest
from unittest.mock import patch
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import sleep_camera as camera
import sleep_field as fields


class ReverseSequence(unittest.TestCase):
    def setUp(self):
        rows=json.loads((ROOT/'tests/v35/reverse.json').read_bytes())['cases']
        self.stage="patrol:seek-down"
        self.stamp="2026-12-15T18:08:26.000+08:00"
        self.scene="greengrass_isle"
        poses=[]
        steps=[]
        self.cp=dict(last_stage=self.stage,scene_key=self.scene,seek="down",last_motion="UNKNOWN",
            camera_key="fixture",position=[0,-250],still=0,edges={},
            island_observations=dict(scene=self.scene,key="fixture",traversal=poses,settling=steps))
        self.rows=rows
        self.poses,self.steps=poses,steps
        for i,row in enumerate(rows):
            poses.append(dict(serial=21+i,scale=1.,scene=self.scene,at=row["at"]))
            steps.append(dict(stage=self.stage,serial=21+i,rechecked=True,before_after=row["before_after"],
                 reverse_probe=dict(attempt=16+i,gesture=row["gesture"],camera="fixture",owner="process",
                          state=row["state"],geometry=row["geometry"])))

    def hint(self,*args):
        return fields.short_after_reverse(self.cp,*(args or (self.stage,22,17,'process',self.stamp)))

    def test_actual_short_return_not_an_alternation(self):
        old=copy.deepcopy(self.cp)
        self.assertFalse(fields.oscillating(self.cp,self.stage))
        self.assertTrue(self.hint())
        self.assertEqual(old,self.cp)

    def test_state_owner_timestamp_and_budget_invalidations(self):
        for x in (("patrol:lap-1-down",22,17,'process',self.stamp),(self.stage,23,17,'process',self.stamp),
                  (self.stage,22,17,'later',self.stamp),(self.stage,22,24,'process',self.stamp),
                  (self.stage,22,17,'process',"2026-12-15T18:10:00+08:00"),
                  (self.stage,22,17,'process',"2026-12-15T18:08:20+08:00")):
            self.assertFalse(self.hint(*x))

    def test_incomplete_or_ambiguous_evidence(self):
        for row,key,value in ((self.cp,"seek","up"),(self.cp,"pending_sweep",{"track":"a"}),
             (self.cp,"scene_key","other"),(self.cp,"camera_key","new"),(self.cp,"zoom_required",True),
             (self.cp,"intent",{"kind":"tap"}),(self.cp,"last_motion","MOVED"),
             (self.steps[1],"rechecked",False),(self.poses[0],"scale",1.03),(self.steps[0],"serial",23),
             (self.steps[1],"before_after",self.steps[0]["before_after"]),
             (self.steps[0]["reverse_probe"],"state","MOVING"),
             (self.steps[1]["reverse_probe"],"state","UNREGISTERED"),
             (self.steps[1]["reverse_probe"],"gesture",[[600,1040],[601,500]]),
             (self.rows[0]["geometry"][2],"dy",-10),(self.rows[0]["geometry"][1],"dy",11),
             (self.rows[0]["geometry"][2],"inliers",17),(self.rows[0]["geometry"][0],"sites",[4,400]),
             (self.rows[0]["geometry"][1],"dx",6),(self.rows[1]["geometry"][1],"scale",float("nan"))):
            with self.subTest(key=key),patch.dict(row,{key:value}):
                self.assertFalse(self.hint())

    def test_still_requires_separate_third_trial(self):
        self.cp.update(last_motion="NO_MOVEMENT_CONFIRMED",still=1)
        self.assertFalse(self.hint())
        self.poses.append(dict(self.poses[-1],serial=23,at="2026-12-15T18:08:25+08:00"))
        steady=self.rows[-1]["geometry"][1]
        rec=dict(self.steps[-1]["reverse_probe"],attempt=18,state="STILL_OR_MISSED",
             short=True,geometry=[steady]*3,gesture=((1200,1440),(1200,1330)))
        self.steps.append(dict(self.steps[1],serial=23,before_after=["c"*64+".png","e"*64+".png"],reverse_probe=rec))
        self.assertTrue(self.hint(self.stage,23,18,"process",self.stamp))
        rec["short"]=False
        self.assertFalse(self.hint(self.stage,23,18,"process",self.stamp))


class ExactFeatureCache(unittest.TestCase):
    def test_pixels_camera_mask_and_result_isolation(self):
        camera._features.cache_clear()
        rng=np.random.default_rng(784)
        im=rng.integers(0,256,(600,960,3),np.uint8)
        a,b=camera.features(im)
        self.assertTrue(b.size)
        expected=b.copy()
        b[:]=0
        x,y=camera.features(im.copy())
        np.testing.assert_array_equal(a,x)
        np.testing.assert_array_equal(y,expected)
        self.assertEqual(camera._features.cache_info().hits,1)
        im[431,233]=[1,0,2]
        camera.features(im)
        camera.features(im,wide=True)
        self.assertEqual(camera._features.cache_info().misses,3)

    def test_exact_neighbours_preserve_ratio_and_direction(self):
        camera._matches.cache_clear()
        rng=np.random.default_rng(6543)
        a=rng.normal(size=(65,128)).astype(np.float32)
        b=a+rng.normal(size=a.shape).astype(np.float32)*.4
        for x,y in ((a,b),(b,a),(a,b)):
            for ratio in (.76,.72):
                expected=[(m.queryIdx,m.trainIdx)for m,n in cv2.BFMatcher().knnMatch(x,y,k=2)
                          if m.distance<ratio*n.distance]
                self.assertEqual(camera.accepted_pairs(x,y,ratio),expected)
        self.assertEqual(camera._matches.cache_info().misses,2)
        a[6,1]=0
        camera.accepted_pairs(a,b,.72)
        self.assertEqual(camera._matches.cache_info().misses,3)
