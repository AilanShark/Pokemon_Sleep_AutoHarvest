"""Replay one missed v34 exit. No live control, state mutation or new end."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import unittest
import weakref
from types import SimpleNamespace as NS

import cv2
import numpy as np
from test_fs_v35_environment import ROOT, REAL, legacy, field, sv, sl


FIXTURE = json.loads((ROOT / "tests/v35/scene521.json").read_bytes())
STAGES = ("before","preflight","early","after")


def read_frame(name, kind):
    key = FIXTURE[kind][name]
    rel = (Path(FIXTURE["directory"])/"screenshots"/(key+".png")).relative_to("patrol_data/runs")
    path = next(p for base in ("patrol_data/runs","PMSleep_runs_archive","patrol_data/runs_archive")
                if (p := REAL/base/rel).is_file())
    assert path.resolve() == path and path.is_relative_to(REAL)
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == key
    return path, cv2.imdecode(np.frombuffer(raw,np.uint8),1)


class DepartingOnly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rv = sv.Vision(ROOT)
        cls.rv._pool.shutdown()
        cls.rv._pool = ThreadPoolExecutor(max_workers=1)
        cls.addClassCleanup(cls.rv._pool.shutdown)
        profile = json.loads((ROOT/"patrol_data/config/devices.json").read_bytes())["profiles"]["mumu-0-fs"]
        profile["game_version"]["name"] = "3.10.0"
        cls.rv.bind_scene_profile(profile)
        pairs = {}
        for name in ("origin", *STAGES):
            rec = read_frame(name,"images")
            _, src = read_frame(name,"originals")
            assert src.shape[1::-1] == (2304,1440)
            assert np.array_equal(rec[1],sv.geo.reference_frame(src))
            pairs[name] = rec
        cls.pairs = pairs
        cls.raw = [pairs[k][1] for k in STAGES]
        cls.frames = [sv.as_canvas(f) for f in cls.raw]
        cls.views = [cls.rv.inspect(f) for f in cls.frames]
        cls.origin = pairs["origin"][1]
        for i,(v,f) in enumerate(zip(cls.views,cls.frames)):
            v._source_frame = weakref.ref(f)
            v._source_mono = 10.+i

    def test_only_retain_the_existing_upper_departure_and_leave_all_masks(self):
        paths = [self.pairs[k][0] for k in STAGES]
        recorded = {p:(p,im) for p,im in self.pairs.values()}
        recorded["old"] = self.pairs["origin"]
        source = {id(f):r for f,r in zip(self.frames,self.raw)}
        masks = [[v.motion_mask.copy(),v.sweep_block.copy()] for v in self.views]
        key,run,cp = legacy.stage("down")
        cp["position"] = [0,0]
        io = NS(input_serial=885,owns_input=True,manual_wait=False,directory=paths[0].parents[1],
                adapter=NS(landscape=True),native_for=lambda frame:source.get(id(frame)))
        engine = NS(io=io,vision=self.rv,_stage=sl.Engine._stage,cycle_id="run",pending_sweep=None,
                    zoom_pending=False,skill_return=False,camera=NS(path=Path("cam.json"),env={"scene":"greengrass_isle"}))
        with patch.object(field,"image_record",side_effect=recorded.get):
            result = field.retained_origin(engine,run,cp,key,"down",paths,
                        (self.views[0],self.views[2],self.views[3]),(11.,self.raw[1]),885)
        self.assertIsNotNone(result)
        self.assertEqual(len(result["pairs"]),6)
        self.assertEqual(len(result["upper_links"]),4)
        self.assertGreaterEqual(len(result["tag_offsets"]),2)
        self.assertGreaterEqual(result["dynamic_foreground"]["motion_points"],6)
        self.assertEqual(field.preserve_origin(engine,run,cp,key,"down",result),{"up":0})
        self.assertEqual(run["completed_laps"],0)
        self.assertEqual(run["attempts"][key],7)
        self.assertEqual(cp["position"],[0,0])
        self.assertEqual(cp["edges"],{"up":0})
        io.manual_wait = True
        self.assertIsNone(field.preserve_origin(engine,run,cp,key,"down",result))
        for v,(motion,block) in zip(self.views,masks):
            np.testing.assert_array_equal(motion,v.motion_mask)
            np.testing.assert_array_equal(block,v.sweep_block)

    def test_refuse_wrong_direction_no_origin_missing_face_and_frozen_frames(self):
        def test(direction="down",origin=None):
            return field._tag_still(self.rv,self.views,self.raw,direction,origin=origin)
        self.assertIsNone(test())
        self.assertIsNone(test("up",self.origin))
        with patch.object(self.rv,"_snorlax_guards",return_value=[]):
            self.assertIsNone(test(origin=self.origin))
        self.assertIsNone(field._tag_still(self.rv,[*self.views[:3],self.views[2]],self.raw,"down",origin=self.origin))

    def test_other_motion_even_one_landmark_or_one_link_vetoes(self):
        def prove():
            return field._tag_still(self.rv,self.views,self.raw,"down",origin=self.origin)
        with patch.object(field,"_fixed_link",return_value=dict(inliers=110,scale=1.0,dx=.1,dy=2.)):
            self.assertIsNone(prove())
        with patch.object(self.rv,"_landmark_shift",return_value=(0.,2.)):
            self.assertIsNone(prove())
        a = np.array([[5.+12.*i,80.] for i in range(13)])
        b = a.copy()
        b[:7,1] -= 3.
        with patch.object(self.rv,"_sift_model",return_value=(np.eye(2,3),a,b)), \
             patch.object(self.rv,"motion",return_value="NO_MOVEMENT_CONFIRMED"):
            self.assertIsNone(field._animated_face(self.rv,self.views,self.views,[],"down",self.origin,np.array([0.,3.])))
