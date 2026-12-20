"""Read-only events on a temporary layout and a missed departure. Never operate the game."""
from pathlib import Path
import copy
import hashlib
import sys
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import weakref
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'tests')]
import sleep_camera as sc
import sleep_field as field
import sleep_vision as sv
import sleep_observations as book
import sleep_loop as sl
import sleep_skill_zoom as zoom
import test_fs_v33u_retain as legacy

CASE=json.loads((ROOT/'tests/v35/scene518.json').read_bytes())
REAL=ROOT.parents[1] if ROOT.parent.name=="backup" else ROOT

def path_for(k):
    p=REAL/CASE["directory"]/"screenshots"/(CASE['images'][k]+".png")
    if not p.exists():
        p=REAL/"PMSleep_runs_archive"/p.relative_to(REAL/"patrol_data/runs")
    assert p.resolve().is_relative_to(REAL)
    return p

def photo(k):
    p=path_for(k)
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==p.stem
    return cv2.imdecode(np.frombuffer(b,np.uint8),1)


class NewScale(unittest.TestCase):
    def setup_layout(self):
        info=json.loads((ROOT/"patrol_data/datasets/fs_v33o/greengrass_pair.json").read_bytes())
        env={k:v for k,v in info['environment'].items() if k!='layout'}
        return NS(path=Path("camera.json"),env=dict(env,layout="observed-"+CASE["images"]["layout"][:16]),
           base_environment=env,target=False,wide_reference=sc.features(photo("layout"),wide=True),
           data=dict(source="live-observed",absolute_default_known=False,sha256=CASE["images"]["layout"]),
           measure=lambda x:dict(inliers=110,scale=1.,dx=0,dy=0))

    def test_actual_two_matching_default_references_and_no_change_to_camera_file(self):
        cam=self.setup_layout();prior=copy.deepcopy(cam.data)
        book.calibrate_local(cam)
        proof=cam._helper_calibration
        self.assertIsNotNone(proof)
        self.assertEqual(proof['scales'],CASE['approved'])
        im=cv2.resize(photo("layout"),(1866,1166))
        v=sv.View(True,image=im,scene_key="greengrass_isle",scene_status="CAMP_READY",hud_verified=True)
        self.assertAlmostEqual(book._camera(cam,v)[0],1.058755,places=5)
        self.assertEqual(prior,cam.data)
        with patch.object(zoom,"_references",side_effect=AssertionError("unexpected reread")):
            book.calibrate_local(cam)
        cam.data["sha256"]="other"
        self.assertIsNone(book._camera(cam,v)[0])

    def test_conflict_does_not_imply_a_default_or_change_camera(self):
        cam=self.setup_layout()
        with patch.object(zoom,"_references",return_value=({"hashes":["a","b"]},((),()))), \
             patch.object(zoom,"_link",side_effect=[dict(scale=1.,dx=0,dy=0),dict(scale=.89,dx=0,dy=0)]):
            book.calibrate_local(cam)
            self.assertIsNone(cam._helper_calibration)
            self.assertFalse(cam.data["absolute_default_known"])


class Departure(unittest.TestCase):
    def test_v34_missed_drag_at_already_verified_upper_edge(self):
        rv=sv.Vision(ROOT)
        rv._pool.shutdown()
        rv._pool=ThreadPoolExecutor(max_workers=1)
        self.addCleanup(rv._pool.shutdown)
        profile=json.loads((ROOT/'patrol_data/config/devices.json').read_bytes())['profiles']['mumu-0-fs']
        profile['game_version']['name']='3.10.0'
        rv.bind_scene_profile(profile)
        raw=[photo(k)for k in ('before','preflight','early','after')]
        origin=photo('origin')
        frames=[sv.as_canvas(p)for p in raw]
        views=[rv.inspect(f)for f in frames]
        self.assertEqual('UNKNOWN',rv.motion(views[0],views[3],'down'))
        self.assertIsNone(field._tag_still(rv,views,raw,'down'))
        self.assertIsNone(field._tag_still(rv,views,raw,'up',origin=origin))
        self.assertIsNone(field._tag_still(rv,views,raw,'down',origin=photo('layout')))
        for n,(v,f)in enumerate(zip(views,frames)):
            v._source_mono=100.+n
            v._source_frame=weakref.ref(f)
        paths=[path_for(k)for k in ('before','preflight','early','after')]
        recorded={p:(p,i)for p,i in zip(paths,raw)};recorded["old"]=(path_for("origin"),origin)
        real={id(f):im for f,im in zip(frames,raw)}
        key,run,cp=legacy.stage("down")
        cp["position"]=[0,0]
        after=copy.deepcopy((run,cp))
        io=NS(input_serial=874,owns_input=True,manual_wait=False,directory=paths[0].parents[1],
                 adapter=NS(landscape=True),native_for=lambda v:real.get(id(v)))
        e=NS(io=io,vision=rv,_stage=sl.Engine._stage,cycle_id="run",pending_sweep=None,zoom_pending=False,
             skill_return=False,camera=NS(path=Path("cam.json"),env={"scene":"greengrass_isle"}))
        def prove():
            with patch.object(field,"image_record",side_effect=recorded.get):
                return field.retained_origin(e,run,cp,key,"down",paths,(views[0],views[2],views[3]),(101.,raw[1]),874)
        proof=prove()
        self.assertIsNotNone(proof)
        self.assertEqual(len(proof["pairs"]),6)
        self.assertEqual(len(proof["upper_links"]),4)
        self.assertGreaterEqual(len(proof["tag_offsets"]),2)
        self.assertEqual(field.preserve_origin(e,run,cp,key,"down",proof),{"up":0})
        self.assertEqual((run,cp),after)
        with patch.dict(cp,{"position":[0,-80]}):
            self.assertIsNone(prove())
        with patch.object(io,"manual_wait",True):
            self.assertIsNone(prove())
