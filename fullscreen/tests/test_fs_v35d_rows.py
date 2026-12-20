"""Replays of the actual preflight, both independent return frames and row checks."""
import contextlib
import copy
import hashlib
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import weakref
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import sleep_camera as sc
import sleep_drop_model as dm
import sleep_observations as book
import sleep_skill_dress as dress
import sleep_skill_identity as identity
from test_fs_v35_environment import ROOT, REAL, sl, sv
from test_fs_v35d_rank import load_image

CASES=json.loads((ROOT/"tests/v35/rows526.json").read_bytes())


def vision():
    v=sv.Vision(ROOT)
    v._pool.shutdown()
    v._pool=ThreadPoolExecutor(max_workers=1)
    cfg=json.loads((ROOT/"patrol_data/config/devices.json").read_bytes())["profiles"]["mumu-0-fs"]
    cfg["game_version"]["name"]="3.10.0"
    v.bind_scene_profile(cfg)
    return v


def engine(v,size=(2304,1440)):
    e=sl.Engine.__new__(sl.Engine)
    e.io=NS(owns_input=True,manual_wait=False,adapter=NS(actual=size,landscape=True),
            input_serial=199,sweep_sent=[],sweep_refreshing=False)
    e.vision=v
    e.observations=book.Observations(e.io)
    e.registrations={}
    e.vision_seconds=0.
    e._dynamic_rows=None
    e._sweep_ready_frame=None
    e._sweep_blocked=e.skill_return=False
    e._sweep_observed=[]
    return e


def pending(case,origin):
    row,actor=case["row"],case["actor"]
    stamp=time.monotonic()-20
    return dict(view=origin,source=case["images"][0]["path"],track=row["track"],label=row["label"],
                point=tuple(actor["safe_body_virtual"]),tap_ack=row["tap_ack"],at=stamp,tap_started=stamp,
                bubble=tuple(actor["bubble"]),owner_box=tuple(actor["v34_box_virtual"]),_actor=actor,
                skill=True,redo_count=0)


class ActualRow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v=vision()
        cls.addClassCleanup(cls.v._pool.shutdown)
        cls.frames=[load_image(record) for record in CASES["columns"]["images"]]
        cls.views=[cls.v.inspect(f) for f in cls.frames]

    def setUp(self):
        self.e=e=engine(self.v)
        self.before,self.base,self.check=self.views
        self.case=CASES["columns"]
        row=self.case["row"]
        p=e.pending_sweep=pending(self.case,self.before)
        self.p=p
        self.body=tuple(row["body"])
        self.box=p["scaled_box"]=tuple(row["model_box"])
        self.base._field_camera=(row["row_strategy"]["zoom"],"measured_on_original")
        self.grid,actor=e.observations.start_rows(self.base,self.body,self.box,p,
                           e._sweep_drops(self.base,self.body),None,False)
        self.points,box=e._row_plan(self.base,p["label"],self.body,p,prediction=self.grid)
        self.active=e._dynamic_rows=dict(track=p["track"],actor=actor,body=self.body,box=box,
                scene=self.base.scene_key,view=self.base,plan=tuple(self.points),
                basis=self.grid.details["source"],reason=self.grid.details["reason"],immediate=False)
        e._sweep_view=self.base
        self.top=[q for q in self.points if q[1]==self.points[0][1]]
        self.lower=self.points[len(self.top):]

    def check_row(self):
        return self.e._recheck_sweep(self.frames[-1],self.lower,tuple(self.top),
                                      ("heracross",self.body,self.box))

    def test_unchanged_post_skill_projection_uses_both_new_masks(self):
        self.assertEqual(self.grid.details["column_basis"],"fresh_inner_columns")
        self.assertEqual(len(self.points),14)
        self.assertFalse(self.e._safe_sweep_points(self.check,[(3158,869)]))
        self.assertNotIn((3158,869),self.lower)
        self.assertEqual(self.e._screen_sweep_points(self.check,self.points),self.points)
        checked,proof=self.check_row()
        self.assertEqual(checked,self.lower)
        self.assertEqual(proof["plan"],[list(q) for q in self.points])
        self.assertEqual(proof["track"],self.p["track"])
        self.assertFalse(set(checked)&set(self.top))
        self.assertEqual(self.e.io.sweep_sent,[])

    def test_current_zoom_must_agree(self):
        fit=dict(scale=1.,dx=0.,dy=0.)
        self.assertAlmostEqual(book.refresh_zoom(self.active,fit,self.base,self.check),1.05842,places=4)
        for k,value in [("scale",1.058),("dy",4.5),("dx",-5.),("scale",float("nan"))]:
            with patch.dict(fit,{k:value}):
                self.assertIsNone(book.refresh_zoom(self.active,fit,self.base,self.check))
        with patch.object(self.check,"_field_camera",(1.0,None),create=True):
            self.assertIsNone(book.refresh_zoom(self.active,fit,self.base,self.check))
        with patch.dict(self.active,track="other"):
            self.assertIsNone(book.refresh_zoom(self.active,fit,self.base,self.check))

    def test_duplicate_or_new_hazard_fails_closed(self):
        with patch.dict(self.p,completed_native=[sv.geo.to_native(self.lower[0])]):
            with self.assertRaises(sl.FrameChanged):
                self.check_row()
        with patch.object(self.e.io,"manual_wait",True):
            with self.assertRaises(sl.FrameChanged):
                self.check_row()
        with patch.dict(self.p,at=time.monotonic()-91):
            with self.assertRaises(sl.FrameChanged):
                self.check_row()

    def test_projection_per_viewport(self):
        for size in [(1920,1200),(2304,1440),(2560,1600),(3840,2400)]:
            self.e.io.adapter.actual=size
            for v in (self.base,self.check):
                self.assertEqual(self.e._screen_sweep_points(v,self.points),self.points)
        self.e.io.adapter.actual=(1920,1080)
        self.assertFalse(self.e._screen_sweep_points(self.check,self.points))

    def test_order_never_changes_points_or_reorders_a_detour(self):
        details={"source":"form","reason":"214|standard_female","rows_virtual":[779,869]}
        grid=dm.Grid(tuple(self.points),details)
        audit={}
        moved=dm.delivery_order(self.points,grid,audit)
        self.assertEqual(moved,self.lower+self.top)
        self.assertEqual(audit["dispatch_rows_virtual"],[869,779])
        for points in (self.points[1:],self.points[:-1],self.top,self.points+[self.points[-1]],
                       [(x,y+1) for x,y in self.points]):
            self.assertEqual(dm.delivery_order(points,grid),points)
        self.assertEqual(dm.delivery_order(self.points,self.grid),self.points)

class UpperTorso(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v=vision()
        cls.addClassCleanup(cls.v._pool.shutdown)
        cls.case=CASES["dress"]
        original,pre,_,a,b=[load_image(record) for record in cls.case["images"]]
        cls.old=cls.v.inspect_body_preflight(pre,cls.v.inspect(original))
        assert book._pixels(cls.old)==cls.case["work_sha256"]
        cls.old._field_token="actual-preflight"
        cls.frames=[pre,a,b]
        cls.first,cls.last=cls.v.inspect(a),cls.v.inspect(b)
        for f,v in zip(cls.frames,(cls.old,cls.first,cls.last)):
            v._source_frame=weakref.ref(f)
        cam=cls.camera=sc.Camera.__new__(sc.Camera)
        info=cls.case["camera"]
        cam.path=Path("8786885acf84abc1.json")
        cam.data=info["data"]
        cam.env=cam.data["environment"]
        cam.target=False
        cam.base_environment={k:v for k,v in cam.env.items() if k!="layout"}
        src=REAL/cam.data["center"]
        if not src.exists():
            src=REAL/"PMSleep_runs_archive"/src.relative_to(REAL/"patrol_data/runs")
        raw=src.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==info["center_sha256"]==cam.data["sha256"]
        cam._set_reference(cv2.imdecode(np.frombuffer(raw,np.uint8),1))
        book.calibrate_local(cam)

    def setUp(self):
        e=self.e=engine(self.v)
        e.camera=self.camera
        p=e.pending_sweep=self.p=pending(self.case,self.old)
        p.update(skill_serial=self.case["row"]["serial"],skill_only=True,
                 declared_skill=self.case["row"]["actor"],skill_proof=self.case["images"][2]["path"])
        e.io.input_serial=p["skill_serial"]
        e.observations.bound=(p["track"],self.old._field_token,p["_actor"],None,0)

    def verify(self):
        return dress.verify(self.e,self.p,self.first,self.last)

    def test_actual_raised_torso_and_stable_hem(self):
        self.assertIsNone(identity._origin(self.v,self.p))
        res=self.verify()
        self.assertIsNotNone(res)
        plan=res["proof"][0]["plan"]
        self.assertEqual(plan,res["proof"][1]["plan"])
        self.assertEqual(len(plan),16)
        self.assertEqual(len({t[1] for t in plan}),2)
        self.assertTrue(all(t[1]>res["box"][3] for t in plan))
        self.p.update(skill_model=res["pose"],owner_checks=res["proof"],scaled_box=res["box"])
        for v,f in zip((self.first,self.last),self.frames[1:]):
            self.assertTrue(identity.verify_live(self.v,v,self.p,res["point"],res["box"]))
            self.e._sweep_view=v
            self.e._sweep_ready_frame=f
            points=[tuple(pt) for pt in plan]
            self.assertEqual(self.e.before_sweep(f,points),points)
        self.assertFalse(dress.current(self.old,self.p,res["pose"]))
        self.assertFalse(self.e.io.sweep_sent)

    def test_reject_provenance_and_receipt_conflicts(self):
        for k,v in (("skill_serial",1),("skill_proof",None),("redo_count",1),("declared_skill","夢幻"),
                    ("partial_sent",2),("full_bag_failure",True),("track","other"),("unverified_delivery",True),
                    ("skill_identity_conflict",True),("bubble",[300,300]),("point",[300,300])):
            with patch.dict(self.p,{k:v}):
                self.assertIsNone(self.verify())
        for k in ("clipped","occluded"):
            with patch.dict(self.p["_actor"],{k:True}):
                self.assertIsNone(self.verify())
        with patch.object(self.e.io,"manual_wait",True):
            self.assertIsNone(self.verify())
        self.assertIsNone(dress.verify(self.e,self.p,self.first,self.first))
        with patch.object(self.last,"targets",self.last.targets[:1]):
            self.assertIsNone(self.verify())

    def test_true_motion_and_stale_context_do_not_bind(self):
        from dataclasses import replace
        m=dress._profile(self.first)[0]
        self.assertFalse(dress._same_hem(m,replace(m,box=(*m.box[:3],m.box[3]+1))))
        self.assertFalse(dress._same_hem(m,replace(m,core=(m.core[0]+16,m.core[1]))))
        with patch.object(self.first,"top_overlay",True):
            self.assertIsNone(self.verify())
        with patch.object(self.old,"_field_token","stale"):
            self.assertIsNone(self.verify())
