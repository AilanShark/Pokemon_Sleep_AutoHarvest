"""Use real pictures and a synthetic ledger and clock. No ADB or live state."""
import contextlib
import copy
import json
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import sleep_sweep_review as review
import sleep_observations as book
import sleep_loop as sl
from test_fs_v35_environment import ROOT,REAL,sv,field


class PartialRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data=json.loads((ROOT/"tests/v35/partial521.json").read_bytes())
        cls.case=data
        vision=sv.Vision(ROOT)
        vision._pool.shutdown()
        vision._pool=ThreadPoolExecutor(max_workers=3)
        profile=json.loads((ROOT/"patrol_data/config/devices.json").read_bytes())['profiles']['mumu-0-fs']
        profile["game_version"]["name"]="3.10.0"
        vision.bind_scene_profile(profile)
        cls.views=[]
        read=field.guard.run_image
        try:
            for index in (-1,0,2,3,4,5):
                name=("3d906f10d76e42841306305cbd9560d18bd8a9ef0a532bb2874ab5852c722342.png"
                      if index<0 else data["files"][index])
                p=read(REAL/data["directory"]/name,data=REAL/"patrol_data")
                raw=p.read_bytes()
                assert field.guard.digest(raw)==p.stem
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
                if index<0:
                    reference=vision.inspect(sv.as_canvas(image))
                    continue
                cls.views.append(vision.inspect_body_preflight(sv.as_canvas(image),reference)
                                  if index==0 else vision.inspect(sv.as_canvas(image)))
        finally:
            vision._pool.shutdown()
        cls.vision=vision

    def setUp(self):
        self.row=copy.deepcopy(self.case["row"])
        self.io=NS(manual_wait=False,owns_input=True,input_serial=7,adapter=NS(actual=(2304,1440),landscape=True))
        self.e=e=sl.Engine.__new__(sl.Engine)
        e.io=self.io
        e.observations=book.Observations(self.io)
        e.vision=self.vision
        e.skill_return=False
        e.cycle_id="offline"
        src,decision,refused,self.a,self.b=self.views
        cls=self.case
        e.pending_sweep=p=dict(point=cls["body"],owner_box=cls["box"],track=self.row["track"],view=src,
           source=cls["files"][0],tap_ack=self.row["tap_ack"],bubble=cls["bubble"],label="helper",
           _unconfirmed_transition=True,partial_sent=6,canvas_veto=True,needs_new_owner=True,
           skill=True,redo_count=1,completed_native=tuple(map(tuple,self.row["sent_native"])),
           invalid_view=decision,invalid_box=cls["box"],invalid_body=cls["body"])
        t=next(t for t in src.targets if t.kind=="help" and t.point==tuple(p['point']))
        # Rebuild BOTH the binding and its synthetic debt on this replay.
        # The earlier v34 owner included flowers. Its final edge can vary
        # with the preceding floor model even on identical reference pixels.
        self.assertEqual(tuple(cls["bubble"]),t.bubble)
        self.assertEqual(tuple(cls["box"][:3]),t.owner_box[:3])
        self.assertLessEqual(abs(cls["box"][3]-t.owner_box[3]),2)
        p["owner_box"]=p["invalid_box"]=list(t.owner_box)
        src._field_camera=(1.28602,{"test":True})
        e.observations.bind(src,src,t,p["track"],None)
        p["_actor"]=e.observations.bound_actor(src,p["track"])
        p["at"]=p["tap_started"]=time.monotonic()-48
        self.p=p
        self.cp=dict(pending_sweep=e._sweep_record(p),sweeps=[self.row],tracks=[dict(id=p["track"],attempts=1)])
        self.account={}
        @contextlib.contextmanager
        def transaction():
            yield dict(run_id=e.cycle_id,status="ACTIVE"),self.cp,self.account,{}
        e._update=transaction

    def test_interrupted_row_transfers_to_ground_only(self):
        self.assertEqual(self.p["_actor"]["v34_box_virtual"],self.p["owner_box"])
        self.assertIsNotNone(review._source(self.p))
        self.assertIsNone(field.local_row_owner(self.views[1],self.views[2],self.p["owner_box"],self.p["point"]))
        before=copy.deepcopy(self.cp)
        message=self.e._partial_to_ground(self.a,object(),self.b,self.p)
        self.assertIn("未認定收清",message or "")
        self.assertIsNone(self.e.pending_sweep)
        self.assertEqual(before["tracks"],self.cp["tracks"])
        self.assertEqual(before["sweeps"],self.cp["sweeps"])
        debt=self.cp["deferred_collection"][-1]
        self.assertEqual(debt["camp_review"]["sent"],6)
        self.assertEqual(len(debt["camp_review"]["ground"]),4)
        self.assertEqual(debt["partial_sent"],6)
        self.assertNotIn("point",debt)
        self.assertEqual(debt["kind"],"sweep_residual")

    def test_cannot_bypass_a_skill_or_a_camera_shift(self):
        for name in ("_skill_indication","caption_observed","declared_skill","skill_observed",
                     "full_bag_failure","unverified_delivery","skill_identity_conflict","skill_only"):
            self.assertIsNone(review.partial_review(self.e,dict(self.p,**{name:True}),self.a,self.b,54,90))
        for age in (1,12,25,90,93):
            self.assertIsNone(review.partial_review(self.e,self.p,self.a,self.b,age,90))
        self.assertIsNone(review.partial_review(self.e,self.p,self.a,self.a,52,90))
        with patch.object(field,"steady_sweep_ground",return_value=None):
            self.assertIsNone(review.partial_review(self.e,self.p,self.a,self.b,52,90))
        self.io.manual_wait=True
        self.assertIsNone(review.partial_review(self.e,self.p,self.a,self.b,52,90))

    def test_delivery_is_transaction_specific_and_rechecked_under_lock(self):
        evidence=dict(serial=7,sent=6,viewport=[2304,1440])
        self.assertTrue(review.same_delivery(self.p,evidence,self.row))
        for k,v in (("result","SENT"),("tap_ack","other"),("track","new"),("target_id",None),
                    ("redo_count",1),("sent",5),("frame_check",{}),("row_strategy",{})):
            self.assertFalse(review.same_delivery(self.p,evidence,dict(self.row,**{k:v})))
        with patch.object(review,"partial_review",return_value=evidence):
            self.account["active_bag_event_id"]="busy"
            self.assertIsNone(self.e._partial_to_ground(self.a,object(),self.b,self.p))
            self.account.clear()
            self.io.input_serial+=1
            self.assertIsNone(self.e._partial_to_ground(self.a,object(),self.b,self.p))
            self.io.input_serial-=1
            self.cp["pending_sweep"]["track"]="wrong"
            self.assertIsNone(self.e._partial_to_ground(self.a,object(),self.b,self.p))
        self.assertNotIn("deferred_collection",self.cp)

    def test_small_ordinary_displacement_checks_only_the_same_remaining_points(self):
        p=dict(self.p,skill=False,needs_new_owner=False,redo_count=0)
        actor=p["_actor"]
        plan=tuple((x,y) for y in (2255,2364) for x in (3510,3560,3610,3660))
        grid=NS(points=plan,details=dict(source="geometry",reason="no_proof"))
        active=dict(plan=plan,basis="geometry",reason="no_proof",track=p["track"],actor=actor)
        def check(n=2,safe=list,request=plan[4:],change=None,current=actor):
            fresh=[(x+n,y+1) for x,y in plan]
            return review.same_suffix(change or p,active,current,grid,fresh,plan[:4],request,safe)
        self.assertEqual(check()["already_sent"],4)
        self.assertIsNone(check(11))
        self.assertIsNone(check(safe=lambda q:q[:-1]))
        self.assertIsNone(check(request=plan[5:]))
        self.assertIsNone(check(current=dict(actor,pose="other")))
        self.assertIsNone(check(change=dict(p,skill=True)))
        self.assertIsNone(check(change=dict(p,unverified_delivery=True)))
        self.assertIsNone(check(change=dict(p,point=[0,0])))
        self.assertIsNone(check(current=dict(actor,model_bottom_y=1990)))

    def test_timeout_reports_the_real_partial_count(self):
        self.p["at"]=time.monotonic()-95
        self.e._halt=lambda f,reason: (_ for _ in ()).throw(RuntimeError(reason))
        with self.assertRaisesRegex(RuntimeError,"已有 6 個不同點位實送"):
            self.e._wait_for_sweep(None,"test")
