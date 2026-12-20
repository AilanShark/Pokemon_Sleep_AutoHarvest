"""v34 cycle 521. Pixel evidence on disk, controls/clock/ledger in memory only."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from test_fs_v35_renewal import pixels
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import math
import time
import unittest
import weakref

import cv2
import numpy as np
from test_fs_v35_observations import ROOT, host, geo, ob, sp, sv, sl
import sleep_camera as sc
import sleep_skill_shell as fresh
import sleep_skill_identity as identity


REAL = ROOT.parents[1] if ROOT.parent.name == "backup" else ROOT
FIX = json.loads((ROOT/"tests/v35/shuckle521.json").read_bytes())
EVENT = ROOT/"patrol_data/datasets/pokemon_reference/v35/events/skill_shuckle_521.json"


class ShellReturn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = EVENT.read_bytes()
        assert hashlib.sha256(data).hexdigest() == FIX["ref_sha"]
        event = json.loads(data)
        assert event["target_id"]==FIX["track"] and not event["distribution_use"]
        cls.ev = event
        cls.rv = sv.Vision(ROOT)
        cls.rv._pool.shutdown()
        cls.rv._pool = ThreadPoolExecutor(max_workers=1)
        cls.addClassCleanup(cls.rv._pool.shutdown)
        profile = json.loads((ROOT/"patrol_data/config/devices.json").read_bytes())["profiles"]["mumu-0-fs"]
        profile["game_version"]["name"] = event["game_version"]
        cls.rv.bind_scene_profile(profile)
        cam = sc.Camera.__new__(sc.Camera)
        cls.cam = cam
        cam.target = False
        cam.data = FIX["camera"]
        cam.env = cam.data["environment"]
        cam.path = Path("fixture.json")
        cam._set_reference(pixels(cam.data["center"],cam.data["sha256"]))
        cls.frames, cls.views = [], []
        for i,k in enumerate(("pre","first","second")):
            row = event["source"][k]
            raw = pixels(row["original"],row["sha256"])
            assert list(raw.shape[1::-1])==event["screen"]
            ref = geo.reference_frame(raw)
            assert np.array_equal(ref,pixels(row["reference"],row["sha256_reference"]))
            frame = sv.as_canvas(ref)
            v = cls.rv.inspect(frame)
            v._source_frame=weakref.ref(frame)
            v._source_mono=100.+i
            v._field_camera=ob._camera(cam,v)
            cls.frames.append(frame)
            cls.views.append(v)
        cls.src,cls.a,cls.b = cls.views

    def setUp(self):
        e = sl.Engine.__new__(sl.Engine)
        e.vision = self.rv
        e.registrations = {}
        e.camera = self.cam
        e.io = host(ROOT,tuple(self.ev["screen"]))
        e.io.input_serial = FIX["serial"]
        e.skill_return = False
        e.vision_seconds = 0.
        e.cycle_id = "replay"
        e.observations = ob.Observations(e.io)
        self.engine = e
        point = FIX["source_point"]
        cue, = [t for t in self.src.targets if t.kind=="help" and math.dist(t.point,point)<=45]
        # v34 preserved the point but not the exact box imported by the
        # preflight. Re-detect it. The result is a reconstruction only.
        target = replace(cue,point=tuple(point))
        e.observations.bind(self.src,self.src,target,FIX["track"],self.cam)
        actor = e.observations.bound_actor(self.src,FIX["track"])
        self.p = dict(view=self.src,track=FIX["track"],label=cue.label,point=point,
                      bubble=list(cue.bubble),owner_box=cue.owner_box,_actor=actor,
                      source=self.ev["source"]["pre"]["reference"],tap_ack=self.ev["tap_ack"],
                      skill_proof=self.ev["source"]["caption"]["reference"],skill=True,skill_only=True,
                      skill_serial=FIX["serial"],declared_skill=self.ev["name_zh_tw"],tap_started=time.monotonic(),at=time.monotonic())

    def test_original_signal_and_fresh_pair_to_dispatch_gate(self):
        e = self.engine
        self.assertEqual(self.p["bubble"],FIX["bubble"])
        self.assertEqual(self.p["_actor"]["species_id"],"213")
        self.assertIsNone(self.p["_actor"]["zoom"])
        self.assertIsNone(identity.pair(e,self.p,self.a,self.b))
        e.pending_sweep = self.p
        e.io.evidence=lambda f,key:self.ev["source"]["first" if f is self.frames[1] else "second"]["reference"]
        e._state=lambda: (dict(status="ACTIVE",run_id=e.cycle_id),
                          dict(pending_sweep=e._sweep_record(self.p),sweeps=[]),{})
        e._sweep_blocked=True
        with patch.object(e,"_wait_for_sweep",return_value="wait"), patch.object(e,"_sweep",return_value="offline") as dispatch:
            result=e._skill_rescan(self.a,self.frames[2],self.b,"replay")
            dispatch.assert_called_once()
            self.assertIn("offline",result)
            body=dispatch.call_args.args[-1]
            self.assertNotEqual(body,tuple(self.p["point"]))
            self.assertEqual(body,identity._body(self.p["skill_model"])[0])
        first,last=self.p["owner_checks"]
        self.assertEqual(first["verification"],"visible_shell")
        self.assertEqual(first["plan"],last["plan"])
        self.assertEqual(first["work_box"],last["work_box"])
        self.assertGreater(first["neighbourhood"]["relative_scale"],1.06)
        self.assertGreater(last["neighbourhood"]["relative_scale"],1.06)
        self.assertEqual(first["work_box"],[1261,367,1437,515])
        self.assertEqual(len(first["plan"]),16)
        for view in self.a,self.b:
            self.assertTrue(identity.verify_live(e.vision,view,self.p,body,self.p["scaled_box"]))
            self.assertIsNone(identity.local_actor(e.vision,view,self.p,body,self.p["scaled_box"]))
            pts,box=e._row_plan(view,self.p["label"],body,self.p)
            self.assertEqual(first["plan"],[list(p)for p in pts])
            levels=sorted({geo.to_native(p)[1] for p in pts})
            foot=geo.to_native(box[2:])[1]
            self.assertEqual(levels,[foot+40,foot+90])
            # The previous +110 line is too close to the horn.
            self.assertTrue(all(sv.reduced(p)[1]<567-7 for p in pts))
            self.assertEqual(e._safe_sweep_points(view,pts),pts)
            self.assertEqual(e.observations.start_rows(view,body,box,self.p,[],self.cam,False)[0].details["reason"],
                             "pinned_two_view_proof")

    def test_competing_signal_or_partial_shell_is_not_an_actor(self):
        self.assertIsNotNone(fresh._read(self.a))
        targets=fresh.pose.detect(self.a.image)
        only,=[m for m in targets if m["species_id"]=="213"]
        for bad in (targets+[only],[dict(only,variant=None)],[dict(only,evidence=dict(only["evidence"],partial_hud=True))],
                    [dict(only,form_id=None)],[dict(only,status="unknown")],[dict(only,mask_status="occluded")]):
            with patch.object(fresh.pose,"detect",return_value=bad):
                self.assertIsNone(fresh._read(self.a))
        with patch.object(self.b,"scene_key","taupe_hollow"):
            self.assertIsNone(fresh.verify(self.engine,self.p,self.a,self.b))
        model,_,_=fresh._read(self.a)
        with patch.object(self.a,"unresolved_bubble_points",(("help",(3298,1158)),)):
            self.assertIsNone(fresh.current(self.a,self.p,model))
            self.assertEqual(fresh.row_limit(self.a,model,[3300]),0)
        with patch.object(self.b,"top_overlay",True):
            self.assertIsNone(fresh.current(self.b,self.p,model))

    def test_no_name_only_identity_or_previous_tap(self):
        old,hit,_=fresh._read(self.src)
        self.assertTrue(fresh._initial(self.p,old,hit))
        for field,value in (("pose",None),("clipped",True),("occluded",True),("species_id","214"),
                            ("safe_body_virtual",[1,2]),("target_id","elsewhere"),("bubble_owner","candy")):
            changed=dict(self.p,_actor=dict(self.p["_actor"],**{field:value}))
            self.assertFalse(fresh._initial(changed,old,hit))
        self.assertFalse(fresh._initial(self.p,old,dict(hit,mask=np.zeros_like(hit["mask"]))))
        self.assertFalse(fresh._initial(dict(self.p,bubble=[10,20]),old,hit))

    def test_visual_change_and_forbidden_rows_cannot_pass(self):
        e=self.engine
        with patch.object(self.b,"sweep_block",np.full_like(self.b.sweep_block,255)):
            self.assertIsNone(fresh.verify(e,self.p,self.a,self.b))
        with patch.object(fresh.identity,"_correspondences",return_value=None):
            self.assertIsNone(fresh.verify(e,self.p,self.a,self.b))
        a,_,_=fresh._read(self.a)
        m,_,_=fresh._read(self.src)
        self.assertIsNone(fresh._local_geometry(m,a,None))
        points=np.array([[x,y]for x in (850,1050,1150,1510,1640,1760)for y in (180,240,680,760,810)],float)
        self.assertIsNone(fresh._local_geometry(m,a,(points,points+[10,60])))
        with patch.object(fresh,"row_limit",return_value=a.box[3]):
            self.assertIsNone(fresh._plan(e,self.b,"helper",a))

    def test_only_first_confirmed_skill_for_the_same_input(self):
        for k,v in (("skill",False),("declared_skill","夢幻"),("skill_proof",None),("tap_ack",None),
                    ("skill_only",False),("skill_serial",222),("full_bag_failure",True),
                    ("partial_sent",2),("unverified_delivery",True),("redo_count",1),
                    ("needs_new_owner",True),("completed_native",[(120,220)]),("skill_identity_conflict",True)):
            with self.subTest(field=k):
                self.assertIsNone(fresh.verify(self.engine,dict(self.p,**{k:v}),self.a,self.b))
        self.assertIsNone(fresh.verify(self.engine,self.p,self.b,self.b))
        with patch.object(self.engine.io,"manual_wait",True):
            self.assertIsNone(fresh.verify(self.engine,self.p,self.a,self.b))
        with patch.object(self.engine.io,"owns_input",False):
            self.assertIsNone(fresh.verify(self.engine,self.p,self.a,self.b))
    def test_pending_expired_or_intervening_input_must_not_reach_dispatch(self):
        self.engine.pending_sweep=self.p
        with patch.object(self.engine,"_wait_for_sweep",return_value="wait"), \
             patch.object(self.engine,"_sweep",side_effect=AssertionError("illegal action")):
            with patch.dict(self.p,{"tap_started":time.monotonic()-91}):
                self.assertEqual(self.engine._skill_rescan(self.a,self.frames[2],self.b,"replay"),"wait")
            with patch.object(self.engine.io,"input_serial",self.p["skill_serial"]+1):
                self.assertEqual(self.engine._skill_rescan(self.a,self.frames[2],self.b,"replay"),"wait")
