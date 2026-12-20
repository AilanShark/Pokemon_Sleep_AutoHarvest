"""v34 cycle 521. Pixel evidence on disk, controls/clock/ledger in memory only."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import copy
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
import sleep_skill_group as fresh
import sleep_skill_identity as identity


REAL = ROOT.parents[1] if ROOT.parent.name == "backup" else ROOT
FIX = json.loads((ROOT/"tests/v35/skill521.json").read_bytes())
EVENT = ROOT/"patrol_data/datasets/pokemon_reference/v35/events/skill_observation_521.json"


def pixels(record, digest):
    source = Path(record).relative_to("patrol_data/runs")
    path = next(p for name in ("patrol_data/runs","PMSleep_runs_archive","patrol_data/runs_archive")
                if (p := REAL/name/source).is_file())
    assert path.resolve()==path and path.is_relative_to(REAL)
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==path.stem==digest
    return cv2.imdecode(np.frombuffer(data,np.uint8),1)


class ConfirmedReturn(unittest.TestCase):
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

    def test_entire_skill_path_to_the_dispatch_boundary_without_a_real_input(self):
        e=self.engine
        self.assertIsNone(identity.pair(e,self.p,self.a,self.b))
        e.pending_sweep=self.p
        self.assertTrue(identity.projected_pose_conflict(self.p,self.a,self.b,tuple(self.p["point"])))
        # Save paths are simulated, as are live controls and the active journal.
        e.io.evidence=lambda f,key:self.ev["source"]["first" if f is self.frames[1] else "second"]["reference"]
        e._state=lambda: (dict(status="ACTIVE",run_id=e.cycle_id),
                          dict(pending_sweep=e._sweep_record(self.p),sweeps=[]),{})
        e._sweep_blocked=True
        with patch.object(e,"_sweep",return_value="offline") as dispatch:
            result=e._skill_rescan(self.a,self.frames[2],self.b,"replay")
            dispatch.assert_called_once()
            self.assertIn("offline",result)
            body=dispatch.call_args.args[-1]
            self.assertNotEqual(body,tuple(self.p["point"]))
            self.assertEqual(body,identity._body(self.p["skill_model"])[0])
        a,b=self.p["owner_checks"]
        self.assertEqual(a["verification"],"complete_visible_group")
        self.assertEqual(a["plan"],b["plan"])
        self.assertEqual(a["work_box"],b["work_box"])
        self.assertEqual(len(set(y for x,y in a["plan"])),2)
        self.assertEqual(len(a["plan"]),10)
        self.assertTrue(all(geo.to_native(pt)[1]>1824 for pt in a["plan"]))
        self.assertLessEqual(min(math.dist(geo.to_native(pt),(1076,1928)) for pt in a["plan"]),33)
        for view in (self.a,self.b):
            self.assertTrue(identity.verify_live(e.vision,view,self.p,body,self.p["scaled_box"]))
        self.assertEqual(a["confirmed"].count("214"),2)
        self.assertEqual(a["confirmed"].count("282"),1)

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
        with patch.object(self.a,"targets",()):
            self.assertIsNone(fresh.verify(self.engine,self.p,self.a,self.b))

    def test_no_use_of_a_partial_fifth_body_or_same_species_duplicate(self):
        zoom=self.a._field_camera[0]
        with patch.object(sp,"find",return_value=[]):
            self.assertIsNone(fresh._sight(self.a,zoom,(2304,1440)))
        self.assertIsNone(fresh._sight(self.a,zoom,(1920,1080)))
        data=sp.find(self.a.image,zoom*geo.WORK[1]/36,full=True)
        self.assertEqual(len(data),5)
        for changed in (dict(mask_status="visible_core_only"),dict(species_id="282"),dict(status="unknown")):
            bad=list(data)
            i=next(i for i,x in enumerate(data)if x["species_id"]!="282")
            bad[i]=dict(data[i],**changed)
            with patch.object(sp,"find",return_value=bad):
                self.assertIsNone(fresh._sight(self.a,zoom,(2304,1440)))

    def test_actual_body_and_same_bubble_required(self):
        _,model,hit=fresh._sight(self.src,self.src._field_camera[0],(2304,1440))
        self.assertTrue(fresh._binding(self.p,model,hit))
        for q in (dict(track="other"),dict(bubble=[2,5]),dict(owner_box=None),
                  dict(_actor=dict(self.p["_actor"],clipped=True)),dict(label="heracross")):
            self.assertFalse(fresh._binding(dict(self.p,**q),model,hit))
        self.assertFalse(fresh._binding(self.p,model,dict(hit,mask=np.zeros_like(hit["mask"]))))

    def test_board_changes_and_missing_ground_cannot_establish_ownership(self):
        old=identity._gardevoir(self.src)[0]
        new=identity._gardevoir(self.a)[0]
        prior=identity._sites(self.src,[old])
        current=identity._sites(self.a,[new])
        self.assertIsNotNone(fresh._terrain(old,new,prior,current,1.059))
        for dx,dy in ((35,0),(0,40)):
            x,y,r,b=new.box
            moved=replace(new,box=(x+dx,y+dy,r+dx,b+dy))
            self.assertIsNone(fresh._terrain(old,moved,prior,current,1.059))
        self.assertIsNone(fresh._terrain(old,new,None,current,1.059))
        self.assertIsNone(fresh._terrain(old,new,prior,current,1.08))
        plan=identity._rows(self.engine,self.a,"helper",new)
        t=fresh._nearby_berry(self.a,new,plan)
        self.assertIsNotNone(t)
        self.assertIsNone(fresh._nearby_berry(self.a,new,[]))
        with patch.object(self.a,"targets",(t,t)):
            self.assertIsNone(fresh._nearby_berry(self.a,new,plan))

    def test_shifted_landing_and_newly_blocked_row_reject_the_pair(self):
        t, = [item for item in self.b.targets if item.kind=="berry"]
        # Even a motion that leaves the site in range of a grid point cannot
        # corroborate a stationary residual across the two observations.
        shifted = replace(t,point=(t.point[0]+9,t.point[1]))
        modified = tuple(shifted if x is t else x for x in self.b.targets)
        with patch.object(self.b,"targets",modified):
            self.assertIsNone(fresh.verify(self.engine,self.p,self.a,self.b))
        with patch.object(self.b,"sweep_block",np.ones_like(self.b.sweep_block)):
            self.assertIsNone(fresh.verify(self.engine,self.p,self.a,self.b))

    def test_pending_expired_or_intervening_input_must_not_reach_dispatch(self):
        self.engine.pending_sweep=self.p
        with patch.object(self.engine,"_wait_for_sweep",return_value="wait"), \
             patch.object(self.engine,"_sweep",side_effect=AssertionError("illegal action")):
            with patch.dict(self.p,{"tap_started":time.monotonic()-91}):
                self.assertEqual(self.engine._skill_rescan(self.a,self.frames[2],self.b,"replay"),"wait")
            with patch.object(self.engine.io,"input_serial",self.p["skill_serial"]+1):
                self.assertEqual(self.engine._skill_rescan(self.a,self.frames[2],self.b,"replay"),"wait")
