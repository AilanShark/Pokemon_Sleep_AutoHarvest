"""Genuine airborne body and ground separation, v34 cycle 521, offline only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import copy
import hashlib
import json
import math
import time
import unittest
import weakref

import numpy as np
from test_fs_v35_observations import ROOT, host, geo, ob, sv, sl
from test_fs_v35_renewal import pixels
import sleep_camera as sc
import sleep_skill_float as air
import sleep_skill_identity as identity
from sleep_field import find_row_owner


class Airborne(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fix=json.loads((ROOT/"tests/v35/mew521.json").read_bytes())
        data=(ROOT/"patrol_data/datasets/pokemon_reference/v35/events/skill_mew_521.json").read_bytes()
        assert hashlib.sha256(data).hexdigest()==fix["ref_sha"]
        event=json.loads(data)
        assert event["target_id"]==fix["track"] and event["distribution_use"] is False
        cls.fix,cls.ev=fix,event
        cls.rv=sv.Vision(ROOT)
        cls.rv._pool.shutdown()
        cls.rv._pool=ThreadPoolExecutor(max_workers=1)
        cls.addClassCleanup(cls.rv._pool.shutdown)
        profile=json.loads((ROOT/"patrol_data/config/devices.json").read_bytes())["profiles"]["mumu-0-fs"]
        profile["game_version"]["name"]=event["game_version"]
        cls.rv.bind_scene_profile(profile)
        c=sc.Camera.__new__(sc.Camera)
        c.target=False
        c.path=Path("offline.json")
        c.data=fix["camera"]
        c.env=c.data["environment"]
        c.base_environment={k:v for k,v in c.env.items()if k!="layout"}
        c._set_reference(pixels(c.data["center"],c.data["sha256"]))
        ob.calibrate_local(c)
        cls.cam=c
        cls.frames,cls.views=[],[]
        for i,k in enumerate(("pre","first","second")):
            item=event["source"][k]
            native=pixels(item["original"],item["sha256"])
            ref=geo.reference_frame(native)
            assert np.array_equal(ref,pixels(item["reference"],item["sha256_reference"]))
            frame=sv.as_canvas(ref)
            v=cls.rv.inspect(frame)
            v._source_mono=100.+i
            v._source_frame=weakref.ref(frame)
            v._field_camera=ob._camera(c,v)
            cls.frames.append(frame)
            cls.views.append(v)
        cls.t,=[q for q in cls.views[0].targets if q.kind=="help"]
        assert list(cls.t.point)==fix["source_point"]
        cls.found=[air._body(v,v._field_camera[0],tuple(event["screen"]),entire=True)for v in cls.views]

    def setUp(self):
        e=sl.Engine.__new__(sl.Engine)
        self.e=e
        self.old,self.a,self.b=self.views
        e.vision=self.rv
        e.registrations={}
        e.camera=self.cam
        e.io=host(ROOT,tuple(self.ev["screen"]))
        e.io.input_serial=self.fix["serial"]
        e.skill_return=False
        e.vision_seconds=0.
        e.cycle_id="replay"
        e.observations=ob.Observations(e.io)
        e.observations.bind(self.old,self.old,self.t,self.fix["track"],self.cam)
        actor=e.observations.bound_actor(self.old,self.fix["track"])
        e.pending_sweep=self.p=dict(view=self.old,track=self.fix["track"],label=self.t.label,
            point=list(self.t.point),bubble=list(self.t.bubble),owner_box=self.t.owner_box,_actor=actor,
            source=self.ev["source"]["pre"]["reference"],tap_ack=self.ev["tap_ack"],
            skill_proof=self.ev["source"]["caption"]["reference"],skill=True,skill_only=True,
            skill_serial=self.fix["serial"],declared_skill="夢幻",tap_started=time.monotonic(),at=time.monotonic())

    def test_reidentify_then_retain_strict_live_veto(self):
        self.assertIsNone(identity.pair(self.e,self.p,self.a,self.b))
        self.assertGreater(self.b._field_camera[0]/self.old._field_camera[0],1.06)
        data=air.verify(self.e,self.p,self.a,self.b)
        self.assertIsNotNone(data)
        proof=data["proof"]
        self.assertEqual(proof[0]["plan"],proof[1]["plan"])
        self.assertEqual(proof[0]["body"],list(self.found[1][0].core))
        self.assertNotEqual(tuple(self.t.point),data["point"])
        self.assertTrue(all(p["neighbourhood"]["neighbours"]>=8 for p in proof))
        for p in proof:
            self.assertLess(data["pose"].box[3],p["ground_work"][1])
            self.assertTrue(all(geo.in_safe_zone_native(geo.to_native(pt))
                and not geo.in_hud_native(geo.to_native(pt),margin=12) for pt in p["plan"]))
        p=dict(self.p,owner_checks=proof,skill_model=data["pose"])
        self.assertTrue(identity.verify_live(self.rv,self.b,p,data["point"],data["box"]))
        # The earlier observation fails today's dispatch threshold. It must
        # remain ineligible even after a successful two-frame identification.
        self.assertIsNone(identity.verify_live(self.rv,self.a,p,data["point"],data["box"]))
        self.assertIsNone(identity.local_actor(self.rv,self.a,p,data["point"],data["box"]))
        self.assertFalse(find_row_owner(self.a,self.b,data["box"],data["point"]))
        recovery=self.ev["registrations_from_pre_collection"]
        self.assertTrue(all(recovery[n]["projected_site"][1]>geo.BOTTOM_BAR_TOP for n in ("first","second")))
        self.assertLess(math.dist(recovery["cleared_edge"]["projected_site"],
                                  self.ev["objects"][0]["reference_xy"]),3.)

    def test_missing_floor_foreign_anchor_and_false_caption(self):
        model,hit=self.found[0]
        self.assertTrue(air._source(self.p,model,hit))
        for key,value in (("track","other"),("point",list(hit["ground"])),("bubble",None)):
            self.assertFalse(air._source(dict(self.p,**{key:value}),model,hit))
        with patch.object(air.species,"find",return_value=[dict(hit,ground=None)]):
            self.assertIsNone(air._body(self.old,1.059,(2304,1440),entire=True))
        with patch.object(air.species,"find",return_value=[hit,hit]):
            self.assertIsNone(air._body(self.old,1.059,(2304,1440),entire=True))
        self.assertIsNone(air._body(self.old,1.059,(1920,1080),entire=True))
        for key,value in (("declared_skill","沙奈朵"),("skill_proof",None),("tap_ack",None),
                          ("skill",False),("redo_count",1),("partial_sent",1),("skill_serial",3),
                          ("full_bag_failure",True),("unverified_delivery",True)):
            self.assertIsNone(air.verify(self.e,dict(self.p,**{key:value}),self.a,self.b))

    def test_independent_detections_are_bounded_and_do_not_grant_input(self):
        u,v=self.found[1:]
        self.assertIsNotNone(air._floating_pair(u,v))
        self.assertIsNone(air._floating_pair(u,(v[0],dict(v[1],ground=(55,66)))))
        self.assertIsNone(air._floating_pair(self.found[0],v))
        self.assertIsNone(air.verify(self.e,self.p,self.a,self.a))
        with patch.object(self.e.io,"manual_wait",True):
            self.assertIsNone(air.verify(self.e,self.p,self.a,self.b))
        with patch.object(self.e.io,"owns_input",False):
            self.assertIsNone(air.verify(self.e,self.p,self.a,self.b))

    def test_conflicting_static_neighbourhood_vetoes_all_rows(self):
        with patch.object(identity,"_neighbours",return_value=None):
            self.assertIsNone(air.verify(self.e,self.p,self.a,self.b))

    def test_engine_requires_ack_and_clock_checks_even_if_the_pair_matches(self):
        e=self.e
        e.io.evidence=lambda f,key:self.ev["source"]["first" if f is self.frames[1] else "second"]["reference"]
        e._state=lambda:(dict(status="ACTIVE",run_id=e.cycle_id),dict(pending_sweep=e._sweep_record(self.p),sweeps=[]),{})
        e._sweep_blocked=True
        with patch.object(e,"_sweep",return_value="offline") as check:
            msg=e._skill_rescan(self.a,self.frames[2],self.b,"offline test")
            self.assertIn("offline",msg)
            check.assert_called_once()
            self.assertEqual(self.p["owner_checks"][0]["verification"],"floating_body")
            self.assertEqual(len(self.p["owner_checks"][1]["plan"]),10)
