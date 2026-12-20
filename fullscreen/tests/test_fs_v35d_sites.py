"""Actual camera frames, no device. Keep masked sites separate from sale evidence."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from test_fs_v35_environment import ROOT, sl, sv
from test_fs_v35d_rows import engine, vision
from test_fs_v35d_rank import load_image
import sleep_oil_site as oil
import sleep_partial as partial
import sleep_species as species

PINS=ROOT/'tests/v35/sites526.json'
assert hashlib.sha256(PINS.read_bytes()).hexdigest()=='8e1125210c833943a33f891216455f914102ab36cab63363b3200300d0568f7b'
assert all(Path(m.__file__).parent==ROOT/'tools' for m in (sl,sv,oil,partial,species))
DATA=json.loads(PINS.read_bytes())


class Band(unittest.TestCase):
    def test_exposed_belly_never_confirmed_as_ninetales(self):
        for i,s in enumerate(DATA["belly"]):
            with self.subTest(image=i):
                im=cv2.resize(load_image(s),sv.WORK,interpolation=cv2.INTER_AREA)
                ppu=s["zoom"]*sv.WORK[1]/36 if s["zoom"] else None
                self.assertFalse(any(h["species_id"]=="38" for h in partial.full_view(im,[],ppu)))
                if i in (0,2,5,9):
                    hits=species.find(im,ppu,full=True)
                    self.assertNotIn("38",[h["species_id"]for h in hits])
                    self.assertIn("214",[h["species_id"]for h in hits])

    def test_cream_positive_and_partial_proposal(self):
        c=next(s for s in DATA["tails"] if s["case"]==0)
        im=cv2.resize(load_image(c),sv.WORK,interpolation=cv2.INTER_AREA)
        top=sv.geo.work_box(sv.geo.HUD_NATIVE[4])[1]-260
        valid=partial._valid(im,top)
        l,t,r,b=sv.geo.work_box(sv.geo.HUD_NATIVE[0])
        valid[t-top:b-top+1,l:r+1]=0
        self.assertTrue(any(partial._band_match(im,valid,top,"38",p)
            for p in partial._tail_peaks(im,valid,top,[],None)))
        hit,=[q for q in partial.full_view(im,[]) if q.get("species_id")=="38"]
        self.assertTrue(hit["evidence"]["display_only"])


class Bottle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v=vision()
        cls.addClassCleanup(cls.v._pool.shutdown)
        cls.a,cls.b=[load_image(DATA["oil"][i]) for i in (4,5)]
        cls.old,cls.fresh=cls.v.inspect(cls.a),cls.v.inspect(cls.b)
        cls.t,cls.u=(next(t for t in v.targets if t.label=="pureoil")for v in (cls.old,cls.fresh))
        cls.delta=cls.v.register(cls.old,cls.fresh)

    def match(self):
        return oil.verify(self.v,self.old,self.fresh,self.t,self.delta)

    def test_original_points_and_no_global_distance_change(self):
        self.assertEqual(self.delta,(0,0))
        self.assertEqual([list(p.point)for p in (self.t,self.u)],[DATA["oil"][j]["point"]for j in (4,5)])
        self.assertEqual(abs(self.t.point[1]-self.u.point[1]),53)
        self.assertIsNone(sl.matching(self.t,self.fresh.targets))
        self.assertIsNone(engine(self.v)._same_harvest(self.t,self.old,self.fresh))
        self.assertIs(self.match(),self.u)
        self.assertIs(oil.verify(self.v,self.fresh,self.old,self.u,self.delta),self.t)
        self.assertIsNone(oil.verify(self.v,self.old,self.fresh,self.t,(0,3)))
        self.assertIsNone(oil.verify(self.v,self.old,self.fresh,self.t,None))

    def test_a_different_bottle_mask_or_owner_prevents_binding(self):
        for key,value in (("targets",(self.u,self.u)),("_historical_view",True),("illumination",(True,)),
                ("_verified_by",object()),("scene_key","taupe_hollow"),("top_overlay",True),
                ("stage_timing",{"fast_preflight":True}),("_oil_inspection",None),
                ("observed_drops",(self.u.__class__("ingredient","pureoil",self.t.point),))):
            with self.subTest(flag=key),patch.object(self.fresh,key,value,create=True):
                self.assertIsNone(self.match())
        metadata=list(self.fresh._preflight_static)
        metadata[5]=np.full_like(metadata[5],255)
        with patch.object(self.fresh,"_preflight_static",tuple(metadata)):
            self.assertIsNone(self.match())
        with patch.object(self.fresh,"image",self.old.image):
            self.assertIsNone(self.match())
        data=self.fresh._oil_inspection
        with patch.object(self.fresh,"_oil_inspection",(data[0],data[1]*2)):
            self.assertIsNone(self.match())

    def test_relocation_remains_under_intent_and_attempt_checks(self):
        e=engine(self.v)
        e.alternate_touch=False
        e.planned_target=self.t
        e.harvest_observation=self.a,self.old,self.t,"before","track"
        e.io.evidence=lambda frame,label:"current"
        state={"intent":{"track":"track","status":"PLANNED"},
            "tracks":[{"id":"track","attempts":1,"state":"PENDING"}],"position":[0,0]}
        @contextmanager
        def write():
            yield {},state,{},{}
        e._update=write
        e._cache_source_view=lambda *a:None
        e._track=lambda *a:{"id":"other","state":"UNKNOWN","attempts":2}
        with patch.object(self.v,"inspect",return_value=self.fresh):
            with self.assertRaisesRegex(sl.FrameChanged,"嘗試額度"):
                e.before_harvest(self.a,self.b)
            self.assertNotIn('point',state["intent"])
            e._track=lambda *a:None
            self.assertEqual(e.before_harvest(self.a,self.b),self.u.point)
        self.assertTrue(e.last_preflight_timing["pureoil_box_recheck"])
        self.assertEqual(e.harvest_observation[2:],(self.u,"current","track"))
        self.assertEqual(state["intent"]["point"],list(self.u.point))
        self.assertEqual(state["tracks"][0]["attempts"],1)
        self.assertEqual(state["intent"]["status"],"PLANNED")
        self.assertEqual(e.io.input_serial,199)

    def test_repeat_inspection_and_missing_detection_supply_no_relocation(self):
        self.v.inspect(self.b)
        back=self.v.inspect(self.b)
        self.assertIsNone(oil.verify(self.v,self.old,back,self.t,self.delta))
        absent=self.v.inspect(load_image(DATA["oil"][-1]))
        self.assertIsNone(oil.verify(self.v,self.old,absent,self.t,self.delta))
