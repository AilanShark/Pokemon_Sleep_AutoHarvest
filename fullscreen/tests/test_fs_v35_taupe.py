"""Archive replay of visibly split helpers. No device or live state."""
import hashlib
import json
from pathlib import Path
import unittest
import cv2
import numpy as np
from test_fs_v35_environment import ROOT, REAL, sv
import sleep_geometry as geo
import sleep_observations as observations
import sleep_partial as partial
import sleep_species as species


class LowerBand(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw=(ROOT/'tests/v35/band.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()=='2f4f6785be88abf431079f3c72b0b415219da4d3524f3ca39b7b53c72df1bcd5'
        cls.cases={q["code"]:q for q in json.loads(raw)["items"]}

    def scene(self, key, size=geo.NATIVE_SCREEN):
        q=self.cases[key]
        path=REAL/q["path"]
        self.assertTrue(path.resolve().is_relative_to((REAL/'PMSleep_runs_archive').resolve()))
        raw=path.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),q["source"])
        self.assertEqual(path.stem,q["source"])
        data=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
        self.assertEqual(data.shape[1::-1],geo.NATIVE_SCREEN)
        if size!=geo.NATIVE_SCREEN:
            data=cv2.resize(data,size,interpolation=cv2.INTER_AREA)
        return cv2.resize(sv.as_canvas(data),geo.WORK,interpolation=cv2.INTER_AREA)

    def added(self, image, ppu=None, previous=()):
        out=partial.full_view(image,list(previous),ppu)
        return [h for h in out if h["evidence"].get("shape_constraint")=="visible_lower_parts"]

    def verify(self, key, hit, image, size):
        expected=self.cases[key]["target"]
        self.assertEqual(hit["species_id"],expected["species_id"])
        self.assertIsNone(hit["form_id"])
        self.assertIsNone(hit["variant"])
        self.assertEqual(hit["status"],"confirmed")
        self.assertEqual(hit["mask_status"],"visible_core_only")
        self.assertGreaterEqual(hit["evidence"]["margin"],.11)
        actor=species._measurement(hit,1.,size)
        self.assertFalse(actor["geometry_verified"])
        self.assertTrue(actor["occluded"])
        self.assertGreater(species._overlap(actor["bbox_reference"],expected["box"]),.86)
        self.assertIsNone(actor["safe_body_virtual"])
        self.assertIsNone(observations._hint([actor],geo.to_virtual(actor["core_reference"])))
        self.assertFalse(observations.Observations._home_body(actor))
        x,y,u,v=hit["box"]
        top=geo.work_box(geo.HUD_NATIVE[4])[1]-260
        visible=partial._valid(image,top)
        l,t,r,b=geo.work_box(geo.HUD_NATIVE[0])
        visible[t-top:b-top+1,l:r+1]=0
        self.assertFalse(np.any(hit["mask"] & (visible[y-top:v-top,x:u]==0)))
        self.assertEqual(cv2.countNonZero(hit["mask"]),actor["contour_work"])
        self.assertLess(actor["contour_work"],(u-x)*(v-y))
        json.dumps(actor,allow_nan=False)

    def test_all_detectors_match_once(self):
        for key,count in [("crown",5),("arm",5),("eyes",4),("seeds",5)]:
            with self.subTest(key=key):
                image=self.scene(key)
                hits=species.find(image,full=True)
                self.assertEqual(len(hits),count)
                hit,=[h for h in hits if h["evidence"].get("shape_constraint")=="visible_lower_parts"]
                self.verify(key,hit,image,geo.NATIVE_SCREEN)
                self.assertEqual("shared_fragment_box" in hit["evidence"],key=="arm")
                self.assertEqual(len(self.added(image,previous=hits)),1)
                self.assertFalse(any(h["evidence"].get("shape_constraint")=="visible_lower_parts"
                                     for h in species.find(image,full=False)))

    def test_real_image_downsampling(self):
        for key in ("crown","arm","eyes","seeds"):
            for size in [(1920,1200),(2304,1440),(2560,1600)]:
                with self.subTest(key=key,size=size):
                    image=self.scene(key,size)
                    hit,=self.added(image)
                    self.verify(key,hit,image,size)

    def test_one_missing_landmark_does_not_name(self):
        for key,xy in [("crown",(698,884,754,924)),("arm",(566,928,635,1006)),
                       ("eyes",(1176,1017,1188,1032)),("seeds",(955,990,980,1018))]:
            with self.subTest(key=key):
                image=self.scene(key)
                self.assertEqual(len(self.added(image)),1)
                x,y,u,v=xy
                image[y:v,x:u]=image[1003,1199] if key=="eyes" else (61,64,63)
                self.assertEqual(self.added(image),[])

    def test_sparse_tips_and_wrong_camera(self):
        for key in ("tip1","tip2"):
            self.assertEqual(self.added(self.scene(key)),[])
        for key,ppu in (("crown",28.2),("eyes",32.4),("arm",32.4),("seeds",32.4)):
            with self.subTest(key=key):
                image=self.scene(key)
                self.assertEqual(len(self.added(image,ppu=ppu)),1)
                self.assertEqual(self.added(image,ppu=60.),[])
                self.assertEqual(self.added(image[:900]),[])
                # The actual three controls are required to define visible support.
                image[912:981,653:698]=0
                self.assertEqual(self.added(image),[])

    def test_disjoint_or_conflicting_actors_never_merge(self):
        image=self.scene("arm")
        hit,=self.added(image)
        original=dict(hit,form_id='standard_female')
        self.assertFalse(partial._single_fragment(original,hit))
        old=dict(hit,mask=hit['mask']*0)
        self.assertFalse(partial._single_fragment(old,hit))
        other=dict(hit,species_id="254",evidence={})
        result=partial.full_view(image,[other])
        self.assertTrue(any(v is other for v in result))
        self.assertFalse(any(v.get("species_id")=="214" for v in result))
        self.assertFalse(any(v["evidence"].get("shape_constraint")=="visible_lower_parts"
                             for v in species.find(image,full=True,roi=(0,0,1866,1166))))
