"""Partial and turned helpers. Real screenshots with negative controls."""
import json
import unittest

import cv2
import numpy as np

import sleep_drop_model as model
import sleep_fragments as fragments
import sleep_geometry as geo
import sleep_observations as obs
import sleep_partial as partial
import sleep_reference as library
import sleep_species as sp
from test_fs_v35_environment import ROOT, REAL, field, sv


class TurnedHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = (ROOT/"tests/v35/turns521.json").read_bytes()
        assert field.guard.digest(raw)=="1b4bfeea5174adacff3cc6fb6dab987b0756eadfa2e573ad796dbbae8f69308d"
        cls.sources = {(q["sequence"],q["index"]):q for q in json.loads(raw)["items"]}

    def view(self, seq, i):
        record = self.sources[seq,i]
        p = field.guard.run_image(REAL/record["path"],data=REAL/"patrol_data")
        raw = p.read_bytes()
        self.assertEqual(p.stem,record["source"])
        self.assertEqual(field.guard.digest(raw),p.stem)
        im = cv2.imdecode(np.frombuffer(raw,np.uint8),1)
        self.assertEqual(im.shape[1::-1],(2304,1440))
        return cv2.resize(sv.as_canvas(im),geo.WORK,interpolation=cv2.INTER_AREA)

    def verify(self, hit, sid, name):
        actor = sp._measurement(hit,1.286,(2304,1440))
        self.assertEqual((actor["species_id"],actor["name_zh_tw"]),(sid,name))
        self.assertIsNone(actor["variant"])
        self.assertIsNone(actor["form_id"])
        self.assertEqual(actor["mask_status"],"visible_core_only")
        self.assertTrue(actor["occluded"])
        self.assertFalse(actor["geometry_verified"])
        self.assertFalse(obs.Observations._home_body(actor))
        self.assertFalse(model.propose(library.drop_rules(),actor,1.286).points)
        self.assertIsNone(obs._hint([actor],geo.to_virtual(actor["core_reference"])))
        self.assertIsNone(actor["safe_body_virtual"])
        json.dumps(actor,allow_nan=False,default=obs._native)

    def test_moving_arms_are_separate_from_grass_and_fabric(self):
        for seq,n in [("vertical",13),("vertical",16),("vertical",17),
                      ("appearance",2),("appearance",3)]:
            with self.subTest(sequence=seq,frame=n):
                im = self.view(seq,n)
                previous = im.copy()
                for scale in (None,1.286*geo.WORK[1]/36):
                    hits = partial._tall_gown(im,[],scale)
                    self.assertEqual(len(hits),1)
                    hit = hits[0]
                    self.verify(hit,"282","沙奈朵")
                    self.assertEqual(hit["evidence"]["shape_constraint"],"upper_chest_and_hem")
                    self.assertIsNone(hit["evidence"]["face_palette"])
                    self.assertEqual(partial._tall_gown(im,hits,scale),[])
                self.assertTrue(np.array_equal(previous,im))

    def test_gown_requires_chest_two_arms_and_consistent_scale(self):
        for n in [2,4,6]:
            self.assertEqual(partial._tall_gown(self.view("vertical",n),[],None),[])
        im = self.view("vertical",13)
        hit, = partial._tall_gown(im,[],None)
        self.assertEqual(partial._tall_gown(im,[],10.),[])
        x,y,u,v = hit["box"]
        for erased in ("left","right","chest","hem"):
            a = im.copy()
            cut = a[y:v,x:u]
            h,w = cut.shape[:2]
            if erased in ("left","right"):
                arm = partial._arm_pair(partial._parts(cut)["282"][0])
                self.assertIsNotNone(arm)
                side = np.arange(w)<w//2 if erased=="left" else np.arange(w)>w//2
                cut[(arm!=0)&side[None,:]] = (63,186,52)
            elif erased=="chest":
                cut[:round(.16*h),round(.35*w):round(.65*w)] = (63,186,52)
            else:
                cut[round(.74*h):] = (63,186,52)
            self.assertEqual(partial._tall_gown(a,[],None),[],erased)

    def test_hover_two_eyes_feet_and_shadow_never_grant_geometry(self):
        for seq,n in [("vertical",6)]+[("appearance",i) for i in (4,5,6,7,8,10)]:
            with self.subTest(sequence=seq,frame=n):
                im = self.view(seq,n)
                previous = im.copy()
                for scale in (None,1.286*geo.WORK[1]/36):
                    hits = [a for a in fragments.detect(im,[],scale)
                            if a["evidence"]["shape_constraint"]=="hovering_face_feet_ground"]
                    self.assertEqual(len(hits),1)
                    hit = hits[0]
                    self.verify(hit,"151","夢幻")
                    self.assertLess(hit["box"][3],hit["ground"][1])
                    self.assertEqual(hit["evidence"]["local"]["eyes"],2)
                    self.assertFalse(any(a["species_id"]=="151" for a in fragments.detect(im,hits,scale)))
                self.assertTrue(np.array_equal(previous,im))

    def test_hover_rejects_missing_ground_face_or_feet_and_hud(self):
        im = self.view("vertical",6)
        hit, = [q for q in fragments.detect(im,[],None)
                if q["evidence"]["shape_constraint"]=="hovering_face_feet_ground"]
        box = hit["box"]
        x,y,r,b = box
        self.assertIsNone(fragments._narrow_hover(im,box,9.))
        for erased in ("shadow","face","feet","control"):
            a = im.copy()
            rect = box
            if erased=="shadow":
                a[b:b+125,x-90:r+90] = (64,178,65)
            elif erased=="face":
                face = a[y:y+round(.51*(b-y)),x:r]
                face[face[:,:,1]<165] = (229,214,252)
            elif erased=="feet":
                a[b-round(.23*(b-y)):b,x:r] = (64,178,65)
            else:
                left,top,right,bottom = geo.work_box(geo.HUD_NATIVE[-1])
                offset = top-b+18
                a = np.roll(im,offset,axis=0)
                rect = (x,y+offset,r,b+offset)
            self.assertIsNone(fragments._narrow_hover(a,rect,None),erased)

    def test_full_field_never_duplicates_a_previously_matched_actor(self):
        for n in (6,13,16,17):
            im = self.view("vertical",n)
            hits = sp.find(im,None,full=True)
            expected = ["151"] if n==6 else ["151","282"]
            self.assertEqual(sorted(u["species_id"] for u in hits),expected)
            self.assertEqual(len({q["box"] for q in hits}),len(expected))
