"""Occluded extremities, mixed illumination and a false grass fragment."""
import hashlib
import json
import unittest
import cv2
import numpy as np

from test_fs_v35_environment import ROOT, REAL, field, sv
from test_fs_v35_lighting import Supplemental as _Study
import sleep_partial as partial
import sleep_geometry as geo
import sleep_species as species
import sleep_gallery as gallery


class Boundaries(unittest.TestCase):
    check_non_control=_Study.check_non_control

    @classmethod
    def setUpClass(cls):
        raw=(ROOT/"tests/v35/shading.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()=="a2133f5c5959aa68a0a60e0de28bdf34b5a26a1f77f670220496acdb688a63e0"
        cls.samples={q['index']:q for q in json.loads(raw)['cases']}

    def scene(self,index):
        q=self.samples[index]
        p=field.guard.run_image(REAL/q['path'],data=REAL/'patrol_data')
        raw=p.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),q["key"])
        self.assertEqual(p.stem,q["key"])
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
        self.assertEqual(image.shape[1::-1],geo.NATIVE_SCREEN)
        return cv2.resize(sv.as_canvas(image),geo.WORK,interpolation=cv2.INTER_AREA)

    def test_grass_is_not_a_third_heracross(self):
        image=self.scene(13)
        cases=species.find(image,full=True)
        beetles=[h for h in cases if h["species_id"]=="214"]
        self.assertEqual(len(beetles),2)
        self.assertFalse(any(h["box"][1]<230 for h in beetles))
        self.assertTrue(any(h['species_id']=='254' for h in cases))

    def test_partial_head_not_a_separate_tyrantrum(self):
        im=self.scene(10)
        hits=species.find(im,full=True)
        hit,=[q for q in hits if q["species_id"]=="697"]
        self.check_non_control(hit)
        self.assertEqual(hit['evidence']['shape_constraint'],'same_field_palette')
        self.assertGreater(hit["box"][2]-hit["box"][0],201)
        self.assertGreater(hit["box"][3]-hit["box"][1],201)
        self.assertGreater(hit["evidence"]["silhouette_iou"],.70)
        before=gallery.detect(im,expected_ppu=None,live_only=False)
        head=next(k for k in before if k['species_id']=='697')
        copy=dict(head,species_id=None)
        self.assertIs(gallery._recover_single_light(im,[head,copy],None)[0],head)
        erased=dict(head,mask=np.zeros_like(head["mask"]))
        self.assertIs(gallery._recover_single_light(im,[erased],None)[0],erased)

    def test_creamy_fur_at_task_icon(self):
        im=self.scene(0)
        hit,=[h for h in partial.full_view(im,[]) if h.get("species_id")=="38"]
        self.check_non_control(hit)
        self.assertEqual(hit["evidence"]["shape_constraint"],"cream_edge")
        self.assertGreater(hit["evidence"]["face_palette"],.84)
        x,y,u,v=hit["box"]
        crop=im[y:v,x:u]
        crop[hit["mask"]!=0]=(94,94,94)
        self.assertFalse(any(h.get("species_id")=="38" for h in partial.full_view(im,[])))

    def test_shaded_and_top_clipped_tortoise(self):
        for n in (6,21):
            with self.subTest(n=n):
                hit,=[q for q in gallery.warm_field(self.scene(n),[],None) if q["species_id"]=="389"]
                self.check_non_control(hit)
                self.assertEqual(hit["evidence"]["top_cut"],n==21)
                self.assertGreater(hit['evidence']['local']['shell_rim'],.07)
                self.assertGreaterEqual(hit['evidence']['margin'],.065)

    def test_no_arm_or_eye_from_the_hidden_region(self):
        for n in (2,15,16,20,24):
            with self.subTest(n=n):
                im=self.scene(n)
                hit,=[h for h in species.find(im,full=True)
                      if h["evidence"].get("shape_constraint")=="visible_plate_at_edge"]
                self.check_non_control(hit)
                x,y,u,v=hit["box"]
                self.assertTrue(0<=x<u<=geo.WORK[0] and 0<=y<v<=geo.WORK[1])
                self.assertEqual(hit["mask"].shape,(v-y,u-x))
                self.assertEqual(hit["species_id"],"214")
                self.assertGreater(hit["evidence"]["body_palette"],.84)
                self.assertNotEqual(hit["evidence"]["alternative"],"214")
                self.assertGreater(hit["evidence"]["silhouette_iou"],.72)
                if n==16:
                    self.assertTrue(hit["evidence"]["local"]["side_clipped"])
                    self.assertEqual(u,geo.WORK[0])
                if n==20:
                    self.assertEqual(hit["evidence"]["local"]["eyes"],2)
                erased=im.copy()
                crop=erased[y:v,x:u]
                crop[hit["mask"]>0]=[53,68,81]
                altered=partial.full_view(erased,[])
                self.assertFalse(any(z["species_id"]=="214" and
                                     species._overlap(z["box"],hit["box"])>.4 for z in altered))

    def test_eye_covered_requires_independent_seed_and_red_mouth(self):
        for n in (12,17):
            with self.subTest(n=n):
                im=self.scene(n)
                hit,=[h for h in partial.full_view(im,[])if h["species_id"]=="254"]
                self.check_non_control(hit)
                self.assertEqual(hit["evidence"]["shape_constraint"],"mouth_seed_and_tail")
                for channel in (1,2):
                    erased=im.copy()
                    x,y,u,v=hit['box']
                    region=erased[y:v,x:u]
                    region[partial._band_features(region,"254")[channel]]=[80,80,80]
                    self.assertFalse(any(h["species_id"]=="254" for h in partial.full_view(erased,[])))

    def test_non_camp_unknown_and_sides(self):
        for n in (16,24,26):
            with self.subTest(n=n):
                im=self.scene(n)
                self.assertFalse(any(h['species_id']=='254' for h in partial.full_view(im,[])))
                self.assertFalse(species.describe(sv.View(False,image=im),1.,geo.NATIVE_SCREEN))
        for n in (18,19,21):
            with self.subTest(n=n):
                hit,=[h for h in partial.full_view(self.scene(n),[])if h["species_id"]=="254"]
                self.check_non_control(hit)
                self.assertEqual(hit["evidence"]["shape_constraint"],"crest_eye_and_seed")


del _Study
