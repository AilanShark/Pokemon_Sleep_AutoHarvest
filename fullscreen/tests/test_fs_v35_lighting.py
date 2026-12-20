"""Fixed appearance evidence and counterexamples. Offline verified pixels only."""
import json
import hashlib
import unittest
import cv2
import numpy as np

from test_fs_v35_environment import ROOT, REAL, sv
import sleep_gallery as gallery
import sleep_partial as partial
import sleep_geometry as geo
import sleep_species as species
import sleep_reference as library
import sleep_observations as book


class Supplemental(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw=(ROOT/'tests/v35/dusk.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()=='76ebd1159f915d8cda28d9f975b4081e1d12dd6149f9e06656dbdce1beb3429d'
        cls.frames={q['index']:q for q in json.loads(raw)['cases']}

    def scene(self,n,size=geo.NATIVE_SCREEN):
        q=self.frames[n]
        p=REAL/q['path']
        self.assertTrue(p.resolve().is_relative_to((REAL/'PMSleep_runs_archive').resolve()))
        self.assertEqual(p.stem,q['key'])
        raw=p.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),q['key'])
        im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
        if size!=geo.NATIVE_SCREEN:
            im=cv2.resize(im,size,interpolation=cv2.INTER_AREA)
        return cv2.resize(sv.as_canvas(im),geo.WORK,interpolation=cv2.INTER_AREA)

    def check_non_control(self,hit):
        ev=hit['evidence']
        actor=species._measurement(hit,1.,geo.NATIVE_SCREEN)
        json.dumps(actor,allow_nan=False)
        self.assertFalse(actor['geometry_verified'])
        self.assertTrue(ev['shape_constraint'])
        self.assertFalse(book.Observations._home_body(actor))
        self.assertIsNone(book._hint([actor],geo.to_virtual(actor['core_reference'])))
        self.assertIsNone(actor['safe_body_virtual'])
        self.assertIsNone(actor['variant'])
        self.assertIsNone(actor['form_id'])
        self.assertGreater(ev['margin'],.06)
        self.assertNotEqual(actor['species_id'],ev['alternative'])

    def test_locked_order(self):
        pack=library.pack()
        self.assertEqual(pack['textures.json']['order'],library.SHA256['gallery.json'])
        self.assertEqual(len(pack['gallery.json']['rows']),len(pack['textures.json']['items']))
        extra=pack['gallery.json']['edge_evidence']
        self.assertEqual({q['stance']for q in extra['heads']},{'front','side'})
        for view in extra['heads']:
            self.assertEqual(view['source'],hashlib.sha256((REAL/view['path']).read_bytes()).hexdigest())
            self.assertIn(view["source"],{k["sha256"]for k in pack['gallery.json']['pose_evidence']
                                           if k["species_id"]=="254"})
        self.assertEqual(extra['dusk']['source'],self.frames[21]["key"])

    def test_warm_gate(self):
        for i in (21,22,23,38):
            with self.subTest(i=i):
                im=self.scene(i)
                found=gallery.warm_field(im,[],None)
                self.assertEqual(sorted(x['species_id']for x in found),['389','697'])
                self.assertEqual(gallery.warm_field(im,found,None),[])
                for hit in found:
                    self.check_non_control(hit)
                    self.assertEqual(hit['evidence']['shape_constraint'],'warm_colour_groups')
                    self.assertGreaterEqual(hit['evidence']['body_palette'],.87)
                    x,y,u,v=hit["box"]
                    mask=hit['mask']
                    for rect in geo.HUD_NATIVE:
                        l,t,r,b=geo.work_box(rect)
                        region=mask[max(0,t-y):max(0,b+1-y),max(0,l-x):max(0,r+1-x)]
                        self.assertFalse(region.any())

    def test_colour_without_structure(self):
        example=self.scene(21)
        for sid in ("389","697"):
            box=next(q['box']for q in self.frames[21]['targets'] if q['species_id']==sid)
            x,y,r,b=geo.work_box(box)
            altered=example.copy()
            altered[y:b,x:r]=[67,172,1] if sid=="389" else [88,93,174]
            self.assertFalse(any(h['species_id']==sid for h in gallery.warm_field(altered,[],None)))

    def test_eye_crest_seed(self):
        for n in (32,35):
            with self.subTest(n=n):
                im=self.scene(n)
                hits=partial.full_view(im,[])
                target,=[q for q in hits if q['evidence'].get('shape_constraint')=='crest_eye_and_seed']
                self.check_non_control(target)
                self.assertTrue(target['evidence']['partial_hud'])
                self.assertGreater(target['evidence']['local']['face_overlap'],.77)
                self.assertEqual(target["species_id"],"254")
                self.assertEqual(len([h for h in partial.full_view(im,[target]) if h['species_id']=="254"]),1)
                for kind in (1,2):
                    erased=im.copy()
                    mask=partial._band_features(erased[893:],"254")[kind]
                    erased[893:][mask]=(59,63,81)
                    self.assertFalse(any(h['species_id']=="254" for h in partial.full_view(erased,[])))

    def test_eyes_and_controls(self):
        im=self.scene(33)
        hit,=[h for h in partial.full_view(im,[]) if h['species_id']=='214']
        self.check_non_control(hit)
        self.assertGreater(hit['evidence']['local']['open_eyes'],.10)
        self.assertGreater(hit['box'][1],geo.work_box(geo.HUD_NATIVE[5])[3])
        im[988:1003,1101:1117]=im[1011,1121]
        self.assertFalse(any(h['species_id']=='214' for h in partial.full_view(im,[])))

    def test_split_torso(self):
        for i in (28,38):
            with self.subTest(i=i):
                im=self.scene(i)
                hit,=[h for h in partial.full_view(im,[]) if h['species_id']=='254']
                self.check_non_control(hit)
                self.assertGreater(hit['evidence']['local']['chest'],.017)
                self.assertEqual(hit['mask_status'],'visible_core_only')
                x,y,u,v=hit['box']
                patch=im[y:v,x:u]
                _,_,red=partial._band_features(patch,"254")
                patch[red]=(57,66,94)
                self.assertFalse(any(h['species_id']=='254' for h in partial.full_view(im,[])))
