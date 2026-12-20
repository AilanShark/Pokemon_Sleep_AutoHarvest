"""Moving Sceptile on grass, evidence removal, and display-only separation."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import cv2
import numpy as np

from test_fs_v35_neighbors import frame, sv
import sleep_geometry as geo
import sleep_observations as book
import sleep_sceptile as sc
import sleep_species as sp
import sleep_skill_group as group
import sleep_skill_float as floating


class LeafTail(unittest.TestCase):
    def test_visible_side_body_is_never_an_authority(self):
        for i in (2,7,12):
            im = frame(i)
            ordinary = sp.find(im, full=True, display_extras=False)
            extra, = sc.supplemental(im, ordinary, None)
            self.assertIn(extra["box"][0], range(300,1400))
            self.assertTrue(sp._contains(extra, extra["point"]))
            q = sp._measurement(extra, 1., (2304,1440))
            self.assertEqual(q["name_zh_tw"], "蜥蜴王")
            self.assertEqual(q["status"], "confirmed")
            self.assertIsNone(q["form_id"])
            self.assertIsNone(q["variant"])
            self.assertEqual(q["pose"], "side")
            self.assertTrue(q["evidence"]["display_only"])
            self.assertEqual(q["evidence"]["shape_constraint"], "seed_row_and_tail")
            self.assertTrue(q["evidence"]["local"]["eye_above_mouth"])
            self.assertGreaterEqual(q["evidence"]["local"]["seeds"], 3)
            self.assertEqual(q["mask_status"], "visible_core_only")
            self.assertFalse(q["geometry_verified"])
            self.assertIsNone(q["safe_body_virtual"])
            self.assertIsNone(q["bubble_owner"])
            self.assertFalse(book.Observations._home_body(q))
            self.assertIsNone(book._hint([q], geo.to_virtual(q["core_reference"])))
            self.assertEqual(sc.supplemental(im, ordinary + [extra], None), [])
            self.assertEqual(sc.supplemental(im, ordinary + [dict(extra,species_id="253")], None), [])

    def test_front_needs_belt_and_seeds(self):
        im=frame(0)
        old=sp.find(im,full=True,display_extras=False)
        q,=sc.supplemental(im,old,None)
        self.assertEqual(q["evidence"]["pose"], "front")
        self.assertGreater(q["evidence"]["local"]["belt"], .013)
        self.assertFalse(q["evidence"]["local"]["eye_above_mouth"])
        l,t,r,b=q["box"]
        patch=im[t:b,l:r].copy()
        row=sc.gallery._library()[2]["254"]
        gain=np.array(q["evidence"]["gain_bgr"],dtype=np.float32)
        self.assertIsNotNone(sc._evidence(patch,q["mask"],row,gain))
        pal=sc.gallery._palette(row,gain,True)
        for channel in (5,4,1):
            altered=patch.copy()
            altered[sc.gallery._range(patch,pal[channel],10)>0]=(160,160,160)
            self.assertIsNone(sc._evidence(altered,q["mask"],row,gain))

    def test_four_viewports_keep_two_visible_individuals(self):
        for size in ((1920,1200),(2304,1440),(2560,1600),geo.NATIVE_SCREEN):
            im=frame(7,size)
            for ppu in (None,geo.WORK[1]/36):
                hits=sc.supplemental(im,[],ppu)
                self.assertEqual(len(hits),2,(size,ppu))
                left,right=sorted(hits,key=lambda q:q["point"])
                self.assertLess(left["box"][2],right["box"][0])
                self.assertLess(abs(left["point"][0]-538),12)
                for h in hits:
                    x,y,r,b=h["box"]
                    self.assertEqual(h["mask"].shape,(b-y,r-x))
                    layer=np.zeros(im.shape[:2],np.uint8)
                    layer[y:b,x:r]=h["mask"]
                    for rect in geo.HUD_NATIVE:
                        x0,y0,x1,y1=geo.work_box(rect)
                        self.assertFalse(cv2.countNonZero(layer[y0:y1+1,x0:x1+1]))

    def test_occlude_eye_mouth_seed_row_or_tail(self):
        im=frame(7)
        for x,y,r,b in [(506,489,532,509),(498,501,539,520),
                        (537,490,672,631),(627,526,764,686)]:
            q=im.copy()
            q[y:b,x:r]=(160,160,160)
            other,=sc.supplemental(q,[],None)
            self.assertGreater(other["point"][0],1100)
        self.assertEqual(sc.supplemental(im,[],48.),[])
        self.assertEqual(sc.supplemental(im[:-1],[],None),[])
        self.assertEqual(sc.supplemental(np.full_like(im,[128,209,130]),[],None),[])

    def test_two_ids_and_no_new_action(self):
        v=sv.View(True,image=frame(7),hud_verified=True,scene_key="greengrass_isle",
                  scene_status="CAMP_READY")
        journal=book.Observations(NS(adapter=NS(actual=(2304,1440))))
        initial=repr(v.targets)
        with patch.object(journal,"_record"):
            journal.field(v,None,"test")
        pair=[a for a in v._field_actors if a["species_id"]=="254"]
        self.assertEqual(len(pair),2)
        self.assertEqual(len({a["target_id"] for a in pair}),2)
        self.assertTrue(all(a["display_name"].startswith("蜥蜴王") for a in pair))
        self.assertTrue(all(a["bubble_owner"] is None for a in pair))
        self.assertEqual(initial,repr(v.targets))
        self.assertIsNone(journal.bound)

    def test_no_extra_detection_for_skills_or_local_identity(self):
        im=frame(7)
        v=NS(image=im)
        with patch.object(sc,"supplemental",side_effect=AssertionError("display-only path")):
            sp.find(im,full=False)
            sp.find(im,full=True,roi=(335,350,865,780))
            group._sight(v,1.,geo.NATIVE_SCREEN)
            floating._body(v,1.,geo.NATIVE_SCREEN,entire=True)
