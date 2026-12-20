"""v34 cycle 518, unseen at the first build. Body fragments are visual evidence only."""
from pathlib import Path
import hashlib
import unittest

import cv2
import numpy as np
from test_fs_v35_observations import ROOT, ob, sp, sv, geo, drop, ref
import sleep_fragments as fragments

SHOTS = Path("2026-12-15/cmd-230057-529746b1/screenshots")
DIGEST = {
    0: "fc6579e8186df88064faf7a08055c82ce71006150bcd9a7141184514c2df296f",
    2: "8d2257a7ed41122152fbb1e8ed915a0340c468bcec8b6ab954a8071d660b4eb9",
    3: "148c8d479c7dc7224c151c650269bf825e50ab5bd1fdcd329f81e95660a8cf5b",
    12: "7c55f47fc4af9e33cbc34e84e3e038e5971643f59b8ea9314d9d2f488f53f4ec",
    13: "152b8ac95c40fc7865282b2e648629423291f07bb0010e9137fc6af46d0975c8",
    14: "478620a43539ca32abc644bfaed1616c4361b04452342105c49f87cdbab164df",
    17: "a4c2deff64a2e6c59e4e45ce55c23781af5810826753361882c3c77613b9263f",
    18: "9b8c859c80c5f91d667af0594263f37b01cd323a02249a5ab0e8d4ee8936419d",
    20: "f029f736342fb11ca62a5236150e0022254eb7934b0cd9bbc495690f022d6ef2",
    22: "f64ed0f3a091acf21abf3d1f8a39a55e87b5e2a0b59ae2207ba9d0e80f616535",
    23: "f232ed61fff7b82537469571ede782a5bcc0db9dfc53492428b9faa115013005",
}


def photo(i):
    base = ROOT.parents[1] if ROOT.parent.name=="backup" else ROOT
    name = DIGEST[i]+".png"
    path = next(x for d in ("patrol_data/runs","PMSleep_runs_archive","patrol_data/runs_archive")
                if (x:=base/d/SHOTS/name).is_file())
    assert path.resolve()==path
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==DIGEST[i]
    frame=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
    assert frame.shape[1::-1]==geo.NATIVE_SCREEN
    return cv2.resize(sv.as_canvas(frame),geo.WORK,interpolation=cv2.INTER_AREA)


class Fragments(unittest.TestCase):
    def actor(self,i,sid):
        image=photo(i)
        ppu=(1.124 if i<14 else 1.)*geo.WORK[1]/36
        actors=sp.find(image,ppu,full=True)
        rows=[q for q in actors if q["species_id"]==sid]
        self.assertEqual(len(rows),1)
        hit=rows[0]
        self.assertTrue(hit["evidence"]["partial_hud"])
        self.assertIsNone(hit['form_id'])
        self.assertIsNone(hit['variant'])
        self.assertEqual(hit['mask_status'],'visible_core_only')
        return hit

    def test_visible_gown_below_rank_is_separate(self):
        for i in (2,3,12,13):
            with self.subTest(i=i):
                h=self.actor(i,'282')
                self.assertGreater(h["box"][1],geo.work_box(geo.HUD_NATIVE[3])[3])
                self.assertEqual(h["evidence"]["shape_constraint"],"gown_below_rank")
                self.assertGreater(h["evidence"]["silhouette_iou"],.78)

    def test_floating_core_and_ground_never_merged(self):
        for i in (20,22):
            with self.subTest(i=i):
                h=self.actor(i,'151')
                self.assertGreater(h['ground'][1],h['box'][3])
                self.assertFalse(sp._contains(h,h["ground"]))
                self.assertTrue(sp._contains(h,h["point"]))

    def test_pale_claw_does_not_extend_the_tail(self):
        a=self.actor(17,'151')
        self.assertEqual(a["evidence"]["shape_constraint"],"detached_pink")
        self.assertGreater(a["box"][0],1220)
        self.assertLess(a["box"][2]-a["box"][0],102)
        self.assertFalse(sp._measurement(a,1.,(2304,1440))["geometry_verified"])

    def test_badge_is_excluded_from_shell(self):
        a=self.actor(18,'213')
        self.assertEqual(a["evidence"]["shape_constraint"],"shell_above_controls")
        x,y,u,v=a["box"]
        mask=np.zeros(geo.WORK[::-1],dtype=np.uint8)
        mask[y:v,x:u]=a["mask"]
        l,t,r,b=geo.work_box(geo.HUD_NATIVE[4])
        self.assertEqual(cv2.countNonZero(mask[t:b,l:r]),0)
        self.assertFalse(sp._measurement(a,1.,(2304,1440))["geometry_verified"])

    def test_absent_shadow_vetoes_partial_branch(self):
        image=photo(20)
        self.assertTrue(fragments.detect(image,[],None))
        image[232:340,1160:1410]=(118,201,56)
        self.assertFalse(fragments.detect(image,[],None))

    def test_no_additional_match_on_extreme_crops(self):
        for i in (0,14,23):
            with self.subTest(i=i):
                im=photo(i)
                hits=sp.poses.detect(im)
                self.assertEqual(fragments.detect(im,hits,None),[])
        self.assertEqual(fragments.detect(photo(20)[:300],[],None),[])

    def test_neither_a_hint_nor_an_input_on_all_viewports(self):
        hit=self.actor(2,'282')
        for size in ((1920,1200),(2304,1440),(2560,1600),(3840,2400)):
            a=sp._measurement(hit,1.124,size)
            self.assertFalse(a["geometry_verified"])
            self.assertTrue(a["occluded"])
            p=geo.to_virtual(a["core_reference"])
            a["safe_body_virtual"]=list(p)
            self.assertIsNone(ob._hint([a],p))
            self.assertFalse(drop.propose(ref.drop_rules(),a,1.124).points)

    def test_no_second_name_when_already_recognized(self):
        im=photo(20)
        items=fragments.detect(im,[],None)
        self.assertEqual(len(items),1)
        self.assertFalse(fragments.detect(im,items,None))
        self.assertFalse(fragments.detect(im,[],18.))

if __name__=='__main__':
    unittest.main()
