"""v34 #518. Original help ownership and post-skill panels. No device."""
from pathlib import Path
import copy
import hashlib
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest
import numpy as np
import cv2
from test_fs_v35_observations import ROOT,host,ob,sp,sv,sl,geo
import sleep_skill_identity as si
import sleep_texture as texture
import sleep_pose as pose
import sleep_gallery as gallery

RUN=Path("2026-12-15/cmd-200015-e9cf79f6/screenshots")
KEYS=("4fff91ffd7c763797340fb991cc7bd846d9a1d6a2f677c9c6701ab5704625782",
      "09e1bbfd04e9134e1aa7af0f87e5fe2a1d304cfcb32d6fd22b33ad9cee10c740",
      "2b15c26862c24db68dc4d6c102cbc8a9a1909eee2b970b4eac36e657552ead22")
SIZE=(2304,1440)
def screen(k):
    real=ROOT.parents[1] if ROOT.parent.name=="backup" else ROOT
    f=RUN/(KEYS[k]+".png")
    p=next(path for d in ("patrol_data/runs","PMSleep_runs_archive","patrol_data/runs_archive")
           if (path:=real/d/f).is_file())
    assert p.resolve().is_relative_to(real)
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==p.stem
    im=cv2.imdecode(np.frombuffer(b,np.uint8),1)
    assert im.shape[1::-1]==geo.NATIVE_SCREEN
    return cv2.resize(sv.as_canvas(im),geo.WORK,interpolation=cv2.INTER_AREA)


class SkillEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images=[screen(i)for i in range(3)]

    def setUp(self):
        e=sl.Engine.__new__(sl.Engine)
        self.e=e
        e.io=host(ROOT)
        e.observations=self.book=ob.Observations(e.io)
        e.vision=NS(register=None)
        e.vision_seconds=0
        self.t=sv.Target("help","helper",(1970,1971),bubble=(1973,1578),owner_box=(1928,1831,2015,2006))
        def view(i):
            return sv.View(True,targets=(self.t,) if not i else (),image=self.images[i].copy(),
                 scene_key="greengrass_isle",hud_verified=True,scene_status="CAMP_READY",
                 sweep_block=np.ones(geo.WORK[::-1],np.uint8))
        self.v,self.a,self.b=(view(i)for i in range(3))
        self.v._field_camera=(1.0587,"offline")
        self.book.bind(self.v,self.v,self.t,"9fa01374",None)
        self.subject=self.book.bound_actor(self.v,"9fa01374")
        self.p=dict(view=self.v,track="9fa01374",skill=True,label=self.t.label,point=list(self.t.point),
                    bubble=list(self.t.bubble),declared_skill="沙奈朵",_actor=self.subject,owner_box=self.t.owner_box)

    def test_torso_vs_verified_skirt(self):
        self.assertIsNone(self.e._hud_row_side(self.t))
        self.assertEqual(geo.to_native(self.t.owner_box[2:])[1],1651)
        self.assertEqual(self.subject["species_id"],"282")
        box=self.book._lower_outline(self.subject,self.t)
        self.assertTrue(1850<geo.to_native(box[2:])[1]<1880)
        self.assertIsNone(self.book._lower_outline(dict(self.subject,occluded=True),self.t))
        self.assertIsNone(self.book._lower_outline(dict(self.subject,geometry_verified=False),self.t))
        self.assertIsNone(self.book._lower_outline(self.subject,sv.Target("candy","helper",self.t.point)))

    def test_two_matching_full_measurements_then_live_recheck(self):
        # Exercise gating with a simulated second capture. It is not evidence
        # that a drag actually happened or that the game was still.
        old=self.v
        old._field_actors=[self.subject]
        new=copy.copy(old)
        self.assertIsNone(self.book.lower_pair(self.e,old,new,self.t))
        new.image=old.image.copy()
        new.image[400:408,360:375]=60
        new._stationary_ref_id=id(old)
        new.stage_timing={"pixel_stationary":True}
        model=self.book.lower_pair(self.e,old,new,self.t)
        self.assertIsNotNone(model)
        self.assertEqual(model[0]['species_id'],'282')
        self.assertIsNone(self.book.lower_repeat(self.b,self.t,model[0]))
        self.assertEqual(self.t.owner_box,(1928,1831,2015,2006))
        self.assertEqual(self.e._hud_row_side(self.t),None)
        self.assertIsNone(self.e._hud_reframe(old,None,new,{},{"edges":{"down":0},"position":[0,0]},self.t))

    def test_natural_pair_rejects_panel_and_old_pose(self):
        self.assertTrue(si._origin(self.e.vision,self.p))
        self.assertTrue(si.projected_pose_conflict(self.p,self.a,self.b,self.t.point))
        for v in (self.a,self.b):
            self.assertEqual([],si.actors(self.e.vision,v,'gardevoir'))
            hits=sp.find(v.image,34.3)
            ok=next(x for x in hits if x['species_id']=='282')
            info=sp._measurement(ok,1.0587,SIZE)
            self.assertTrue(info['occluded'])
            self.assertFalse(info['geometry_verified'])
        self.assertFalse(si._origin(self.e.vision,dict(self.p,track='other')))
        self.assertFalse(si._origin(self.e.vision,dict(self.p,bubble=None)))
        self.assertFalse(si._origin(self.e.vision,dict(self.p,declared_skill=None)))
        self.assertFalse(si._origin(self.e.vision,dict(self.p,_actor=None)))

    def test_duplicate_actor_and_incomplete_row_are_rejected(self):
        pair=si.actors(self.e.vision,self.v,"gardevoir")
        self.assertEqual(len(pair),1)
        self.assertIsNone(si._rows(self.e,self.v,"helper",pair[0]))
        real=pose.detect(self.v.image)
        with patch.object(pose,"detect",return_value=real+real):
            self.assertEqual(si.actors(self.e.vision,self.v,"gardevoir"),[])
        self.assertFalse(si._origin(self.e.vision,dict(self.p,_actor=dict(self.subject,clipped=True))))


class InteriorEvidence(unittest.TestCase):
    def test_packed_intersections_are_exact_in_both_directions(self):
        _,_,shapes,_,areas=texture.bank()
        for i in range(0,len(shapes),59):
            test=shapes[i]
            expected=np.stack([(shapes&pix).sum(axis=(1,2))for pix in (test,test[:,::-1])])
            np.testing.assert_array_equal(expected,texture._intersections(test,areas))

    def test_terrain_without_matching_foreground_cannot_name_a_species(self):
        # Fixed illumination gradient, leaves and a geometric white panel.
        blank=np.zeros((410,410,3),np.uint8)
        blank[:]=np.array([66,154,79])
        blank[:,:,1]+=np.arange(410,dtype=np.uint16)[:,None].astype(np.uint8)//5
        rng=np.random.default_rng(7)
        for x,y in rng.integers(0,410,(45,2)):
            cv2.ellipse(blank,(int(x),int(y)),(7,15),30,0,360,(64,142,88),-1)
        cv2.rectangle(blank,(155,134),(223,241),(234,235,248),-1)
        self.assertFalse(sp.find(blank,32.4))
        self.assertFalse(sp.find(None))
        self.assertFalse(sp.find(blank[:14]))

class FirstObservation(unittest.TestCase):
    def test_evidence_survives_dispatch_without_restoring_frame_or_ownership(self):
        import tempfile
        from collections import deque
        import sleep_cmd as cmd
        phone=cmd.Phone.__new__(cmd.Phone)
        phone.adapter=NS(actual=SIZE)
        native=np.zeros((SIZE[1],SIZE[0],3),dtype=np.uint8)
        native[500:580,800:1010]=(19,101,218)
        model=geo.reference_frame(native)
        f=object()
        phone.frames=deque([(f,None)])
        phone.natives=deque([(id(f),model)])
        phone.originals=deque([(model,native)])
        phone.input_serial=19
        self.assertIsNone(phone.pin_diagnostic(object()))
        save=phone.pin_diagnostic(f)
        self.assertTrue(callable(save))
        phone.frames.clear()
        phone.originals.clear()
        phone.natives.clear()
        with tempfile.TemporaryDirectory() as temp:
            phone.directory=Path(temp)
            paths=save()
            for path,ref_img in zip(paths,(model,native)):
                raw=Path(path).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(),Path(path).stem)
                np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(raw,np.uint8),1),ref_img)
            self.assertIn("16:10 原圖",(phone.directory/"summary.txt").read_text("utf8"))
        self.assertIsNone(phone.pin_diagnostic(f))
        self.assertIsNone(phone.native_for(f))
        self.assertFalse(phone.frames)
        self.assertEqual(phone.input_serial,19)

    def test_identical_alpha_uses_same_measured_custom_body_on_three_shiny_variants(self):
        rows=gallery._library()[0]
        for tag in ("738","742","743"):
            a,b=[p for p in rows if p['species_id']==tag]
            self.assertNotEqual(a['sha256'],b['sha256'])
            self.assertEqual(a['body_xywh'],b['body_xywh'])
            self.assertEqual(a['silhouette'],b['silhouette'])
            self.assertEqual(a['mask_pixels'],b['mask_pixels'])
