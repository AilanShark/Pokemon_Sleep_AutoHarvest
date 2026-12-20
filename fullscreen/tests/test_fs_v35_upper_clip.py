"""Upper edge Shuckle shells are evidence of presence only."""
import json
import unittest
import numpy as np
import cv2
import sleep_partial as partial
import sleep_species as sp
import sleep_geometry as geo
from test_fs_v35_environment import ROOT, REAL, sv, field


class UpperClipping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data=json.loads((ROOT/"tests/v35/partial521.json").read_bytes())
        cls.photos=[]
        for name in data["files"]:
            p=field.guard.run_image(REAL/data["directory"]/name,data=REAL/"patrol_data")
            raw=p.read_bytes()
            assert field.guard.digest(raw)==p.stem
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            cls.photos.append(cv2.resize(sv.as_canvas(image),geo.WORK,interpolation=cv2.INTER_AREA))

    def test_six_edge_silhouettes_exclude_bubble_and_supply_no_geometry(self):
        for img in self.photos:
            old=img.copy()
            for ppu in (None,1.286*geo.WORK[1]/36):
                hits=partial._clipped_shell(img,[],ppu)
                self.assertEqual(len(hits),1)
                row=sp._measurement(hits[0],1.286,(2304,1440))
                self.assertEqual((row["species_id"],row["form_id"],row["variant"]),("213",None,None))
                self.assertEqual(row["name_zh_tw"],"壺壺")
                self.assertTrue(row["clipped"] and row["occluded"])
                self.assertFalse(row["geometry_verified"])
                self.assertIsNone(row["evidence"]["face_palette"])
                l,t,r,b=hits[0]["box"]
                self.assertTrue(0<=l<r<geo.WORK[0] and 0<=t<=1 and 26<b<108)
                self.assertFalse(((hits[0]["mask"]!=0)&(img[t:b,l:r].min(axis=2)>235)).any())
            self.assertTrue(np.array_equal(old,img))

    def test_red_effect_yellow_badge_and_single_socket_not_enough(self):
        original=self.photos[0]
        for i in range(3):
            erased=original.copy()
            erased[partial._parts(original)["213"][i]]=(53,149,66)
            self.assertEqual(partial._clipped_shell(erased,[],None),[])
        self.assertEqual(partial._clipped_shell(original,[],9.),[])
        self.assertEqual(partial._clipped_shell(original,[dict(box=(1290,0,1460,81))],None),[])
        floating=np.roll(original,24,axis=0)
        self.assertEqual(partial._clipped_shell(floating,[],None),[])

    def test_edge_review_never_authorizes_taps_or_crosses_the_ui(self):
        from sleep_observations import _hint
        import sleep_drop_model as model
        import sleep_reference as library
        for name,sid,branch in (
            ("2026-12-15/cmd-230057-529746b1/screenshots/91077ceebde4bfe17cb1f5a0b00d78e06488ebeb04583c1a1ad3e1a4207ca131.png","151","lower_visible_face"),
            ("2026-12-16/cmd-014552-39e8fcc8/screenshots/bf77def1a228865bc50dea8180f92df086a3bb59905cdd746234494a0f894f10.png","213","clipped_upper_shell"),
            ("2026-12-16/cmd-014552-39e8fcc8/screenshots/c1d5501d9b8f43174bf633eade01c60def2962f1c26df2b2ce08f54a6c9439af.png","282","upper_hem")):
            path=field.guard.run_image(REAL/"patrol_data/runs"/name,data=REAL/"patrol_data")
            raw=path.read_bytes()
            self.assertEqual(field.guard.digest(raw),path.stem)
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            im=cv2.resize(sv.as_canvas(image),geo.WORK,interpolation=cv2.INTER_AREA)
            hits=partial._edge_diagnostics(im,[],None)
            self.assertEqual(len(hits),1,name)
            hit=hits[0]
            actor=sp._measurement(hit,1.15,(2304,1440))
            self.assertEqual(actor["species_id"],sid)
            self.assertEqual(hit["evidence"]["shape_constraint"],branch)
            self.assertIsNone(actor["variant"])
            self.assertIsNone(actor["form_id"])
            self.assertFalse(actor["geometry_verified"])
            self.assertFalse(model.propose(library.drop_rules(),actor,1.15).points)
            self.assertIsNone(_hint([actor],geo.to_virtual(actor["core_reference"])))
            self.assertEqual(partial._edge_diagnostics(im,hits,None),[])
            if sid=="151":
                # Recolour the paired dark strokes. Pink alone cannot name a body.
                x,y,r,b=hit["box"]
                cut=im[y:b,x:r]
                cut[cut[:,:,1]<168]=(211,212,226)
                self.assertFalse(partial._edge_diagnostics(im,[],None))

    def test_real_frame_names_five_locations_including_two_heracross(self):
        rows=sp.find(self.photos[0],1.286*geo.WORK[1]/36,full=True)
        ids=sorted(a["species_id"] for a in rows)
        self.assertEqual(ids,["151","213","214","214","282"])
        self.assertEqual(len({a["box"]for a in rows}),5)
        self.assertEqual(next(t for t in rows if t["species_id"]=="213")["mask_status"],"visible_core_only")
