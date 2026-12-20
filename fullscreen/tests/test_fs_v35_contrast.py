"""Do not report blue terrain, isolated claws or a duplicated shell."""
import hashlib
import json
import unittest
from unittest.mock import patch
import cv2
import numpy as np

from test_fs_v35_environment import ROOT, REAL, field, sv
import sleep_gallery as gallery
import sleep_geometry as geo
import sleep_partial as partial
import sleep_species as species


class Contrast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src=(ROOT/"tests/v35/contrast.json").read_bytes()
        assert hashlib.sha256(src).hexdigest()=="1af35c26c6a8d386130f343b17c3b9ed4cd93443011c25a2dc7ed5ee0d058aca"
        cls.items={q['index']:q for q in json.loads(src)['cases']}

    def scene(self,i):
        row=self.items[i]
        p=field.guard.run_image(REAL/row["path"],data=REAL/"patrol_data")
        src=p.read_bytes()
        self.assertEqual(row["key"],hashlib.sha256(src).hexdigest())
        im=cv2.imdecode(np.frombuffer(src,np.uint8),1)
        return cv2.resize(sv.as_canvas(im),geo.WORK,interpolation=cv2.INTER_AREA)

    def test_gradient_not_a_body(self):
        for i,false_area in ((8,(1232,877,1480,1032)),(16,(844,877,1092,1032))):
            with self.subTest(i=i):
                im=self.scene(i)
                actors=species.find(im,full=True)
                self.assertEqual(len(actors),4 if i==8 else 5)
                # Image 16: the old false proposal includes part of a real arm.
                # Check each labelled actor and reject cores in the false patch.
                bugs=[h for h in actors if h["species_id"]=="214"]
                truth=[q["box"] for q in self.items[i]["targets"] if q["species_id"]=="214"]
                self.assertEqual(len(bugs),len(truth))
                for hit in bugs:
                    record=species._measurement(hit,1.,geo.NATIVE_SCREEN)
                    x,y=record["core_reference"]
                    self.assertFalse(false_area[0]<=x*geo.WORK[0]/3840<false_area[2] and
                                     false_area[1]<=y*geo.WORK[1]/2400<false_area[3])
                    target,=[b for b in truth if b[0]<=x<b[2] and b[1]<=y<b[3]]
                    truth.remove(target)
                    a,b,c,d=target
                    l,t,r,p=record["bbox_reference"]
                    area=max(0,min(c,r)-max(a,l))*max(0,min(d,p)-max(b,t))
                    self.assertGreater(area/((c-a)*(d-b)+(r-l)*(p-t)-area),.5)
                self.assertFalse(truth)
                edge,=[a for a in bugs if a["box"][1]>810]
                self.assertEqual(edge["evidence"]["shape_constraint"],"visible_plate_at_edge")
                record=species._measurement(edge,1.,geo.NATIVE_SCREEN)
                self.assertFalse(record["geometry_verified"])
                self.assertIsNone(record["form_id"])
                self.assertTrue(record["occluded"])
                self.assertIsNone(record["safe_body_virtual"])
                self.assertEqual(edge["evidence"]["local"].get("mouth"),True if i==8 else None)

    def test_shell_link_requires_one_physical_rim(self):
        im=self.scene(16)
        with patch.object(gallery,"_single_shell",lambda _img,old:old):
            original=species.find(im,full=True)
        pieces=[q for q in original if q['species_id']=='389']
        self.assertEqual(len(pieces),2)
        merged=gallery._single_shell(im,original)
        self.assertEqual(len(merged),len(original)-1)
        obj,=[r for r in merged if r["species_id"]=="389"]
        self.assertEqual(obj["evidence"]["shape_constraint"],"joined_shell")
        self.assertFalse(species._measurement(obj,1.,geo.NATIVE_SCREEN)["geometry_verified"])
        # A coloured rock or intervening object cannot bridge the shell.
        blank=im.copy()
        blank[338:389,1216:1496]=[96,82,71]
        self.assertIs(gallery._single_shell(blank,original),original)
        conflict=[pieces[0],dict(pieces[1],form_id='standard')]
        self.assertIs(gallery._single_shell(im,conflict),conflict)
        three=[*pieces,pieces[0]]
        self.assertIs(gallery._single_shell(im,three),three)

    def test_lower_cream_and_exposed_arm(self):
        for i in (10,11):
            with self.subTest(i=i):
                im=self.scene(i)
                actors=species.find(im,full=True)
                self.assertEqual(len(actors),5)
                cream,=[q for q in actors if q['species_id']=='38']
                self.assertEqual(cream['evidence']['shape_constraint'],'visible_lower_parts')
                self.assertGreater(cream['evidence']['silhouette_iou'],.85)
                self.assertFalse(species._measurement(cream,1.,geo.NATIVE_SCREEN)["geometry_verified"])
                self.assertIsNone(cream["form_id"])
                self.assertIsNone(cream["variant"])
                x,y,u,v=cream['box']
                im[y:v,x:u]=[158,157,145]
                self.assertFalse(any(h['species_id']=='38' for h in partial.full_view(im,[])))

    def test_unconfirmed_partial_stays_out_of_sweep(self):
        for index in (1,5):
            im=self.scene(index)
            hits=species.find(im,full=True)
            for hit in hits:
                if hit["evidence"].get("display_only"):
                    self.assertFalse(species._measurement(hit,1.,geo.NATIVE_SCREEN)["geometry_verified"])
