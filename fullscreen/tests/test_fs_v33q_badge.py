"""Isolate one holding-count badge and verify the eight original readings."""
from pathlib import Path
import base64
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from sleep_sale import _read_badge_variants, SaleReader, OcrUnavailable
from sleep_sale_landscape import LandscapeSale

class Protocol(unittest.TestCase):
    def setUp(self):
        self.images=[np.full((80+70*(i//2+1),120+160*(i//2+1),3),i*29,np.uint8) for i in range(8)]

    def reply(self,cmd,**kw):
        self.assertEqual(cmd[-1],"-IngredientBadgeBatch")
        self.assertEqual(kw["timeout"],8)
        self.assertTrue(kw["check"])
        blobs=[base64.b64decode(b) for b in json.loads(kw["input"])]
        self.assertEqual(len(blobs),8)
        items=[]
        for i,b in enumerate(blobs):
            raw=cv2.imencode(".jpg",self.images[i],[cv2.IMWRITE_JPEG_QUALITY,92])[1].tobytes()
            self.assertEqual(b,raw)
            words=[{"words":[dict(text="×"+str(22+i),x=20,y=33,w=54,h=34)]}]
            items.append(dict(index=i,sha256=hashlib.sha256(b).hexdigest(),result=json.dumps(words)))
        self.alter(items)
        return NS(stdout=b"\r\n".join(json.dumps(row).encode() for row in items)+b"\r\n")

    def test_one_cell_one_process_and_eight_independent_recognitions(self):
        self.alter=lambda items:None
        with patch.object(subprocess,"run",side_effect=self.reply) as p:
            values=_read_badge_variants(self.images)
        self.assertEqual([row[0].text for row in values],["×"+str(i+22) for i in range(8)])
        self.assertEqual(p.call_count,1)

    def test_malformed_reordered_repeated_truncated_extra_or_wrong_variant_reject_all(self):
        for alter in (lambda a:a.reverse(), lambda a:a.pop(), lambda a:a.append(a[0]),
                      lambda a:a.__setitem__(1,a[0]), lambda a:a[3].update(index=3.0),
                      lambda a:a[7].update(sha256="c"*64),lambda a:a[1].update(result="{"),
                      lambda a:a[3].update(result="null"),lambda a:a[0].update(result="[{}]")):
            self.alter=alter
            with patch.object(subprocess,"run",side_effect=self.reply):
                with self.assertRaises(OcrUnavailable):_read_badge_variants(self.images)

    def test_unreadable_and_short_input_fail_closed(self):
        with patch.object(subprocess,"run") as p:
            with self.assertRaises(OcrUnavailable):_read_badge_variants(self.images[:7])
            with self.assertRaises(OcrUnavailable):_read_badge_variants(self.images[::-1])
            p.assert_not_called()
        with patch.object(subprocess,"run",side_effect=subprocess.TimeoutExpired("fake",8)):
            with self.assertRaises(OcrUnavailable):_read_badge_variants(self.images)

    def test_votes_preserve_quorum_and_close_rival_veto(self):
        def ocr_stub(f):raise AssertionError("unexpected single read")
        screen=LandscapeSale(NS(ocr=ocr_stub,_builtin_ocr=ocr_stub),np.zeros((2400,3840,3),np.uint8))
        for numbers,want in (([57,57],None),([57,57,57,58,58],None),([57,57,57,58],57),([57]*8,57)):
            groups=[[NS(text="×"+str(n))] for n in numbers]+[[] for i in range(8-len(numbers))]
            with patch("sleep_sale._read_badge_variants",return_value=groups):
                self.assertEqual(screen.badge_count(1445),want)
        with patch("sleep_sale._read_badge_variants",side_effect=OcrUnavailable("test")):
            self.assertIsNone(screen.badge_count(1445))

    def test_real_windows_ocr_with_preserved_full_inventory(self):
        f=ROOT/"patrol_data/datasets/fullscreen_sale_20261203/sources/live_inventory_800_20261204_0341.png"
        im=cv2.imdecode(np.frombuffer(f.read_bytes(),np.uint8),1)
        result=SaleReader().screen(im,camp_ready=False)
        self.assertEqual((result.kind,result.capacity,result.sort_label,result.descending),("INVENTORY",(800,800),"持有數",True))
        self.assertEqual(result.cells[0].count,54)
        self.assertNotEqual(result.cells[0].key,"slowpoketail")
