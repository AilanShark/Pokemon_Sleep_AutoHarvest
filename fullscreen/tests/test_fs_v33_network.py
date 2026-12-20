"""Regression for the 2026-12-12 frozen offline prompt over a submitted sale."""
from pathlib import Path
from dataclasses import replace
import sys
import unittest
import hashlib
from unittest.mock import patch
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import sleep_events as ev

class OfflineDialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data=(ROOT/'tests/fixtures/fs_v33_network_over_sale.png').read_bytes()
        assert hashlib.sha256(data).hexdigest()=='a3ec814dccb832bcf3c7462dbd717047b9d13ecc7b480d839fec16695948250c'
        cls.img=cv2.imdecode(np.frombuffer(data,np.uint8),1)
        cls.lines=ev._read_text(ev.to_page(cls.img))

    def test_real_ocr_returns_only_the_modal_button(self):
        result=ev.EventReader(lambda _:self.lines).reentry(self.img)
        self.assertEqual((result.kind,result.result,result.native),("RECOVER_TAP","NETWORK_NOTICE",True))
        self.assertLess(abs(result.point[0]-1920),12)
        self.assertLess(abs(result.point[1]-1454),12)

    def test_missing_or_ambiguous_dialog_is_not_an_acknowledgement(self):
        lines=self.lines
        ok=next(x for x in lines if x.text in ('OK','0K'))
        for case in (lines+[ok],lines+[replace(ok,text='出售')],lines+[replace(ok,text='刪除')],
                     [x for x in lines if x!=ok], [x for x in lines if x.text!='請在確認網路連線後'],
                     [replace(x,text='重試') if x==ok else x for x in lines]):
            self.assertIsNone(ev.EventReader(lambda _:case).reentry(self.img))
        no_header=self.img.copy()
        no_header[680:840,1350:2500]=0
        self.assertIsNone(ev.EventReader(lambda _:lines).reentry(no_header))
        with patch.object(ev,'_button_encloses',return_value=False):
            self.assertIsNone(ev.EventReader(lambda _:lines).reentry(self.img))
