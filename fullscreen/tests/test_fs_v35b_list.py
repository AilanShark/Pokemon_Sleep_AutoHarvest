"""Public label crops only. No player images, controls, clock or account edits."""
import base64
import hashlib
import json
import unittest
from pathlib import Path
import numpy as np
import cv2

import sleep_events as ev

BASE=Path(__file__).resolve().parents[1]
def load(name):
    return cv2.imdecode(np.frombuffer((BASE/name).read_bytes(),np.uint8),1)


class NoonList(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob=(BASE/'tests/v35/noon523.json').read_bytes()
        assert hashlib.sha256(blob).hexdigest()=='a1fe1baafa5810580887a43468165328b9313149d8bc30b1a6013956c4c93723'
        rows=json.loads(blob)
        cls.text=[[ev.TextLine(*t) for t in row["lines"]] for row in rows["samples"]]
        cls.base=load('tests/fixtures/fs_v29_social_list_public.png')
        cls.base[1107:1198,1374:1740]=cv2.imdecode(np.frombuffer(base64.b64decode(rows["common_label"]),np.uint8),1)

    def decision(self, lines, second=None, phase='RESULT', pic=None):
        def read(im):
            if im.shape[:2]==(2162,1220):
                return lines
            if im.shape[:2]!=(91,366):
                return []
            if second is None:
                return ev._read_text(im)
            if second=='exception':
                raise ev.OcrUnavailable('test')
            return [ev.TextLine(s,0,0,200,40) for s in second]
        return ev.EventReader(ocr=read).social(self.base if pic is None else pic,phase)

    def test_three_distinct_countdowns_check_the_list_only(self):
        for sample in self.text:
            with self.subTest(timer=sample[2].text):
                result=self.decision(sample)
                self.assertEqual((result.kind,result.result,result.point,result.next_phase),
                                 ('CONFIRMED','RESEARCH_LIST_VERIFIED',None,'RETURN'))

    def test_unknown_label_or_ocr_unavailable_stays_wait(self):
        for label in ([],["下次研究"],["下次研究更新","領取"],["下次更新"],"exception"):
            self.assertEqual(self.decision(self.text[0],label).kind,'WAIT')

    def test_missing_anchors_or_warning_cannot_confirm(self):
        lines=self.text[0]
        for idx in (0,2,3,4):
            with self.subTest(idx=idx):
                self.assertEqual(self.decision(lines[:idx]+lines[idx+1:],["下次研究更新"]).kind,'WAIT')
        for word in ("尚未領取","待領取","是否領取","確認使用","購買"):
            q=ev.TextLine(word,150,1400,140,50)
            self.assertEqual(self.decision(lines+[q],["下次研究更新"]).kind,'WAIT')

    def test_crop_or_back_button_removed(self):
        for top,bottom,left,right in ((1106,1200,1370,1745),(2175,2400,1240,1520)):
            frame=self.base.copy()
            frame[top:bottom,left:right]=255
            self.assertEqual(self.decision(self.text[0],pic=frame).kind,'WAIT')

    def test_visit_retry_uses_the_same_verification(self):
        result=self.decision(self.text[0],phase='RESULT_RETRY')
        self.assertEqual((result.kind,result.result,result.point),('CONFIRMED','RESEARCH_LIST_VERIFIED',None))

    def test_unrelated_timer_text_and_wrong_placement_are_not_enough(self):
        row=self.text[0]
        for timer in [ev.TextLine('剩下50分',84,1017,651,40),ev.TextLine(row[2].text,84,1415,651,40)]:
            self.assertEqual(self.decision(row[:2]+[timer]+row[3:],["下次研究更新"]).kind,'WAIT')
