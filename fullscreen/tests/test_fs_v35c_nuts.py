"""Two real previews and adversarial OCR for the thin horizontal lead stroke."""
from pathlib import Path
import hashlib
import json
import unittest
from types import SimpleNamespace

import cv2
import numpy as np
from sleep_sale import SaleReader
from sleep_sale_landscape import LandscapeSale,TAIL

ASSETS = Path(__file__).resolve().parent / "v35"
FIXTURE = json.loads((ASSETS/"recognition526.json").read_bytes())

def load_frame(sig):
    data=(ASSETS/(sig+".png")).read_bytes()
    assert hashlib.sha256(data).hexdigest()==sig
    im=cv2.imdecode(np.frombuffer(data,np.uint8),1)
    assert im.shape==(2400,3840,3)
    return im


class Nuts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames=[load_frame(sig) for sig in FIXTURE["previews"]["A-5b05c7a58a"]]

    def test_two_real_initial_sheets(self):
        self.assertFalse(np.array_equal(*self.frames))
        for frame in self.frames:
            sale=LandscapeSale(SaleReader(),frame)
            s=sale.transaction()
            self.assertEqual((s.kind,s.selected_item,s.quantity,s.quantity_max,s.remaining),
                             ("QUANTITY","snackablenuts",1,49,48),sale.checks)
            self.assertEqual(set(s.buttons),{"cancel","plus10"})
            self.assertEqual(sale.checks.get("retry_sampling"),"horizontal_cubic")
            self.assertEqual(sale.checks.get("stroke_check"),["pad@0.65","一口堅果"])
            self.assertTrue(sale.checks["icon"])
            self.assertFalse(sale.checks["tail"])

    def simulated(self,texts,image=None,tail=False):
        queue=list(texts)
        def ocr(img):
            return [SimpleNamespace(text=s,x=i) for i,s in enumerate(queue.pop(0))]
        reader=SaleReader(ocr=ocr)
        if tail:
            reader._icon=lambda frame,key,box,sizes: key in (TAIL,'snackablenuts')
        sheet=LandscapeSale(reader,self.frames[0] if image is None else image)
        result=sheet.transaction()
        self.assertEqual(queue,[])
        return result,sheet.checks

    def test_nonempty_mismatch_stops_without_retry(self):
        # F.69: 美味尾巴仍硬性攔截僅留 cancel；非美味尾巴多尺度衝突但實圖已正向核實非尾巴圖示（snackablenuts）時允許 plus10。
        for name in ("特選蛋","~口堅果"):
            s,flags=self.simulated([[],["一口堅果"],[name]])
            self.assertEqual(set(s.buttons),{"cancel","plus10"})
            self.assertEqual(s.selected_item,"snackablenuts")
            self.assertEqual(flags.get("name_status"),"relaxed_conflict")
            self.assertNotIn("retry_sampling",flags)
        s_tail,flags_tail=self.simulated([[],["一口堅果"],["美味尾巴"]])
        self.assertEqual(set(s_tail.buttons),{"cancel"})
        self.assertEqual(flags_tail.get("name_status"),"tail_name")
        self.assertNotIn("retry_sampling",flags_tail)

    def test_missing_or_conflicting_corroboration(self):
        for answers in ([["美味尾巴"]],[["一口堅果"],["美味尾巴"]]):
            s,checks=self.simulated([[],["一口堅果"],[]]+answers)
            self.assertEqual(checks.get("retry_sampling"),"horizontal_cubic")
            self.assertEqual(set(s.buttons),{"cancel"})
            self.assertTrue(checks.get("tail"))
        for answers in ([[]],[["~口堅果"]],[["一口堅果"],[]],
                        [["一口堅果"],["特選蛋"]],[["一口堅果"],["~口堅果"]]):
            s,checks=self.simulated([[],["一口堅果"],[]]+answers)
            self.assertEqual(checks.get("retry_sampling"),"horizontal_cubic")
            self.assertEqual(set(s.buttons),{"cancel","plus10"})
            self.assertEqual(s.selected_item,"snackablenuts")
            self.assertFalse(checks.get("tail"))

    def test_unknown_or_tail_art_never_sells(self):
        seq=[[],["一口堅果"],[],["一口堅果"],["一口堅果"]]
        missing=self.frames[0].copy()
        missing[447:753,1767:2073]=255
        s,c=self.simulated(seq,missing)
        self.assertEqual(set(s.buttons),{"cancel"})
        self.assertFalse(c["icon"])
        s,c=self.simulated(seq,tail=True)
        self.assertTrue(c["tail"])
        self.assertEqual(set(s.buttons),{"cancel"})

    def test_tail_name_is_final(self):
        for answers in ([["美味尾巴"]],[[],["美味尾巴"],[]]):
            s,c=self.simulated(answers)
            self.assertEqual(set(s.buttons),{"cancel"})
            self.assertNotIn("retry_sampling",c)

    def test_wave_cutout_and_second_stroke(self):
        shape=LandscapeSale._initial_horizontal
        crop=self.frames[0][800:950,1620:2220]
        self.assertTrue(shape(crop))
        self.assertFalse(shape(crop[:-1]))
        self.assertFalse(shape(np.zeros_like(crop)))
        for x,y,w,h in ((185,67,8,9),(154,57,76,4),(160,90,45,6)):
            raw=crop.copy()
            raw[y:y+h,x:x+w]=255 if y==67 else 40
            self.assertFalse(shape(raw))
        raw=crop.copy()
        raw[:,160:226]=255
        for i in range(66):
            y=round(66+4*np.sin(i/8))
            raw[y:y+9,160+i]=40
        self.assertFalse(shape(raw))

    def test_conflict_without_supported_stroke_still_final(self):
        im=self.frames[0].copy()
        im[867:876,1780:1846]=255
        s,c=self.simulated([[],["一口堅果"],[],["~口堅果"]],im)
        self.assertEqual(set(s.buttons),{"cancel","plus10"})
        self.assertEqual(s.selected_item,"snackablenuts")
        self.assertEqual(c["name_status"],"relaxed_conflict")
        self.assertNotIn("retry_sampling",c)
