import unittest
from types import SimpleNamespace
from pathlib import Path
import cv2
import numpy as np
from sleep_sale import SaleReader
from sleep_sale_landscape import LandscapeSale

class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/"patrol_data/datasets/fullscreen_sale_20261203/sources/softpotato_54_1_20261204.png"
        cls.image = cv2.imdecode(np.fromfile(path,np.uint8),1)

    def test_native_potato(self):
        result = SaleReader().screen(self.image)
        self.assertEqual((result.kind,result.selected_item,result.quantity,result.quantity_max,result.remaining),
                         ("QUANTITY","softpotato",1,54,53))
        self.assertEqual(set(result.buttons),{"cancel","plus10"})

    def read(self,answers,frame=None):
        def ocr(crop):
            return [SimpleNamespace(text=t) for t in answers.pop(0)]
        return LandscapeSale(SaleReader(ocr=ocr),self.image if frame is None else frame).transaction()

    def test_disagreement_and_tail_refuse(self):
        for reads in [[["窩","氵羊芋"],["窩心洋芋"],["美味尾巴"]],[["美味尾巴"]],[[],[],[]],[["美味尾巴","窩心洋芋"]]]:
            self.assertEqual(set(self.read(reads).buttons),{"cancel"})

    def test_icon_required_even_with_consensus(self):
        frame=self.image.copy()
        frame[447:753,1767:2073]=255
        self.assertEqual(set(self.read([[],["窩心洋芋"],["窩心洋芋"]],frame).buttons),{"cancel"})

    def test_mismatching_preview_refuses(self):
        frame=self.image.copy()
        frame[1284:1372,2164:2440]=255
        self.assertEqual(set(self.read([[],["窩心洋芋"],["窩心洋芋"]],frame).buttons),{"cancel"})
