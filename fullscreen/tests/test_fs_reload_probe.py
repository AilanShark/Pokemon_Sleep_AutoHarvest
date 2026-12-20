"""Native Pokemon reload probe must never borrow a button from another page."""
import unittest
import cv2
import numpy as np
from sleep_reload_landscape import ROOT, pokemon_point


class ReloadProbe(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((2400,3840,3), np.uint8)

    def mount(self, name, x, y):
        path = ROOT / 'patrol_data/datasets/fullscreen_20261203/return_probe' / (name+'.png')
        crop = cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),1)
        h,w = crop.shape[:2]
        self.im[y:y+h,x:x+w] = crop

    def test_camp_requires_camp_and_native_size(self):
        self.mount('pokemon',1280,2190)
        self.assertEqual(pokemon_point(self.im,True,'pokemon'),(1380,2260))
        self.assertIsNone(pokemon_point(self.im,False,'pokemon'))
        self.assertIsNone(pokemon_point(self.im[:-1],True,'pokemon'))

    def test_back_requires_header_and_no_camp(self):
        self.mount('back',1230,2210)
        self.assertIsNone(pokemon_point(self.im,False,'back'))
        self.mount('header',1240,75)
        self.assertIsNone(pokemon_point(self.im,True,'back'))
        self.assertEqual(pokemon_point(self.im,False,'back'),(1380,2290))

    def test_formal_reload_phase_and_native_coordinates(self):
        from sleep_events import EventReader
        read = EventReader().pokemon_reload
        self.mount("pokemon",1280,2190)
        opening = read(self.im, "OPEN", True)
        self.assertEqual((opening.native,opening.point,opening.next_phase),(True,(1380,2260),"PAGE"))
        self.assertEqual(read(self.im,"CAMP",True).kind,"DONE")
        self.assertEqual(read(self.im,"PAGE",False).kind,"WAIT")
        self.mount("header",1240,75)
        self.mount("back",1230,2210)
        back = read(self.im,"PAGE",False)
        self.assertEqual((back.native,back.point,back.next_phase),(True,(1380,2290),"CAMP"))
