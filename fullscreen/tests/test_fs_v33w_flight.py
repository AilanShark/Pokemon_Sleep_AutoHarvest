"""ISS-121. Transient objects in a non-full bag animation supply no ground position."""
import unittest
from unittest.mock import Mock
from types import SimpleNamespace as NS
import numpy as np
import sleep_loop as sl


class FlightTest(unittest.TestCase):
    def setUp(self):
        self.e=sl.Engine.__new__(sl.Engine)
        self.e._collect_stationary=Mock(return_value=True)
        self.e.io=Mock()
        self.e._state=Mock(side_effect=AssertionError("must not open ledger for a flight"))
        self.drop=NS(point=(3961,2443),kind="ingredient",label="slowpoketail")
        self.spot=NS(point=(2305,855),kind="ingredient",label="fancyegg")
        self.views=[NS(camp=True,image=np.zeros((1166,1866,3),dtype=np.uint8),targets=(),
                       observed_drops=(),blocked_sightings=(),scene_key="greengrass_isle")for i in range(3)]
        self.a,self.b,self.c=self.views
        self.a.targets=(self.drop,)
        self.b.targets=(self.spot,)
        self.draw()

    def draw(self):
        self.b.image.fill(0)
        x,y=(round(s*.4) for s in self.spot.point)
        self.b.image[y-18:y+18,x-18:x+18]=196

    def observe(self,flags=("space",None)):
        return self.e._ingredient_flight(self.drop,*self.views,flags)

    def test_detached_bag_flight(self):
        self.assertEqual(self.observe(),(self.spot,))
        self.assertEqual(self.e._collect_stationary.call_count,3)
        self.drop.point=(3798,2483)
        self.spot.point=(3566,2258)
        self.draw()
        self.assertEqual(self.observe(("space","space")),(self.spot,))
        self.e._remember_drops("raw",self.b,flight=self.observe(),skip=self.drop)
        self.e._state.assert_not_called()
        self.e.io.evidence.assert_called_once()
        self.assertEqual(self.b.targets,(self.spot,))

    def test_unknown_full_or_other_type(self):
        for flags in (("space","red"),("space","gray"),(None,"space"),("red",None),("gray",None)):
            self.assertFalse(self.observe(flags))
        self.spot.kind="berry"
        self.assertFalse(self.observe())
        self.spot.kind="ingredient"
        self.drop.kind="berry"
        self.assertFalse(self.observe())

    def test_real_and_blocked_ground_preserved(self):
        for v in (self.a,self.c):
            for attr in ("targets","observed_drops","blocked_sightings"):
                old=getattr(v,attr)
                setattr(v,attr,(NS(point=(2307,857),kind="berry",label="any"),))
                self.assertFalse(self.observe())
                setattr(v,attr,old)
        self.c.image[:]=self.b.image
        self.assertFalse(self.observe())
        self.c.image.fill(0)
        self.b.image.fill(0)
        self.assertFalse(self.observe())

    def test_not_on_path_or_not_stable(self):
        self.e._collect_stationary.side_effect=[True,True,False]
        self.assertFalse(self.observe())
        self.e._collect_stationary.side_effect=None
        for xy in ((3750,2400),(4250,2000),(2310,2460),(2300,2250)):
            self.spot.point=xy
            self.draw()
            self.assertFalse(self.observe())
        self.spot.point=(2305,855)
        self.draw()
        self.c.scene_key="other"
        self.assertFalse(self.observe())
        self.c.scene_key=self.a.scene_key
        self.b.camp=False
        self.assertFalse(self.observe())

    def test_identity_not_location(self):
        self.e._state.return_value=(None,{},None)
        self.e._state.side_effect=None
        self.e._track=Mock(return_value={"attempts":0})
        twin=NS(**vars(self.spot))
        self.b.targets=(self.spot,twin)
        self.e._remember_drops("raw",self.b,skip=self.drop,flight=(self.spot,))
        self.e._track.assert_called_once()
        self.assertIs(self.e._track.call_args.args[0],twin)
