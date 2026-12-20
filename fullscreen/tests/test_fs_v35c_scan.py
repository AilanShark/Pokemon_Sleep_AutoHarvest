"""Ground search is an observation. No scale proof can generate points."""
import hashlib
import json
import unittest
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import sleep_loop as sl
import sleep_history as hh
import sleep_vision as sv


class NegativeBand(unittest.TestCase):
    def test_exact_plane_identity_and_in_place_change(self):
        cache=hh.ScanBands()
        img=np.zeros(sv.WORK[::-1], np.uint8)
        a=cache.for_axis(False,img)
        a[45]={b'abc'}
        self.assertIs(cache.for_axis(False,img),a)
        self.assertEqual(cache.for_axis(True,img),{})
        self.assertEqual(cache.for_axis(False,img.copy()),{})
        b=cache.for_axis(False,img)
        b[472]={b'def'}
        img[56,56]=1
        self.assertEqual(cache.for_axis(False,img),{})
        self.assertIsNone(cache.for_axis(False,img[::2]))
        self.assertIsNone(cache.for_axis(False,img.astype(np.float32)))

    def test_misses_never_supply_positions_and_matches_are_recomputed(self):
        rng=np.random.default_rng(525)
        a=rng.integers(0,256,size=sv.WORK[::-1],dtype=np.uint8)
        b=rng.integers(0,256,size=a.shape,dtype=np.uint8)
        mask=np.zeros_like(a)
        for x,y in [(38,42),(176,42),(268,42),(38,180),(176,180),(268,180),(61,226),(314,249)]:
            mask[y,x]=255
        mask.setflags(write=False)
        first=NS(_historical_view=True,motion_mask=mask,background_cache={'gray':a})
        last=NS(motion_mask=mask,_drop_scan=hh.ScanBands())
        shift=sv.Vision._landmark_shift
        with patch.object(cv2,'matchTemplate',wraps=cv2.matchTemplate)as mt:
            self.assertIsNone(shift(first,last,[a,b],"left"))
            computed=mt.call_count
            self.assertGreater(computed,0)
            self.assertIsNone(shift(first,last,[a,b],"left"))
            self.assertEqual(mt.call_count,computed)
            b[:]=a
            self.assertEqual(shift(first,last,[a,b],"left"),(0,0))
            difference=mt.call_count-computed
            self.assertGreater(difference,0)
            self.assertEqual(shift(first,last,[a,b],"left"),(0,0))
            self.assertEqual(mt.call_count,computed+2*difference)
            mask2=mask.copy()
            mask2[:]=0
            last.motion_mask=mask2
            self.assertIsNone(shift(first,last,[a,b],"left"))

    def test_remove_scope_on_error(self):
        e=sl.Engine.__new__(sl.Engine)
        v=NS()
        def broken(*args):
            self.assertIsInstance(v._drop_scan,hh.ScanBands)
            raise ValueError("no match")
        e._project_drop_locations=broken
        with patch.object(hh,'ground_scan',return_value=hh.ScanBands()):
            with self.assertRaisesRegex(ValueError,"no match"):
                e._drop_locations(dict(tracks=[]),{},None,v)
            self.assertFalse(hasattr(v,"_drop_scan"))
        e._preflight_anchor=(1,2,3)
        e._project_drop_locations=lambda *args:hasattr(v,"_drop_scan")
        self.assertFalse(e._drop_locations(dict(tracks=[]),{},None,v))

    def test_requires_real_scale_proof_and_distributed_marks(self):
        n=np.zeros((*sv.WORK[::-1],3),np.uint8)
        m=np.zeros(sv.WORK[::-1],np.uint8)
        n.setflags(write=False)
        m.setflags(write=False)
        def frame():
            return NS(image=n,motion_mask=m,camp=True,hud_verified=True,illumination=None,
                      top_overlay=False,scene_key='greengrass_isle',scene_status='CAMP_READY',
                      stage_timing={},island_match=('greengrass_isle',0,0,0))
        a,b=frame(),frame()
        a._historical_view=a._from_history_png=True
        b._drop_scan=hh.ScanBands()
        p=np.array([(x,y)for x in range(0,400,100)for y in range(0,300,100)])
        mat=np.array([[1.058,0.,2.],[0.,1.058,4.]])
        v=Mock()
        v._sift_model.return_value=mat,p,p*1.058
        good=dict(kind="SCALE_CHANGED",scale=1.058,patches=35,inliers=12)
        v.background_change.return_value=good
        ok=lambda:hh.blocked_translation(v,a,b)
        self.assertTrue(ok())
        for kw in [dict(kind='UNKNOWN'),dict(inliers=11),dict(patches=19),dict(scale=1.07)]:
            v.background_change.return_value=dict(good,**kw)
            self.assertFalse(ok(),kw)
        v.background_change.return_value=good
        for alt in (None,(mat,p[:10],p[:10]),(mat,p/12,p),(np.eye(2,3),p,p)):
            v._sift_model.return_value=alt
            self.assertFalse(ok())
        v._sift_model.return_value=mat,p,p*1.058
        b.stage_timing['fast_preflight']=True
        self.assertFalse(ok())
        b.stage_timing={}
        del b._drop_scan
        self.assertFalse(ok())
        self.assertFalse(hh.blocked_translation(v,b,a))
