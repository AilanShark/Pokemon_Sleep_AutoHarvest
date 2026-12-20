"""The dense group split must preserve every decision and cached result."""
from pathlib import Path
import sys
import hashlib
import unittest
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import sleep_vision as sv

class Bank(unittest.TestCase):
    def test_same_inputs_no_extra_items_or_veto_loss(self):
        base=ROOT.parents[1] if ROOT.parent.name=='backup'else ROOT
        key='3052d740db2d18d2838d6a84084606c01aa0b7c18d5dee0c877d1a5685a934c0'
        rel=Path('2026-12-16/cmd-024633-2471df1f/screenshots')/(key+'.png')
        p=base/'patrol_data/runs'/rel
        if not p.is_file():p=base/'PMSleep_runs_archive'/rel
        assert p.resolve()==p
        raw=p.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),key)
        original=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
        im=cv2.resize(sv.as_canvas(original),sv.WORK,interpolation=cv2.INTER_AREA)
        # Full, uncropped heap. Keep ordinary and shaded bank entries.
        patch=im[254:522,215:568].copy()
        def fixture():
            v=sv.Vision(ROOT)
            v._pool.shutdown()
            v._pool=None
            return v
        v=fixture()
        terrain=np.full(patch.shape[:2],255,np.uint8)
        veto=np.zeros_like(terrain)
        old={};new={}
        a=v._drops(patch,terrain,veto,out_cache=old,scene_key='greengrass_isle')
        self.assertTrue(a)
        self.assertTrue(any(w*h>=5200 for _,_,w,h in old))
        with ThreadPoolExecutor(max_workers=3)as pool:
            v._pool=pool
            b=v._drops(patch,terrain,veto,out_cache=new,scene_key='greengrass_isle')
            self.assertEqual(a,b)
            self.assertEqual(list(old),list(new))
            self.assertEqual([s[0]for s in old.values()],[s[0]for s in new.values()])
            replay=v._drops(patch,terrain,veto,ref_image=patch.copy(),ref_cache=new,scene_key='greengrass_isle')
            self.assertEqual(a,replay)
            self.assertEqual(v._drops(patch,terrain,terrain,scene_key='greengrass_isle'),[])
