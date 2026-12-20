"""Only camera diagnostics. Original program images, no account or display access."""
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import unittest
from types import SimpleNamespace as NS

import cv2
import numpy as np
import sleep_skill_zoom as z
import sleep_vision as sv
import sleep_field as field
from test_fs_v35_environment import REAL,ROOT

class MultiStep(unittest.TestCase):
    def setUp(self):
        self.sample=json.loads((ROOT/"tests/v35/turns518.json").read_bytes())
        self.cp=self.sample['cp']
        self.tab=self.cp["island_observations"]
        self.heights=[m["dy"]for m in self.tab["traversal"][-10:]]
        self.get=z.guard.run_image
        for step in self.tab['settling']:
            step['before_after']=[str(REAL/x) for x in step['before_after']]

    def window(self):
        s=self.sample
        return z._seek_window(s['run'],s['cp'],s['serial'],s['stamp'],REAL/s['directory'])

    def test_robust_turns_are_neither_an_edge_nor_a_ledger_update(self):
        before=copy.deepcopy(self.sample)
        self.assertEqual(z._turns(self.heights),(0,1,8,9))
        self.assertEqual(len(self.window()),10)
        self.assertEqual(before,self.sample)

    def test_real_518_landmark_closure_repeated_in_both_directions(self):
        s=self.sample
        def local(p):
            return self.get(p,data=REAL/'patrol_data')
        rows=self.window()
        env=self.cp['field_binding']['base']
        with patch.object(z.guard,"run_image",side_effect=local):
            proof=z._seek_landmarks(env,rows)
        self.assertIsNotNone(proof)
        base,peaks=proof
        self.assertEqual(len(set(base['hashes'])),2)
        self.assertEqual([r[0]["serial"]for r in peaks],[1056,1064])
        self.assertEqual(len(peaks[0][0]['links']),6)
        self.assertTrue(all(t['fit']['inliers']>35 for t in peaks[0][0]['links']))
        legs=[]
        for p in s['pair']:
            file=local(str(REAL/p))
            b=file.read_bytes()
            self.assertEqual(hashlib.sha256(b).hexdigest(),file.stem)
            img=cv2.imdecode(np.frombuffer(b,np.uint8),1)
            self.assertEqual(img.shape,(2400,3840,3))
            legs.append(z.camera.features(img,wide=True))
        # Isolate the scale calculation. Live stationary views, full masks,
        # priorities, controls, reservation and confirmation are separate.
        with patch.object(z.ident,"_sites",side_effect=legs):
            hits=z._seek_scale(peaks,object(),object())
        self.assertEqual(len(hits),8)
        self.assertTrue(all(1.11<t["scale"]<1.14 for t in hits))

    def test_single_rebound_and_inconsistent_peaks_do_not_qualify(self):
        h=self.heights
        for bad in (h[:-1],h[:9]+[40],h[:4]+[900]+h[5:],h[:2]+[float("nan")]+h[3:],
                    [float(j*10)for j in range(10)],h[:4]+[-130]+h[5:],h[:-1]+[-57]):
            self.assertIsNone(z._turns(bad))
        self.assertIsNone(z._turns([0,-170,-165,-160,-110,-95,-90,-3,50,-270]))

    def test_same_job_camera_phase_and_receipts_required(self):
        key=self.cp["camera_key"]
        self.cp["camera_key"]="other"
        self.assertFalse(self.window())
        self.cp["camera_key"]=key
        step=self.tab["settling"][-2]
        step["rechecked"]=False
        self.assertFalse(self.window())
        step["rechecked"]=True
        step['serial']-=1
        self.assertFalse(self.window())
        step['serial']+=1
        self.sample['serial']-=1
        self.assertFalse(self.window())

    def test_partial_or_foreign_reference_fails_before_calibration(self):
        def local(p):
            return self.get(p,data=REAL/'patrol_data')
        # The shot pixels and filenames remain independent. Mutate only
        # the match results to verify absence and contradictory scale vetoes.
        rows=self.window()
        self.assertEqual(len(rows),10)
        f=dict(scale=1.12,dx=0.,dy=0.,inliers=50)
        with patch.object(z.guard,"run_image",side_effect=local), patch.object(
                z.camera,"features",return_value=None),patch.object(z,"_link",return_value=dict(f,scale=1.)):
            self.assertIsNone(z._turn_references(rows,{},('a','b')))
        with patch.object(z.guard,"run_image",side_effect=local),patch.object(
                z.camera,"features",return_value=None),patch.object(z,"_link",side_effect=[f,None,None,None,f,None,None,None]),patch.object(
                field,"_fixed_link",side_effect=[dict(scale=1.,dx=0,dy=b-a,inliers=100)
                    for i,a in enumerate([91.9,-140.3,65.3,-159.7])for b in [91.9,-140.3,65.3,-159.7][i+1:]]):
            self.assertIsNone(z._turn_references(rows,{},('a','b')))
