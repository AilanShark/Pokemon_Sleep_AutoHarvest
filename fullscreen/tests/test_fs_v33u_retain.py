"""DEC-47. No taps, controllers, device, or live state in this regression."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import unittest,copy,json,hashlib,weakref
import numpy as np
import cv2
import sleep_field as sf
import sleep_loop as sl
import sleep_vision as sv

ROOT=Path(__file__).resolve().parents[1]
SHAS=["11ef997279726d5f122f12641526eee545c0fc862b24d92e95483cb8b50d3920","c54174f891d91c718999cf2c79430547b4d31c60f071087aa9415e8cd59c4694","c6484fa59d24c841ddee76eed6128723191c3f091db33e26423699bd4b587d00","872e441797e7647bd7c029fc7afc2ea1cc4b3f499cdba58bb4f96a02fc27b463"]

def stage(direction):
    side='down' if direction=='up' else 'up'
    key='patrol:lap-1-'+direction
    rec=dict(camera_key='cam.json',position_y=-2154 if side=='down' else 0,
             evidence='old',gesture=[[20,11],[20,318]],at='2026-12-15T01:47:37.690+08:00')
    cp=dict(edges={side:rec['position_y']},position=[0,-11],seek=None,still=0,unknown=0,
            scene_key='greengrass_isle',vertical_calibration={side:rec},camera_key='cam.json',
            last_stage=key,edge_evidence={side:'old'},intent=dict(stage=key,kind='swipe',attempt=7),
            target_origin=dict(stage=key,side=side,evidence='old',at='2026-12-15T01:47:37.772+08:00'))
    run=dict(run_id='run',purpose='patrol',status='ACTIVE',completed_laps=0,attempts={key:7},
             direction_stages=[] if side=='down' else [dict(lap=1,direction='up')])
    return key,run,cp


class OriginEligibility(unittest.TestCase):
    def test_no_other_maps_seek_and_interruption(self):
        key,run,cp=stage('up')
        for k,v in [('seek','down'),('unknown',1),('zoom_required',True),('green_motion_debt',{'stage':key}),
                    ('pending_sweep',{'track':'abc'}),('scene_key','taupe_hollow'),('camera_key','other'),
                    ('manual_recovery',{'phase':'WAITING'}),('game_reentry',True),('pokemon_reload',True)]:
            with self.subTest(k=k),patch.dict(cp,{k:v}):
                self.assertIsNone(sf._tag_origin(run,cp,key,'up'))
        for bad in ('patrol:seek-down','recheck-feet','home:up','patrol:lap-2-up','hud-reframe:up'):
            self.assertIsNone(sf._tag_origin(run,cp,bad,'up'))

    def test_original_source_required(self):
        key,run,cp=stage('down')
        for k,bad in [('target_origin',{}),('edges',{}),('edge_evidence',{'up':'bad'}),('vertical_calibration',{})]:
            with patch.dict(cp,{k:bad}):
                self.assertIsNone(sf._tag_origin(run,cp,key,'down'))

    def test_no_counter_reset_no_new_endpoint(self):
        for direction in ('up','down'):
            key,run,cp=stage(direction)
            e=NS(io=NS(input_serial=388,owns_input=True,manual_wait=False,adapter=NS(landscape=True)),
                 pending_sweep=None,skill_return=False,zoom_pending=False,_stage=sl.Engine._stage)
            proof=dict(sf._tag_origin(run,cp,key,direction),attempt=7,serial=388)
            snapshot=copy.deepcopy((run,cp))
            self.assertEqual(cp['edges'],sf.preserve_origin(e,run,cp,key,direction,proof))
            self.assertEqual(snapshot,(run,cp))
            for fld,val in [('input_serial',389),('owns_input',False),('manual_wait',True)]:
                with patch.object(e.io,fld,val):
                    self.assertIsNone(sf.preserve_origin(e,run,cp,key,direction,proof))
            for fld,val in [('position',[0,-10]),('camera_key','other')]:
                with patch.dict(cp,{fld:val}):
                    self.assertIsNone(sf.preserve_origin(e,run,cp,key,direction,proof))
            run['attempts'][key]+=1
            self.assertIsNone(sf.preserve_origin(e,run,cp,key,direction,proof))


class FourImages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=[]
        cls.canvases=[]
        cls.views=[]
        v=cls.vision=sv.Vision(ROOT)
        v._pool.shutdown()
        v._pool=ThreadPoolExecutor(max_workers=1)
        cls.addClassCleanup(v._pool.shutdown)
        profile=json.loads((ROOT/'patrol_data/config/devices.json').read_bytes())['profiles']['mumu-0-fs']
        profile["game_version"]=dict(profile["game_version"],name='3.10.0',accepted_from=profile['game_version']['name'])
        v.bind_scene_profile(profile)
        for i,sha in enumerate(SHAS):
            p=ROOT/'tests/fixtures'/f'fs_v33u_90_{i}.png'
            data=p.read_bytes()
            assert hashlib.sha256(data).hexdigest()==sha
            mat=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            assert mat.shape==(2400,3840,3)
            cls.raw.append(mat)
            frame=sv.as_canvas(mat)
            cls.canvases.append(frame)
            obj=v.inspect(frame)
            obj._source_mono=100.+i
            obj._source_frame=weakref.ref(frame)
            cls.views.append(obj)

    def setUp(self):
        self.key,self.run,self.cp=stage('up')
        self.paths=[ROOT/'fixtures'/'screenshots'/(k+'.png')for k in SHAS]
        frames={id(f):mat for f,mat in zip(self.canvases,self.raw)}
        self.io=NS(input_serial=388,owns_input=True,manual_wait=False,directory=ROOT/'fixtures',
                   adapter=NS(landscape=True),native_for=lambda f:frames.get(id(f)))
        self.e=NS(io=self.io,vision=self.vision,_stage=sl.Engine._stage,cycle_id='run',
                  zoom_pending=False,skill_return=False,pending_sweep=None,
                  camera=NS(path=Path('cam.json'),env=dict(scene="greengrass_isle")))
        self.record={p:(p,im)for p,im in zip(self.paths,self.raw)}
        self.record["old"]=(Path("old"),None)
        self.pre=(101.,self.raw[1])

    def prove(self):
        with patch.object(sf,'image_record',side_effect=self.record.get):
            return sf.retained_origin(self.e,self.run,self.cp,self.key,'up',self.paths,
                         (self.views[0],self.views[2],self.views[3]),self.pre,388)

    def test_real_499_trigger_is_only_a_veto_on_losing_old_edge(self):
        v=self.vision
        self.assertEqual('UNKNOWN',v.motion(self.views[0],self.views[3],'up'))
        old=[a.motion_mask.copy() for a in self.views]
        state=copy.deepcopy(self.cp)
        proof=self.prove()
        self.assertEqual(len(proof['pairs']),6)
        self.assertEqual({'down':-2154},sf.preserve_origin(self.e,self.run,self.cp,self.key,'up',proof))
        self.assertEqual(state,self.cp)
        self.assertEqual(self.run['attempts'][self.key],7)
        self.assertFalse(self.run['direction_stages'])
        self.assertIsNone(v.last_shift)
        for v,mask in zip(self.views,old):self.assertTrue(np.array_equal(mask,v.motion_mask))

    def test_no_repeated_substitute_or_missing_photos(self):
        for index in range(4):
            with patch.dict(self.record,{self.paths[index]:None}):
                self.assertIsNone(self.prove())
        self.paths[3]=self.paths[2]
        self.assertIsNone(self.prove())

    def test_actual_dispatch_not_planning_substitute(self):
        self.pre=(101.,self.raw[0])
        self.assertIsNone(self.prove())
        self.pre=(99.,self.raw[1])
        self.assertIsNone(self.prove())

    def test_reject_one_conflicting_link(self):
        for item in (None,dict(dx=0,dy=5,scale=1,inliers=38),dict(dx=0,dy=0,scale=1.02,inliers=41)):
            with patch.object(sf,'_fixed_link',return_value=item):
                self.assertIsNone(sf._tag_still(self.vision,self.views,self.raw,'up'))

    def test_reject_moving_or_missing_original_landmarks(self):
        for value in ((0,-4),None):
            with patch.object(self.vision,'_landmark_shift',return_value=value):
                self.assertIsNone(sf._tag_still(self.vision,self.views,self.raw,'up'))

    def test_identical_frames_and_unverified_camp(self):
        v=self.views
        self.assertIsNone(sf._tag_still(self.vision,[*v[:3],v[2]],self.raw,'up'))
        with patch.object(v[-1],"camp",False):
            self.assertIsNone(sf._tag_still(self.vision,v,self.raw,'up'))
        with patch.object(v[0],"top_overlay",True):
            self.assertIsNone(sf._tag_still(self.vision,v,self.raw,'up'))
