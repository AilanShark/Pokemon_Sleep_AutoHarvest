"""Partial end-of-cycle recognition. Simulated clocks, genuine body pixels."""
from types import SimpleNamespace as NS
import copy
import hashlib
from unittest.mock import Mock, patch
import weakref
import unittest

import cv2
import numpy as np
from test_fs_v35_observations import ROOT, ob, sp, sv, geo, sl
from test_fs_v35_fragments import SHOTS


def pixels(name):
    base=ROOT.parents[1] if ROOT.parent.name=='backup' else ROOT
    f=next(x for d in ("patrol_data/runs","PMSleep_runs_archive","patrol_data/runs_archive")
           if (x:=base/d/SHOTS/(name+'.png')).is_file())
    assert f.resolve()==f
    data=f.read_bytes()
    assert hashlib.sha256(data).hexdigest()==name
    raw=cv2.imdecode(np.frombuffer(data,np.uint8),1)
    return cv2.resize(sv.as_canvas(raw),geo.WORK,interpolation=cv2.INTER_AREA)


class PairedReturn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=pixels("f4869fabb88aeb82ac253bb5a0a4fc2db81082c70c1f8a5fc36395e57d4344f9")
        cls.b=pixels("213035c6d241516d797bc7cf78a3ab538357b0a354c07a43a218e6307ca2d17b")
        cls.a.setflags(write=False)
        cls.b.setflags(write=False)

    def setUp(self):
        self.io=NS(manual_wait=False,owns_input=True,input_serial=30,evidence=Mock(return_value='test'),
                   adapter=NS(actual=(2304,1440)))
        self.book=ob.Observations(self.io)
        self.book._record=Mock()
        self.engine=sl.Engine.__new__(sl.Engine)
        self.engine.latest_input_serial=30
        self.engine.observations=self.book
        self.engine.io=self.io
        self.engine.vision=NS(_home_roles=Mock(return_value={'snorlax':True}))
        self.engine.cycle_id='test'
        self.engine._collect_stationary=Mock(return_value=True)
        def view(im,when):
            v=sv.View(True,image=im,home=False,home_snorlax=True,hud_verified=True,
                      scene_key='greengrass_isle',scene_status='CAMP_READY')
            v._source_frame=weakref.ref(im)
            v._source_mono=when
            v._field_camera=(1.,{})
            return v
        self.first=view(self.a,100)
        self.last=view(self.b,101)
        self.last._stationary_ref_id=id(self.first)
        self.last.stage_timing={'pixel_stationary':True}
        self.first._field_actors=sp.describe(self.first,1.,(2304,1440))
        self.book.recent=(self.first.scene_key,'test',100,self.first._field_actors)
        self.run=dict(completed_laps=4,lap_evidence=[1,2,3,4],direction_stages=list(range(8)))
        self.engine._complete=Mock(return_value='proof')

    def direct(self):
        with patch.object(ob.time,'monotonic',return_value=102):
            return self.book.home_pair(self.engine,self.first,self.b,self.last)

    def test_two_current_photos_only_within_live_time_gate(self):
        self.assertEqual(self.direct(),'沙奈朵')
        self.assertEqual(self.engine.vision._home_roles.call_count,2)
        self.assertEqual(self.book._record.call_args.args[0],'return_pair')
        self.first._source_mono=54.14
        self.assertIsNone(self.direct())
        self.assertEqual(self.book._record.call_count,1)

    def test_refuses_after_input_or_manual_hold_and_missing_owner(self):
        for key,value in (('input_serial',31),('manual_wait',True),('owns_input',False)):
            with self.subTest(key=key),patch.object(self.io,key,value):
                self.assertIsNone(self.direct())
        self.engine.cycle_id='another'
        self.assertIsNone(self.direct())
        self.io.evidence.assert_not_called()

    def test_requires_both_snorlax_and_matching_ground_and_photos(self):
        for key,value in (('top_overlay',True),('camp',False),('home_snorlax',False),
                          ('observed_drops',('item',)),('targets',('target',)),
                          ('unresolved_bubbles',('bubble',)),('scene_key','taupe_hollow'),
                          ('_source_frame',weakref.ref(self.a)),('image',self.a)):
            with self.subTest(field=key),patch.object(self.last,key,value):
                self.assertIsNone(self.direct())
        self.engine.vision._home_roles.side_effect=[{'snorlax':True},{'snorlax':False}]
        self.assertIsNone(self.direct())
        self.engine._collect_stationary.return_value=False
        self.assertIsNone(self.direct())
        self.io.evidence.assert_not_called()

    def test_no_fragment_or_multiple_body_bypass(self):
        for k in ('occluded','clipped'):
            q=copy.deepcopy(self.first._field_actors[0]);q[k]=True
            self.assertFalse(self.book._home_body(q))
        current=sp.describe(self.last,1.,(2304,1440))
        with patch.object(sp,'describe',return_value=current+current):
            self.assertIsNone(self.direct())
        self.io.evidence.assert_not_called()

    def test_only_final_route_with_no_outstanding_action(self):
        e=self.engine
        e._complete.return_value='verified'
        with patch.object(self.book,'home_pair',return_value='沙奈朵') as confirm:
            result=e._return_home(self.first,self.b,self.last,self.run,{'pending_drops':[dict(unlocated=True)]})
            self.assertIn('沙奈朵',result)
            e._complete.assert_called_once_with(self.b,self.last)
            confirm.assert_called_once()
            e._complete.reset_mock()
            confirm.reset_mock()
            class Reobserve(Exception):
                pass
            e._update=Mock(side_effect=Reobserve())
            for run,cp in [(dict(self.run,completed_laps=3),{}),(dict(self.run,direction_stages=[1]*7),{}),
                           (dict(self.run,social_due=True),{}),(self.run,{'pending_drops':[dict(state='SEEN')]}),
                           (self.run,{'pending_sweep':{'test':1}}),(self.run,{'intent':{'kind':'tap'}})]:
                with self.assertRaises(Reobserve):
                    e._return_home(self.first,self.b,self.last,run,cp)
            e._complete.assert_not_called()
            confirm.assert_not_called()
