"""F.42, ISS-93: same defaults after one verified bag return, no actuator."""
import sys,copy,contextlib,unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import sleep_field as sf, sleep_loop as sl

def deny(*args,**kwargs):raise AssertionError('must not touch a device or live state')

class Returned(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sf.guard,'adb',deny))
        self.enterContext(patch.object(sf.guard,'atomic_json',deny))
        self.enterContext(patch.object(sf.guard,'run_image',side_effect=lambda p:p))
        self.reset_case()

    def reset_case(self):
        self.assert_choice='patrol:lap-1-down'
        self.source='confirmed-top'
        self.row=dict(lap=1,direction='up',evidence=[self.source],help_checked=True,candy_checked=True)
        self.run=dict(status='ACTIVE',purpose='patrol',run_id='test',completed_laps=0,direction_stages=[self.row],
                      cmd_owner='current',segment_index=5,attempts={self.assert_choice:3})
        self.edge=dict(evidence=self.source,at='01',camera_key='a.json',gesture=[[800,1200],[800,1550]])
        self.check=dict(scene='greengrass_isle',key='a.json',source='pokemon-return',default_reference=True,
                        version='3.10.0',inputs=525,at='07',match=[dict(scale=1.,dx=0.,dy=0.)]*2)
        self.link=dict(run='test',stage=self.assert_choice,side='up',source=self.source,origin_at='02',edge_at='01',
                       previous='a.json',current='b.json',local_scope=['current',5])
        self.local=dict(mode='observed',source='checked',key='b.json',at='03')
        self.cp=dict(last_motion='MOVED',last_stage=self.assert_choice,scene_key='greengrass_isle',camera_key='b.json',
                     zoom_required=True,position=[0.,0.],edges={},seek=None,unknown=0,field_binding=self.local,
                     green_edge_link=self.link,tracks=[dict(state='PRESENT')],pending_drops=[dict(state='SEEN')])
        self.tx=dict(quantity=11,basis='receipt',item='honey',before_used=800,after_used=789,after_capacity=800,at='05')
        self.event=dict(event_id='turn',sale_cycle='test',resolution_status='RESOLVED',sale_phase=None,
              sale_submission_status='CONFIRMED',sale_result_basis='receipt',post_exit_checked=True,
              below_cap_verified=True,completed_sales_count=1,total_sold_quantity=11,sale_item='honey',
              post_exit_check=dict(total_verified=True,used=789,capacity=800,item='honey'),
              opened_at='04',resolved_at='06',transactions=[self.tx])
        self.account={'bag_events':{'turn':self.event}}
        self.cam=NS(path=Path('a.json'),env=dict(scene='greengrass_isle',version='3.10.0'),target=False,turns={},
                  data=dict(source='pokemon-return',vertical=dict(up=self.edge)),wide_reference=object())
        self.cam.data.update(environment=self.cam.env,sha256="default")
        self.io=NS(owns_input=True,input_serial=525,adapter=NS(landscape=True),manual_wait=False,tap=deny,
                  swipe=deny,evidence=Mock(side_effect=['new-a','new-b']),native_for=lambda f:f)
        self.e=e=sl.Engine.__new__(sl.Engine)
        e.camera=self.cam
        e.cycle_id='test'
        e.io=self.io
        e._field_confirm=(None,None,None,None)
        e._update=self.edit
        e._state=lambda:(self.run,self.cp,self.account)
        e._record_screen=Mock()
        e._collect_stationary=Mock(return_value=True)
        e.zoom_pending=True
        e.camp_return_reason="選單／食材包包"
        e.skill_return=False
        e.pending_sweep=None

    @contextlib.contextmanager
    def edit(self):yield self.run,self.cp,self.account,{}

    def release(self):
        with patch.object(sf,'log_init',return_value=self.check):
            self.e._release_camera(self.cam,"test")
        return self.cp.get("green_edge_link")

    def test_record_survives_confirmed_same_return_only_as_hint(self):
        r,a=copy.deepcopy((self.run,self.account))
        link=self.release()
        self.assertIsNotNone(link)
        self.assertEqual(link['source'],self.source)
        self.assertEqual(link['current'],link['previous'])
        self.assertEqual(link['returned']['via'],'b.json')
        self.assertEqual(link['returned']['event'],'turn')
        self.assertFalse({'point','dy','position','gesture','plan','edge_y'}&set(link))
        self.assertEqual(self.cp["edges"],{})
        self.assertNotIn("target_origin",self.cp)
        self.assertTrue(all(t["unlocated"] for t in self.cp["tracks"]+self.cp["pending_drops"]))
        self.assertEqual((r,a),(self.run,self.account))
        self.io.evidence.assert_not_called()

    def test_reject_other_stages_sources_or_accounts(self):
        cases=[('edge','at','00'),('edge','camera_key','other'),('edge','evidence','new'),
               ('edge','gesture',None),('row','evidence',['other']),('row','candy_checked',False),
               ('row','direction','down'),('run','status','PAUSED'),('run','segment_index',6),
               ('run','completed_laps',1),('run','purpose','other'),('run','cmd_owner','other'),
               ('cp','scene_key','taupe_hollow'),('cp','pending_sweep',{'label':'helper'}),
               ('cp','intent',{'kind':'help'}),('cp','last_vertical_path',[[12,0],[12,19]]),
               ('cp','green_motion_debt',{'stage':self.assert_choice}),('cp','unknown',1),
               ('cp','seek','down'),('cp','manual_recovery',{'phase':'WAITING'}),
               ('check','inputs',524),('check','key','x'),('check','source','live-adjusted'),
               ('check','default_reference',False),('check','match',[]),('check','version','another'),
               ('local','mode','adjusted'),('local','at','08'),('local','key','x'),
               ('link','current','other'),('link','previous','other'),('link','stage','patrol:lap-2-up'),
               ('link','source','new'),('link','run','wrong'),('link','side','down'),
               ('link','returned',{'via':'past'}),('link','local_scope',None),
               ('event','sale_cycle','unknown'),('event','resolved_at','09'),
               ('event','sale_submission_status','UNVERIFIED'),('event','below_cap_verified',False),
               ('event','sale_phase','RETURN'),('event','sale_result_basis','audit'),
               ('event','completed_sales_count',2),('event','transactions',[]),
               ('tx','quantity',1),('tx','item','wrong'),('tx','after_used',800)]
        for field,k,bad in cases:
            with self.subTest(field=field,key=k):
                self.reset_case()
                getattr(self,field)[k]=bad
                self.assertIsNone(self.release())

    def test_no_manual_control_or_extra_event(self):
        for subject,k,bad in [('e','camp_return_reason','社群研究'),('e','camp_return_reason','寶可夢頁面'),
                 ('e','skill_return',True),('e','pending_sweep',{'track':'p'}),
                 ('io','owns_input',False),('io','manual_wait',True),('cam','target',True)]:
            with self.subTest(k=k):
                self.reset_case()
                setattr(getattr(self,subject),k,bad)
                self.assertIsNone(self.release())
        self.reset_case()
        self.account['bag_events']['second']=dict(self.event,event_id='second')
        self.assertIsNone(self.release())

    def restore(self, fit=True, verified=True, stationary=True, terrain=True, on_check=None):
        a=np.ones((8,8),np.uint8)
        b=a+1
        x,y=NS(_source_frame=lambda:a),NS(_source_frame=lambda:b)
        source=copy.deepcopy(self.cam.data)
        via=dict(source="live-observed",sha256="checked",environment=self.cam.env,at='03')
        def profile(k):return (source if k=='a.json' else via,None)
        def verify(*args):
            if on_check:on_check()
            return verified
        self.e._collect_stationary.return_value=stationary
        with patch.object(sf,'usable',return_value=True),patch.object(sf,'_green_record',side_effect=profile),\
             patch.object(sf,'verify_origin_pair',side_effect=verify),patch.object(sf,'steady_sweep_ground',return_value=terrain),\
             patch.object(sf,'cross_scale_origin',side_effect=deny),\
             patch.object(sf.camera,'greengrass_offset',return_value=dict(dy=-676.4)if fit else None)as compare:
            x.scene_key=y.scene_key='greengrass_isle'
            result=self.e._restore_green_origin(x,b,y,self.run,self.cp,self.assert_choice,'down')
            if fit and result:
                self.assertIs(compare.call_args.args[2],a)
                self.assertIs(compare.call_args.args[3],b)
                self.assertEqual(compare.call_args.args[1],self.source)
            return result

    def test_needs_direct_and_center_pair_and_new_motion(self):
        self.release()
        before=copy.deepcopy((self.run,self.account))
        self.assertIn("不計圈",self.restore())
        self.assertEqual(before,(self.run,self.account))
        q=self.cp
        self.assertNotIn('green_edge_link',q)
        self.assertAlmostEqual(q['edges']['up'],676.4*sl.geo.VIRTUAL_SCALE[1])
        self.assertEqual(set(q["edges"]),{'up'})
        self.assertEqual(q['green_origin_proof']['frames'],['new-a','new-b'])
        self.assertEqual(q["position"],[0,0])
        self.assertFalse(self.e._crossed_from_opposite(q,'down'))
        for key,d,delta in [('other','down',-601),(self.assert_choice,'up',501),(self.assert_choice,'down',-1)]:
            self.e._confirm_green_motion(q,key,d,(0,delta))
            self.assertFalse(self.e._crossed_from_opposite(q,'down'))
        self.e._confirm_green_motion(q,self.assert_choice,'down',(0,-601))
        self.assertTrue(self.e._crossed_from_opposite(q,'down'))
        self.assertEqual(self.run['completed_laps'],0)
        self.assertEqual(len(self.run['direction_stages']),1)

    def test_fail_closed_before_and_after_pair(self):
        for bad in ['fit','verified','stationary','terrain']:
            with self.subTest(bad=bad):
                self.reset_case()
                self.release()
                self.assertIsNone(self.restore(**{bad:False}))
                self.assertFalse(self.cp['edges'])
                self.assertNotIn('green_origin_proof',self.cp)
        for n,alter in enumerate([lambda:self.tx.update(quantity=1),lambda:self.event.update(resolved_at='other'),
                      lambda:self.cp.update(unknown=1),lambda:self.run.update(segment_index=99),
                      lambda:self.cp['edge_evidence'].update(up='other'),lambda:setattr(self.io,'owns_input',False),
                      lambda:setattr(self.io,'input_serial',526),lambda:setattr(self.io,'manual_wait',True)]):
            with self.subTest(n=n):
                self.reset_case()
                self.release()
                self.assertIsNone(self.restore(on_check=alter))
                self.assertFalse(self.cp['edges'])
                self.assertNotIn('green_origin_proof',self.cp)
