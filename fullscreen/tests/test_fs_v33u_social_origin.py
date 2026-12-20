"""F.42 same default after confirmed social research. No real input / state."""
import copy,unittest
from unittest.mock import patch
import test_fs_v33u_return as base
import sleep_field as sf

class SocialOrigin(unittest.TestCase):
    edit=base.Returned.edit
    release=base.Returned.release
    restore=base.Returned.restore

    def setUp(self):
        self.enterContext(patch.object(sf.guard,'adb',base.deny))
        self.enterContext(patch.object(sf.guard,'atomic_json',base.deny))
        self.enterContext(patch.object(sf.guard,'run_image',side_effect=lambda p:p))
        self.reset_case()

    def reset_case(self):
        base.Returned.reset_case(self)
        self.run.update(social_due=False,social_slot="02",social_result=dict(at='06',result='REWARD_CONFIRMED',evidence='receipt'))
        self.receipt=self.run['social_result']
        self.e.token="current"
        self.e.camp_return_reason="社群研究"
        self.cp.update(last_stage='reframe-bubble-help',reframe_stage=dict(stage=self.assert_choice,count=1),
                   intent=dict(kind='social',phase='RETURN_MENU',next='CAMP',point=[1911,2316]),
                   social_phase='FINISHED',social_process='current',social_opened_at='05')
        self.schedule=dict(pending_slot=None,last_attempt_slot="02",last_attempt_at="04",attempts=1,
                           result="RETURN_PENDING",receipt=copy.deepcopy(self.receipt))
        self.account=dict(social_schedule=self.schedule,bag_events={})
        self.io.input_serial=525

    def finish(self):
        self.schedule.update(last_success_slot="02",last_success_at="08",result="REWARD_CONFIRMED",
                             last_receipt=self.schedule.pop("receipt"),camp_evidence="camp")
        self.cp['intent']=None

    def test_receipt_then_two_new_views_restore_only_distance(self):
        before=copy.deepcopy((self.run,self.account,self.cp['intent']))
        self.release()
        self.assertEqual(before,(self.run,self.account,self.cp['intent']))
        self.assertFalse(self.cp.get("green_edge_link"))
        self.assertNotIn('target_origin',self.cp)
        self.finish()
        before=copy.deepcopy((self.run,self.account))
        with patch.object(sf,'image_record',side_effect=lambda v:(base.Path('screenshots')/v,None)):
            msg=self.restore()
        self.assertIsNotNone(msg)
        self.assertIn("社群",msg)
        self.assertEqual((self.run,self.account),before)
        self.assertAlmostEqual(self.cp['edges']['up'],676.4*base.sl.geo.VIRTUAL_SCALE[1])
        self.assertEqual(self.cp['green_origin_proof']['fit']['method'],'same_default_after_social')
        self.assertTrue(self.cp['green_motion_debt'])
        self.assertEqual(self.io.input_serial,525)
        self.assertEqual(len(self.run['direction_stages']),1)
        self.assertFalse(self.e._crossed_from_opposite(self.cp,'down'))

    def test_same_verified_stage_needs_no_auxiliary_reframe(self):
        self.cp['last_stage']=self.assert_choice
        self.cp.pop('reframe_stage')
        self.release()
        self.finish()
        with patch.object(sf,'image_record',side_effect=lambda v:(base.Path('screenshots')/v,None)):
            self.assertIn("社群",self.restore())

    def test_pending_not_usable_and_one_attempt_only(self):
        self.release()
        self.assertFalse(self.cp.get('green_edge_link'))
        self.assertIsNone(self.restore())
        self.assertFalse(getattr(self.e,'_social_origin_candidate',None))
        self.finish()
        self.assertIsNone(self.restore())
        self.assertFalse(self.cp.get('edges'))

    def test_require_exact_profile_run_and_return_transition(self):
        for key,name,bad in [
             ('run','social_interruption',{'lost':True}),('run','segment_index',9),('run','social_due',True),
             ('run','run_id','other'),('run','completed_laps',1),('run','cmd_owner','other'),
             ('cp','social_process','other'),('cp','social_phase','CAMP'),('cp','social_cleanup',True),
             ('cp','pending_sweep',{'tap':'x'}),('cp','green_motion_debt',{'stage':'old'}),
             ('cp','wait_stage',{'active':True}),('cp','screen_recovery',{'reloading':True}),
             ('cp','game_reentry',{'phase':'LOADING'}),('cp','unknown',1),
             ('cp','retry_event',True),('cp','pokemon_reload',{'phase':'CAMP'}),('cp','acquisition',True),
             ('cp','intent',None),('cp','intent',{'kind':'social','phase':'ACK','next':'CAMP'}),
             ('cp','intent',{'kind':'ingredient','phase':'RETURN_MENU','next':'CAMP'}),
             ('schedule','attempts',2),('schedule','last_attempt_slot','01'),('schedule','result','FAILED'),
             ('schedule','receipt',{}),('receipt','result','NO_NEW_RESEARCH'),
             ('cp','social_opened_at','03'),('cp','manual_recovery',{'phase':'WAITING'}),
             ('local','mode','adjusted'),('local','key','other'),('link','local_scope',None),
             ('link','run','earlier'),('link','stage','patrol:lap-1-up'),('link','side','down'),
             ('link','returned',{'via':'earlier'}),('check','match',[]),('check','inputs',501),
             ('check','default_reference',False),('check','version','other'),('check','key','other'),
             ('account','active_bag_event_id','busy')]:
            with self.subTest(key=key,name=name):
                self.reset_case()
                getattr(self,key)[name]=bad
                self.release()
                self.assertFalse(getattr(self.e,'_social_origin_candidate',None))
                self.assertNotIn('green_edge_link',self.cp)
                self.assertFalse(self.cp.get('edges'))

    def test_wrong_scope_or_no_closed_evidence(self):
        for key,name,bad in [
             ('cp','reframe_stage',{'stage':'patrol:lap-4-down','count':1}),
             ('cp','reframe_stage',{'stage':self.assert_choice,'count':0}),
             ('cp','last_motion','UNKNOWN'),('cp','last_stage','recheck-feet'),
             ('cp','intent',{'kind':'social'}),('cp','green_motion_debt',{'stage':'other'}),
             ('schedule','last_success_slot','01'),('schedule','receipt',{'still':'pending'}),
             ('schedule','last_receipt',{}),('schedule','result','FAILED'),('schedule','camp_evidence','receipt'),
             ('schedule','last_success_at','06'),('schedule','pending_slot','09'),('schedule','attempts',2),
             ('run','segment_index',8),('run','cmd_owner','other'),('run','social_slot','other'),
             ('row','evidence',['changed']),('row','lap',3),('row','help_checked',False),
             ('edge','at','later'),('edge','gesture',None),('account','active_bag_event_id','other')]:
            with self.subTest(key=key,name=name):
                self.reset_case()
                self.release()
                self.finish()
                getattr(self,key)[name]=bad
                with patch.object(sf,'image_record',return_value=(base.Path('sample'),None)):
                    self.assertIsNone(self.restore())
                self.assertFalse(self.cp.get('green_origin_proof'))
                self.assertFalse(self.cp.get('edges'))

    def test_missing_or_corrupt_camp_or_receipt(self):
        for which in ("camp","receipt"):
            self.reset_case()
            self.release()
            self.finish()
            with patch.object(sf,'image_record',side_effect=lambda f:None if f==which else (f,None)):
                self.assertIsNone(self.restore())
                self.assertFalse(self.cp.get('edges'))

    def test_require_two_new_frames_and_terrain(self):
        for missing in ('fit','verified','stationary','terrain'):
            with self.subTest(missing=missing):
                self.reset_case()
                self.release()
                self.finish()
                with patch.object(sf,'image_record',return_value=(base.Path('screenshots/pic'),None)):
                    self.assertIsNone(self.restore(**{missing:False}))
                self.assertFalse(self.cp.get('green_motion_debt'))
                self.assertFalse(self.cp.get('edges'))

    def test_revalidate_scope_control_and_receipt_at_commit(self):
        for alter in (lambda:self.schedule.update(last_receipt={}),lambda:self.schedule.update(camp_evidence='other'),
                      lambda:self.schedule.update(last_success_at='09'),lambda:self.cp.update(intent={'kind':'help'}),
                      lambda:self.run.update(segment_index=6),lambda:self.cp.update(unknown=1),
                      lambda:self.row.update(evidence=['other']),lambda:self.cp.update(social_process='someone'),
                      lambda:setattr(self.io,'manual_wait',True),lambda:setattr(self.io,'owns_input',False),
                      lambda:setattr(self.io,'input_serial',526),lambda:setattr(self.e,'token','someone')):
            self.reset_case()
            self.release()
            self.finish()
            with patch.object(sf,'image_record',return_value=(base.Path('screenshots/pic'),None)):
                self.assertIsNone(self.restore(on_check=alter))
            self.assertFalse(self.cp.get('edges'))
            self.assertFalse(self.cp.get('green_origin_proof'))

    def test_cannot_reuse_origin_or_social_evidence(self):
        for old in ('confirmed-top','receipt','camp'):
            with self.subTest(old=old):
                self.reset_case()
                self.release()
                self.finish()
                self.io.evidence.side_effect=[old,'new-b']
                with patch.object(sf,'image_record',return_value=(base.Path('screenshots/pic'),None)):
                    self.assertIsNone(self.restore())
                self.assertFalse(self.cp.get('green_motion_debt'))
                self.assertFalse(self.cp.get('edges'))
