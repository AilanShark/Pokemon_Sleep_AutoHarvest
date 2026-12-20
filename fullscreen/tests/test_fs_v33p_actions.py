"""Offline interlocks for island camera actions. All output is in a temporary directory."""
from pathlib import Path
from contextlib import nullcontext
import copy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import sleep_camera as sc
import sleep_field as sf
import sleep_vision as sv
import sleep_geometry as geo
import sleep_loop as loop
import sleep_zoom
import island_initialize as init
import patrol_guard as guard

SCENE="greengrass_isle"
KEY="local.json"
ENV=dict(scene=SCENE,version="3.10.0",native=list(geo.NATIVE_SCREEN))
FIT=dict(scale=1.,dx=0.,dy=0.,inliers=94)


def frame(border=False):
    pt=(71,1200) if border else (1330,1200)
    x,y=pt
    helper=(x,920)
    item=sv.Target("berry","yacheberry",pt)
    v=sv.View(True,image=np.zeros(init.WORK,dtype=np.uint8),scene_key=SCENE,scene_status="CAMP_READY",
            hud_verified=True,helpers=(("shuckle",helper),),feet_regions=(("shuckle",helper,(x-174,1120,x+174,1235)),),
            sweep_block=np.zeros(init.WORK[:2],np.uint8),ground_mask=np.ones(init.WORK[:2],np.uint8)*255)
    v.image[1,1]=128
    row,col=round(y*1166/2916),round(x*1866/4666)
    v.sweep_block[row-3:row+4,col-4:col+4]=255
    v.blocked_sightings=(item,)
    return v


class Actions(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        self.data=self.root/"patrol_data"
        self.enterContext(patch.object(guard,"DATA",self.data))
        self.enterContext(patch.object(guard,"ROOT",self.root))
        self.enterContext(patch.object(sc,"STORE",self.data/"state/camera_v25"))
        self.e=e=loop.Engine.__new__(loop.Engine)
        self.cp=cp=dict(camera_key=KEY,position=[0,0],scene_key=SCENE,seek=None,
                        tracks=[dict(id="item-1",world=[1330,1200],kind="berry",label="yacheberry",state="PRESENT",attempts=2)],
                        pending_drops=[],social_phase='START')
        self.run=run=dict(status="ACTIVE",direction_stages=[],completed_laps=0,cmd_checkpoint=cp,cmd_owner="me")
        self.owner={}
        self.s={}
        self.now=12.5
        self.files=[]
        def ev(f,label):
            p=self.data/"runs/probe/screenshots"
            p.mkdir(exist_ok=True,parents=True)
            im=np.zeros(init.NATIVE,np.uint8)
            im[0,0]=len(self.files)+1
            raw=cv2.imencode('.png',im,[cv2.IMWRITE_PNG_COMPRESSION,1])[1].tobytes()
            path=p/(guard.digest(raw)+".png")
            path.write_bytes(raw)
            self.files.append(path)
            return str(path)
        e.io=NS(input_serial=2,native_for=lambda f:np.zeros(init.NATIVE,np.uint8),owns_input=True,manual_wait=False,
                adapter=NS(landscape=True),evidence=ev,pokemon_reload_enabled=True,wait=Mock(),native_pinch=Mock())
        e.vision=NS()
        e.session_id="s"
        e.cycle_id="r"
        e.token="me"
        e.clock=lambda:self.now
        e.zoom_pending=False
        e.pending_sweep=None
        e.skill_return=None
        e.camera=NS(env=ENV,path=Path(KEY),target=False,data={"source":"pokemon-return"},measure=lambda x:FIT)
        e._state=lambda:(run,cp,self.owner)
        e.read=lambda:dict(runs={'r':run},sessions={'s':self.s})
        e._update=lambda:nullcontext((run,cp,self.owner,self.s))
        e._collect_stationary=Mock(return_value=True)
        e._bounded_wait=Mock(return_value="wait")
        e._record_screen=Mock()
        e._release_camera=Mock(return_value="released")
        self.enterContext(patch.object(init,"stationary_views",return_value=True))
        self.a=frame()
        self.b=frame()

    def safe(self):
        return sf.safe_context(self.e,self.run,self.cp,self.owner)

    def test_user_controls_and_wait_are_authoritative(self):
        self.assertTrue(self.safe())
        for file in ["control/PAUSE","control/STOP","control/USER_P","control/USER_Q","control/Q","state/protected_wait.json"]:
            q=self.data/file
            q.parent.mkdir(exist_ok=True,parents=True)
            q.write_bytes(b"mock-user")
            self.assertFalse(self.safe())
            self.assertEqual(q.read_bytes(),b"mock-user")
            q.unlink()  # only the isolated test marker
        self.e.io.manual_wait=True
        self.assertFalse(self.safe())
        self.e.io.manual_wait=False
        self.e.io.owns_input=False
        self.assertFalse(self.safe())
        self.e.io.native_pinch.assert_not_called()

    def test_busy_sweep_and_trade_or_due_social_are_not_gaps(self):
        for k in ("pending_sweep","intent","screen_recovery","pokemon_reload","game_reentry","zoom_required","retry_event","unknown"):
            self.cp[k]=True
            self.assertFalse(self.safe(),k)
            self.cp.pop(k)
        self.run['social_due']=True
        self.assertFalse(self.safe())
        self.run.pop("social_due")
        self.owner["social_schedule"]=dict(receipt="issued")
        self.assertFalse(self.safe())
        self.owner["social_schedule"]=dict(last_success_slot="2001-01-01T00:00")
        self.assertFalse(self.safe())
        self.owner.clear()
        self.owner.update(bag_events={"a":dict(sale_submission_status="SALE_UNCERTAIN")})
        self.assertFalse(self.safe())
        self.e.io.native_pinch.assert_not_called()

    def test_missing_or_moved_owner_is_not_station_evidence(self):
        self.assertEqual(sf.station_evidence(self.a,self.b,self.cp)["item"],"item-1")
        self.b.helpers+=self.b.helpers
        self.assertIsNone(sf.station_evidence(self.a,self.b,self.cp))
        self.b=frame()
        self.b.targets=self.b.blocked_sightings
        self.assertIsNone(sf.station_evidence(self.a,self.b,self.cp))
        self.b=frame()
        self.b.sweep_block[:]=0
        self.assertIsNone(sf.station_evidence(self.a,self.b,self.cp))
        self.b=frame()
        self.cp["tracks"][0]["unlocated"]=True
        self.assertIsNone(sf.station_evidence(self.a,self.b,self.cp))
        self.assertEqual(self.a.targets,())

    def test_not_a_trigger_without_a_failed_collection(self):
        for update in [dict(attempts=0),dict(world=[1800,1200]),dict(hud_verified=True),dict(state="DEPARTED")]:
            other=copy.deepcopy(self.cp)
            other["tracks"][0].update(update)
            self.assertIsNone(sf.station_evidence(self.a,self.b,other))
        self.cp["pending_drops"].append(dict(self.cp["tracks"][0],id='other'))
        self.assertIsNone(sf.station_evidence(self.a,self.b,self.cp))

    def station(self):
        return sf.maybe_reset_position(self.e,self.run,self.cp,self.owner,self.a,object(),self.b)

    def qualify(self):
        self.assertIsNone(self.station())
        self.now+=50
        self.assertIsNone(self.station())
        self.now+=45
        self.assertIsNone(self.station())  # same stage even after 90 seconds
        self.now+=8
        self.run["direction_stages"].append(dict(lap=1,direction="up"))
        return self.station()

    def test_station_rechecks_identity_and_reserves_once(self):
        self.assertIn("同一幫手",self.qualify())
        self.assertEqual(self.cp["station_reset"]["samples"],4)
        self.assertEqual(self.cp["pokemon_reload"]["phase"],"OPEN")
        self.assertTrue(self.cp["pokemon_reload"]["station"])
        self.assertIsNone(self.station())
        self.assertEqual(len(self.files),4)
        self.assertEqual(self.s['drop_reload_reserved_at'],self.cp["station_reset"]["at"])
        self.assertTrue(sf.safe_to_open_position(self.e,self.run,self.cp,self.owner,self.a,self.b))
        self.b.blocked_sightings=()
        self.assertFalse(sf.safe_to_open_position(self.e,self.run,self.cp,self.owner,self.a,self.b))
        event=self.e._pokemon_reload(1,self.a,2,self.b)
        self.assertIn("不開啟",event)
        self.assertNotIn("pokemon_reload",self.cp)
        self.assertEqual(self.cp["station_reset"]["status"],"CANCELLED_CHANGED")
        self.assertEqual(self.run["completed_laps"],0)

    def test_cooldown_survives_restart(self):
        self.s['drop_reload_reserved_at']=guard.now()
        self.assertIsNone(self.qualify())
        self.assertNotIn("pokemon_reload",self.cp)

    def test_same_item_must_remain_in_the_same_place(self):
        first=sf.station_evidence(self.a,self.b,self.cp)
        progress,_=sf.qualify_station(None,first,2,123)
        for update in [dict(world_body=[700,1100]),dict(world=[1315,1255]),dict(item='other'),dict(owner='new')]:
            next_,ok=sf.qualify_station(progress,dict(first,**update),3,278)
            self.assertFalse(ok)
            self.assertEqual(next_["samples"],1)

    def test_prior_drop_without_station_is_never_sent(self):
        self.cp['pokemon_reload']=dict(reason='上一循環留下 1 個未確認回收',phase='OPEN')
        result=self.e._pokemon_reload(1,self.a,2,self.b)
        self.assertIn("不重新開頁",result)
        self.assertNotIn("pokemon_reload",self.cp)
        self.assertEqual(len(self.cp["tracks"]),1)
        self.assertFalse(self.files)

    def test_station_return_clears_stale_points_not_stages(self):
        self.qualify()
        self.cp["pokemon_reload"]["phase"]="CAMP"
        self.e.events=NS(pokemon_reload=Mock(return_value=NS(kind="DONE")))
        self.e.registrations={}
        self.e._mark_camp_return=Mock()
        self.e._pokemon_reload(1,self.a,2,self.b)
        self.assertNotIn("pokemon_reload",self.cp)
        self.assertEqual(self.cp['station_reset']['status'],'RETURNED')
        self.assertTrue(self.cp['tracks'][0]['unlocated'])
        self.assertTrue(self.cp['zoom_required'])
        self.assertEqual(len(self.run["direction_stages"]),1)
        self.assertEqual(self.run["completed_laps"],0)
        self.assertEqual(self.owner,{})

    def plan(self):
        self.a,self.b=frame(True),frame(True)
        self.cp["last_stage"]="patrol:lap-1-up"
        sf.note_view(self.cp,self.a,FIT,sid=10)
        self.assertIsNone(sf.choice(self.run))
        self.cp["last_stage"]="patrol:lap-1-down"
        sf.note_view(self.cp,self.b,dict(FIT,dy=-170),sid=11)
        return sf.eligible_zoom(self.e,self.run,self.cp,self.owner,self.a,self.b)

    def test_no_zoom_by_missing_helper_or_bounce_alone(self):
        self.cp["last_stage"]="patrol:lap-1-up"
        sf.note_view(self.cp,self.a,FIT,sid=3)
        sf.motion_record(self.cp,"patrol:lap-1-up",3,1.7,True,bounce=100)
        self.assertIsNone(sf.choice(self.run))
        info=sf.report(self.run)
        self.assertEqual(info['observed_peak'],1)
        self.assertFalse(info['complete_coverage_proven'])
        self.assertEqual(info['bounce']['max'],100)
        self.assertEqual(info['checked_after_s']['n'],1)
        self.e.io.native_pinch.assert_not_called()

    def test_repeated_clipping_requires_live_recheck(self):
        plan=self.plan()
        self.assertEqual(plan['travel'],40)
        def eligible():return sf.eligible_zoom(self.e,self.run,self.cp,self.owner,self.a,self.b)
        self.b.blocked_sightings=()
        self.assertIsNone(eligible())
        self.b=frame(True)
        self.cp["seek"]="down"
        self.assertIsNone(eligible())
        self.cp['seek']=None
        self.e.pending_sweep={"must_collect":True}
        self.assertIsNone(eligible())
        self.e.pending_sweep=None
        self.e.camera.env=dict(ENV,scene="cyan_beach")
        self.assertIsNone(eligible())
        self.e.io.native_pinch.assert_not_called()

    def test_trial_rejects_reused_serial_and_same_stage(self):
        self.plan()
        a,b=self.cp["island_observations"]["border"]
        for k in ("stage","dy","serial"):
            old=b[k]
            b[k]=a[k]
            self.assertIsNone(sf.choice(self.run))
            b[k]=old
        a["clipped"]=b["clipped"]=42
        self.assertEqual(sf.choice(self.run)["travel"],28)

    def test_pinch_route_respects_both_masks_and_hud(self):
        a,b=self.a,self.b
        raw=self.e.io.native_for(1)
        mask=np.zeros(init.WORK[:2],np.uint8)
        with patch.object(sleep_zoom,"landscape_zoom_veto",return_value=mask):
            for d in (28,40):
                p,q=sf.pinch_route(self.e.vision,a,b,raw,d)
                self.assertEqual(p[0][0]+p[1][0],3840)
                self.assertEqual(q[0][0]+q[1][0],3840)
                self.assertEqual(q[0][0]-p[0][0],d)
                self.assertEqual(p[0][1],q[0][1])
                self.assertEqual(p[1][1],q[1][1])
            self.assertIsNone(sf.pinch_route(self.e.vision,a,b,raw,360))
            a.sweep_block[:]=255
            self.assertIsNone(sf.pinch_route(self.e.vision,a,b,raw,40))
            a.sweep_block[:]=0
            b.sweep_block[:]=255
            self.assertIsNone(sf.pinch_route(self.e.vision,a,b,raw,40))
            b.sweep_block[:]=0
            mask[:]=255
            self.assertIsNone(sf.pinch_route(self.e.vision,a,b,raw,40))

    def trial(self,exc=None):
        plan=self.plan()
        self.assertIsNotNone(plan)
        self.enterContext(patch.object(sleep_zoom,"landscape_zoom_veto",return_value=np.zeros(init.WORK[:2],np.uint8)))
        def pinch(f,start,end,*,recheck,require_fresh):
            self.assertEqual(self.cp['adjustment']['status'],'SENT_UNKNOWN')
            self.assertTrue(self.cp["intent"])
            self.assertEqual(self.s['last_field_adjustment']['status'],'SENT_UNKNOWN')
            self.assertTrue(callable(recheck))
            self.assertTrue(require_fresh)
            self.assertTrue(sf.check_reservation(self.e,self.cp["adjustment"]))
            self.run["social_due"]=True
            self.assertFalse(recheck(f))
            self.run["social_due"]=False
            self.e.vision.inspect=Mock(return_value=self.b)
            self.assertFalse(recheck(f))  # reused the same live object
            self.e.vision.inspect=Mock(return_value=frame(True))
            self.assertTrue(recheck(f))
            if exc:raise exc
            self.e.io.input_serial+=1
        self.e.io.native_pinch.side_effect=pinch
        return sf.zoom_step(self.e,self.run,self.cp,self.owner,self.a,object(),self.b,plan)

    def result(self,fit=FIT):
        with patch.object(sf,"compare_zoom",return_value=fit):
            return sf.zoom_result(self.e,self.run,self.cp,self.owner,self.a,object(),self.b,ENV)

    def test_receipt_is_saved_before_dispatch_and_no_blind_resend(self):
        self.assertIn("一次",self.trial())
        self.assertEqual(self.cp["adjustment"]["status"],'OBSERVE')
        self.assertIsNone(self.cp["intent"])
        self.assertIsNone(sf.choice(self.run))
        self.assertEqual(self.result(None),"wait")
        self.assertIn("未重送",self.result())
        self.assertIsNone(self.result())
        self.assertEqual(self.cp["adjustment"]["status"],'UNCHANGED')
        self.e.io.native_pinch.assert_called_once()

    def test_unknown_submission_has_no_retry_or_reverse(self):
        with self.assertRaises(TimeoutError):
            self.trial(TimeoutError())
        self.assertEqual(self.cp['adjustment']['status'],'SENT_UNKNOWN')
        self.assertIsNone(sf.choice(self.run))
        self.assertEqual(self.result(dict(FIT,scale=.92)),'wait')
        self.e.io.native_pinch.assert_called_once()

    def test_cancel_before_dispatch_preserves_previous_reservation(self):
        error=TimeoutError()
        error.input_not_sent=True
        with self.assertRaises(TimeoutError):
            self.trial(error)
        self.assertIsNone(self.cp["intent"])
        self.assertIsNone(self.s['last_field_adjustment'])
        self.assertEqual(self.cp['adjustment']['status'],'CANCELLED_BEFORE_INPUT')
        self.assertIsNone(sf.choice(self.run))

    def test_verified_gain_stores_a_new_pose_and_preserves_laps(self):
        self.trial()
        self.a,self.b=frame(False),frame(False)
        other=NS(path=Path("adjusted.json"))
        with patch.object(init,'ground_agrees',return_value=True),patch.object(sf,'from_observation',return_value=other) as bind:
            self.assertEqual(self.result(dict(FIT,scale=.92)),'released')
        self.assertEqual(bind.call_args.kwargs["kind"],"adjusted")
        self.assertEqual(self.cp["adjustment"]["status"],"MEASURED")
        self.assertIs(self.e.camera,other)
        self.assertEqual(self.run["direction_stages"],[])
        self.assertEqual(self.owner,{})

    def test_change_of_owner_prohibits_undo(self):
        self.trial()
        self.e.token="replacement"
        self.assertEqual(self.result(dict(FIT,scale=.92)),"wait")
        self.e.io.native_pinch.assert_called_once()

    def test_protected_one_shot_rollback_then_verify(self):
        self.trial()
        f,start,end=self.e.io.native_pinch.call_args.args
        self.e.io.native_pinch.side_effect=None
        self.assertIn("還原",self.result(dict(FIT,scale=.92)))
        _,again,back=self.e.io.native_pinch.call_args.args
        self.assertEqual((again,back),(end,start))
        self.assertEqual(self.cp["adjustment"]["status"],"UNDO_SENT")
        self.assertEqual(self.result(dict(FIT,scale=.92)),"wait")
        self.assertIn("還原後",self.result())
        self.assertEqual(self.cp["adjustment"]["status"],"RESTORED")
        self.assertEqual(self.e.io.native_pinch.call_count,2)
        self.assertEqual(self.run["completed_laps"],0)

    def test_no_undo_under_user_control_or_while_work_is_owed(self):
        self.trial()
        for field in ("manual_wait","pending_sweep","social_due"):
            if field=="manual_wait":
                self.e.io.manual_wait=True
            if field=="pending_sweep":
                self.cp["pending_sweep"]=True
            if field=="social_due":
                self.run["social_due"]=True
            self.assertEqual(self.result(dict(FIT,scale=.92)),"wait")
            self.e.io.manual_wait=False
            self.run["social_due"]=False
            self.cp.pop("pending_sweep",None)
        self.e.io.native_pinch.assert_called_once()

    def test_five_distinct_observations_cannot_replace_endpoint_proof(self):
        labels=[(str(i),(400+i*700,1200)) for i in range(5)]
        for v in (self.a,self.b):
            v.helpers=labels
            v.feet_regions=[(k,pt,(pt[0]-110,1280,pt[0]+110,1440)) for k,pt in labels]
        for serial in range(2):
            sf.note_view(self.cp,self.b,FIT,sid=serial,prior=self.a)
        stats=sf.report(self.run)
        self.assertEqual(stats['five_verified_count'],2)
        self.assertFalse(stats['complete_coverage_proven'])
        self.assertIn('endpoints_incomplete',stats['limits'])
        self.assertIsNone(sf.choice(self.run))

    def test_forced_post_upload_capture_prevents_stale_field_pinch(self):
        import sleep_cmd as cmd
        phone=Mock(last_capture_at=9.9,manual_wait=False,owns_input=True,metrics={"inputs":0},input_serial=0)
        phone.adapter.android_display,phone.adapter.touch_device=6,"test-device"
        phone.adapter.pinch_command.return_value="FAKE_ONLY"
        phone.capture.return_value="new"
        verify=Mock(return_value=False)
        with (patch.object(cmd.time,"monotonic",return_value=10),patch.object(cmd,"verify_snapshot"),
              patch.object(cmd.guard,"owner_paths",return_value=[]),patch.object(cmd.guard,"adb") as adb,
              patch.object(cmd.subprocess,"run",return_value=Mock(returncode=0))):
            with self.assertRaises(cmd.FrameChanged):
                cmd.Phone._send_pinch_frames(phone,[b"only-test"],[],[],require_fresh=True)
            with self.assertRaises(cmd.FrameChanged):
                cmd.Phone._send_pinch_frames(phone,[b"only-test"],[],[],recheck=verify,require_fresh=True)
            self.assertFalse(any("FAKE_ONLY" in item.args for item in adb.call_args_list))
            verify.assert_called_once_with("new")
            self.assertEqual(phone.input_serial,0)
            verify.return_value=True
            cmd.Phone._send_pinch_frames(phone,[b"only-test"],[],[],recheck=verify,require_fresh=True)
            self.assertEqual(phone.capture.call_count,2)
            self.assertEqual(phone.input_serial,1)
            self.assertEqual(sum("FAKE_ONLY" in item.args for item in adb.call_args_list),1)

    def test_ambiguity_of_scene_does_not_grant_clearance(self):
        a,b=self.a,self.b
        self.assertIsNone(sf.corridor_support(a,NS(ground_mask=None)))
        a.ground_mask[:]=0
        self.assertEqual(sf.corridor_support(a,b),[0,0])
        self.assertFalse(sf.obstructed(a,b))
        self.assertFalse(sf.local_support(self.e.vision,a,b,{"corridors":[250,230]}))

    def test_observations_do_not_survive_camera_switch(self):
        self.plan()
        self.cp["camera_key"]="new.json"
        self.assertIsNone(sf.choice(self.run))
        sf.note_view(self.cp,self.a,FIT,prior=self.b,sid=12)
        self.assertEqual(len(self.cp["island_observations"]["border"]),1)
        self.assertIsNone(sf.choice(self.run))
        self.e.io.native_pinch.assert_not_called()

    def test_snapshot_distinguishes_unfinished_and_receipt(self):
        self.cp['sweeps']=[dict(sent=4,planned=4,result="INTERRUPTED",sent_per_row=[2,2]),
            dict(sent=5,planned=6,result="SENT",sent_per_row=[3,2])]
        self.run.update(started_at="2026-12-14T10:00:00+08:00",completed_at="2026-12-14T10:30:00+08:00",trigger_count=1)
        import json
        p=self.root/'saved.json'
        p.write_text(json.dumps({"run":self.run}),encoding="utf8")
        result=init.snapshot(self.root,p,1)
        self.assertEqual(result["two_rows_sent"],1)
        self.assertEqual(result["incomplete_sweeps"],1)
        self.assertEqual(result['distinct_hud_receipts'],0)
        self.assertEqual(result["two_rows_per_hour"],2.)
        self.assertFalse(result["input_authority"])
        self.assertFalse(result['complete_coverage_proven'])
        with self.assertRaises(ValueError):
            init.snapshot(self.root,p,2)


if __name__=='__main__':
    unittest.main()
