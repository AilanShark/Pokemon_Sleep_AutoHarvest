"""Skill zoom tests: no Android I/O, no control/state files, no real-time waits."""
import contextlib
import datetime as dt
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch,Mock

import sleep_camera as ca
import sleep_events as ev
import sleep_field as field
import sleep_loop as sl
import sleep_skill_zoom as zoom


def disabled(*args,**kw):
    raise AssertionError("not authorized outside the fixture")


def fit(scale=1.,x=0.,y=0.):
    return dict(scale=scale,dx=x,dy=y,inliers=64)


class ScaleTests(unittest.TestCase):
    def test_projection_cap_is_not_a_trigger(self):
        self.assertFalse(zoom._worse(fit(),fit(1.067),fit(1.067)))
        self.assertFalse(zoom._worse(fit(1.2),fit(1.14),fit(.95)))
        self.assertFalse(zoom._worse(fit(1.10),fit(1.111),fit(1.01)))
        self.assertFalse(zoom._worse(fit(1.052),fit(1.125,112.),fit(1.07)))
        self.assertTrue(zoom._worse(fit(1.05853,-.3,786.6),fit(1.12514,240.1,1043.5),fit(1.06241,240.2,207.3)))
        self.assertTrue(zoom._worse(fit(1.12541,242.,285.),fit(1.20077,256.4,305.),fit(1.06688,.5,.4)))

    def test_both_directions_must_agree(self):
        for b in (None,fit(.95),fit(1.,9),fit(1.,0,11),fit(float("nan")),dict(fit(),inliers=20)):
            with patch.object(ca,"register",side_effect=[fit(),b]):
                self.assertIsNone(zoom._link(1,2))
        with patch.object(ca,"register",side_effect=[fit(1.125),fit(1/1.125)]):
            self.assertEqual(1.125,zoom._link(1,2)["scale"])

    def test_unverified_first_visit_blocks_new_cycle(self):
        now="2026-12-14T23:33:00+08:00"
        visit=dict(state="RETURNED",run="a",at="2026-12-14T22:02:00+08:00")
        x={"skill_zoom_visit":visit}
        for status in ("RESERVED","SENT_UNKNOWN","RETURNED","UNVERIFIED","damaged",None):
            visit.update(state=status)
            self.assertTrue(zoom.locked(x,dict(run_id="b"),now))
        visit["state"]="VERIFIED"
        self.assertTrue(zoom.locked(x,dict(run_id="a"),now))
        self.assertFalse(zoom.locked(x,dict(run_id="b"),now))
        for boundary in ("2026-12-14T23:03:01+08:00",None,"malformed"):
            visit["at"]=boundary
            self.assertTrue(zoom.locked(x,dict(run_id="b"),now))

    def test_not_even_one_millisecond_early(self):
        # v35e-03 (F.70): the gate equals the fixed 30 s program-error window.
        self.assertEqual(zoom.WAIT, 30.)
        for value,valid in ((29.999,False),(30.,True),(120.,True),(420.1,False)):
            e=NS(_skill_zoom_waiting=("ack",10.))
            with patch.object(zoom.time,"monotonic",return_value=10.+value):
                zoom.protection_finished(e)
                self.assertEqual(valid,bool(e._skill_zoom_resume))
                self.assertIsNone(e._skill_zoom_waiting)


    def test_no_wait_marker_from_a_dynamic_or_invalid_attribute(self):
        for value in (Mock(),[],None,(),("ack",),("",5.),("ack","0"),("ack",float('nan'))):
            fake=Mock()
            fake._skill_zoom_waiting=value
            zoom.protection_finished(fake)
            self.assertIsNone(fake._skill_zoom_resume)
        fake=Mock()
        zoom.protection_finished(fake)
        self.assertIsNone(fake._skill_zoom_resume)

class VisitTests(unittest.TestCase):
    def setUp(self):
        self.now=dt.datetime(2026,12,14,22,30,tzinfo=dt.timezone(dt.timedelta(hours=8)))
        self.tick=200.
        self.s=NS()
        self.io=NS(adapter=NS(landscape=True),input_serial=14,pokemon_reload_enabled=True,manual_wait=False,owns_input=True,
                   tap_native=Mock(),tap=disabled,wait=lambda t:None,evidence=lambda f,tag:f,
                   profile={"model":"SM-A546E","game_version":{"name":"3.10.0"}})
        self.env=ca.environment("greengrass_isle",self.io.profile)
        def button(frame,phase,camp_ready=False):
            if phase=="OPEN":
                return ev.EventStep("TAP",(123,2100),"PAGE",native=True)
            if phase=="PAGE":
                return ev.EventStep("TAP",(456,2200),"CAMP",native=True)
            return ev.EventStep("DONE")
        self.e=e=sl.Engine(NS(),self.io,state_edit=disabled,state_read=disabled,
                             events=NS(pokemon_reload=button),auto_zoom=False)
        self.session={}
        self.owner={"bag_events":{}}
        self.run=dict(run_id="run",session_id="ss",completed_laps=2,status="ACTIVE",direction_stages=[1,2,3,4])
        self.z=dict(track="abc",tap_ack="ack",source="before",state="WAIT_PROTECTION",
                    actor="sceptile",env=self.env,run="run",serial=14,timeout=self.stamp(-132),
                    binding=dict(key="default"),proof=["one","two"],caption="caption",post=[fit(1.125)]*2)
        self.cp=dict(scene_key="greengrass_isle",tracks=[dict(state="PRESENT")],pending_drops=[dict(state="UNKNOWN")],
                     position=[100,200],target_origin={"stage":"x"},skill_zoom=self.z,
                     sweep_rescans=[dict(track="abc",tap_ack="ack",source="before",
                      reason="暫停或停止：PROTECTED_REGION_UNCERTAIN：水平連點未送出，逾時",
                      checked_at=self.stamp(-1),kind="sweep_residual",result="RESCANNED_UNCONFIRMED")])
        self.run["cmd_checkpoint"]=self.cp
        e.cycle_id="run"
        e.session_id="ss"
        e._skill_zoom_token=("ack",self.tick-132.)
        e._state=lambda:(self.run,self.cp,self.owner)
        e.read=lambda:dict(sessions={"ss":self.session},runs={"run":self.run})
        e._record_screen=Mock()
        @contextlib.contextmanager
        def transaction():
            yield self.run,self.cp,self.owner,self.session
        e._update=transaction
        sandbox=tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        for fixture in (patch.object(sl.guard,"DATA",Path(sandbox.name)),patch.object(sl.guard,"now",side_effect=self.stamp),
                        patch.object(time,"monotonic",side_effect=lambda:self.tick),
                        patch.object(field,"usable",return_value=True)):
            fixture.start()
            self.addCleanup(fixture.stop)

    def stamp(self,offset=0):
        return (self.now+dt.timedelta(seconds=offset)).isoformat()

    def frames(self,name,camp=True):
        def obs(pic):
            return NS(camp=camp,targets=[],unresolved_bubble_points=[],reframe_bubbles=[],helpers=[],
                      observed_drops=[],_source_frame=lambda:pic)
        a,b=name+"-1",name+"-2"
        return a,obs(a),b,obs(b)

    def reserve(self,stable=True):
        _,a,f,b=self.frames("stable")
        with patch.object(zoom,"_recheck",return_value=[fit(1.125)]*2 if stable else None):
            return zoom.propose(self.e,self.run,self.cp,self.owner,a,f,b)

    def visit(self,which,steady=True):
        with patch.object(zoom,"_recheck",return_value=[fit(1.125)]*2 if steady else None):
            return self.e._pokemon_reload(*self.frames(which,which!="page"))

    def test_normal_return_two_nav_actions_no_old_targets_or_lap(self):
        self.assertTrue(self.reserve())
        self.assertFalse(self.reserve())
        self.io.tap_native.assert_not_called()
        self.visit("open")
        self.assertEqual("SENT_UNKNOWN",self.session["skill_zoom_visit"]["state"])
        self.assertEqual("PAGE",self.cp["pokemon_reload"]["phase"])
        self.visit("page")
        self.assertEqual("CAMP",self.cp["pokemon_reload"]["phase"])
        self.visit("camp")
        self.assertEqual("RETURNED",self.z["state"])
        self.assertTrue(self.cp["zoom_required"])
        self.assertEqual(2,self.io.tap_native.call_count)
        self.assertEqual([0,0],self.cp["position"])
        self.assertNotIn("target_origin",self.cp)
        self.assertNotIn("pending_sweep",self.cp)
        self.assertTrue(all(t["unlocated"]for t in self.cp["tracks"]+self.cp["pending_drops"]))
        self.assertEqual([1,2,3,4],self.run["direction_stages"])
        self.assertEqual(2,self.run["completed_laps"])
        self.assertEqual({},self.owner["bag_events"])
        self.assertTrue(zoom.locked(self.session,self.run,self.stamp()))
        _,a,f,b=self.frames("after")
        cam=NS(path=Path("default"),measure=lambda _:fit())
        a.image=b.image=None
        with patch.object(zoom,"_recheck",return_value=[fit(),fit()]):
            answer=zoom.outcome(self.e,cam,(a,f,b,self.env))
        zoom.finish(self.e,self.cp,self.session,answer)
        self.assertEqual("VERIFIED",self.session["skill_zoom_visit"]["state"])
        self.assertEqual(["after-1","after-2"],self.z["result"]["frames"])
        self.assertTrue(zoom.locked(self.session,self.run,self.stamp(2000)))
        self.assertFalse(zoom.locked(self.session,dict(run_id="another"),self.stamp(2000)))

    def test_if_impact_disappears_no_page_or_second_reservation(self):
        self.assertFalse(self.reserve(False))
        self.assertFalse(self.reserve(True))
        self.assertEqual("CANCELLED",self.z["state"])
        self.assertNotIn("pokemon_reload",self.cp)

    def test_input_or_caption_or_visit_changed(self):
        for field,value in (("serial",15),("run","other"),("tap_ack","other"),("timeout",self.stamp(-119))):
            with patch.dict(self.z,{field:value}):
                self.assertFalse(self.reserve())
        self.assertNotIn("skill_zoom_visit",self.session)

    def test_no_page_during_priority_task(self):
        for change in [dict(adjustment={"status":"OBSERVE"}),dict(station_reset=True),dict(pending_sweep=True),dict(zoom_required=True),dict(manual_recovery={"phase":"WAITING"}),
                       dict(intent=True),dict(game_reentry=True),dict(pokemon_reload={"phase":"PAGE"}),
                       dict(sweep_rescans=[]),dict(sweep_rescans=self.cp["sweep_rescans"]*2)]:
            with patch.dict(self.z),patch.dict(self.cp,change):
                self.assertFalse(self.reserve())
        for change in [dict(active_bag_event_id="active"),dict(social_schedule={"pending_slot":"23"})]:
            with patch.dict(self.z),patch.dict(self.owner,change):
                self.assertFalse(self.reserve())
        with patch.dict(self.z),patch.object(self.io,"manual_wait",True):
            self.assertFalse(self.reserve())
        with patch.dict(self.z),patch.object(self.io,"pokemon_reload_enabled",False):
            self.assertFalse(self.reserve())
        with patch.dict(self.z),patch.object(self.io,"owns_input",False):
            self.assertFalse(self.reserve())
        self.io.tap_native.assert_not_called()

    def test_protected_wait_and_user_controls_never_bypassed(self):
        for f in ("state/protected_wait.json","control/USER_P","control/PAUSE","control/Q","control/USER_Q","control/STOP"):
            with patch.dict(self.z):
                path=sl.guard.DATA/f
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open("x") as w:w.write("synthetic")
                self.assertFalse(self.reserve())
                self.assertEqual("synthetic",path.read_text())
                path.unlink()
        self.io.tap_native.assert_not_called()

    def test_unchecked_return_remains_blocked_across_run_change(self):
        self.reserve()
        for phase in ("open","page","camp"):
            self.visit(phase)
        _,a,f,b=self.frames("after")
        with patch.object(zoom,"_recheck",return_value=None):
            result=zoom.outcome(self.e,NS(path=Path("local")),(a,f,b,self.env))
        zoom.finish(self.e,self.cp,self.session,result)
        self.assertEqual("UNVERIFIED",self.z["state"])
        self.assertTrue(zoom.locked(self.session,dict(run_id="next"),self.stamp(3600)))

    def test_before_open_new_pair_mandatory_and_cooldown_preserved(self):
        self.assertTrue(self.reserve())
        self.visit("open",False)
        self.assertNotIn("pokemon_reload",self.cp)
        self.io.tap_native.assert_not_called()
        self.assertEqual("CANCELLED",self.z["state"])
        self.assertTrue(zoom.locked(self.session,dict(run_id="b"),self.stamp(1799)))

    def test_no_reuse_of_same_reservation_pair(self):
        self.reserve()
        self.visit("stable")
        self.io.tap_native.assert_not_called()
        self.assertNotIn("pokemon_reload",self.cp)

    def test_no_page_on_visible_residual(self):
        _,a,f,b=self.frames("stable")
        a.observed_drops.append("berry")
        with patch.object(zoom,"_recheck",side_effect=disabled):
            self.assertFalse(zoom.propose(self.e,self.run,self.cp,self.owner,a,f,b))

    def test_no_retry_after_failed_send(self):
        self.reserve()
        self.io.tap_native.side_effect=OSError("unknown dispatch status")
        with self.assertRaises(OSError):
            self.visit("open")
        self.assertEqual("PAGE",self.cp["pokemon_reload"]["phase"])
        self.assertEqual("SENT_UNKNOWN",self.z["state"])
        self.assertFalse(self.reserve())
        self.assertTrue(zoom.locked(self.session,dict(run_id="next"),self.stamp(4000)))
        self.io.tap_native.assert_called_once()

    def test_expired_sweep_then_protected_resume_is_diagnostic_only(self):
        z=self.cp.pop("skill_zoom")
        p=dict(skill_only=True,track=z["track"],tap_ack=z["tap_ack"],source=z["source"],skill_serial=self.io.input_serial,
               zoom_evidence={k:z[k]for k in ("source","proof","caption","binding","env","actor","post")},tap_started=self.tick-90)
        self.cp["pending_sweep"]=self.e._sweep_record(p)
        zoom.timeout(self.e,p)
        self.assertNotIn("skill_zoom",self.cp)
        self.tick+=.2
        zoom.timeout(self.e,p)
        self.assertEqual("WAIT_PROTECTION",self.cp["skill_zoom"]["state"])
        self.assertNotIn("pokemon_reload",self.cp)
        self.tick+=120.05
        zoom.protection_finished(self.e)
        self.e._clear_page_transients()
        self.assertEqual("ack",self.e._skill_zoom_token[0])
        self.assertIsNone(self.e.pending_sweep)
        self.e._clear_page_transients()
        self.assertIsNone(self.e._skill_zoom_token)
        self.io.tap_native.assert_not_called()

    def test_missing_same_process_token_or_new_pause(self):
        self.e._skill_zoom_token=None
        self.assertFalse(self.reserve())

    def test_unconfirmed_first_result_and_recent_reload(self):
        with patch.dict(self.z),patch.dict(self.session,{"skill_zoom_visit":dict(state="SENT_UNKNOWN")}):
            self.assertFalse(self.reserve())
        with patch.dict(self.z),patch.dict(self.session,{"drop_reload_reserved_at":self.stamp(-180)}):
            self.assertFalse(self.reserve())
        with patch.dict(self.z),patch.dict(self.cp,{"pokemon_reload_log":[dict(camp_at=self.stamp(-30))]}):
            self.assertFalse(self.reserve())

    def test_distinct_and_separated_misses_before_observation(self):
        p=dict(skill=True,declared_skill="蜥蜴王",skill_proof="caption",skill_serial=14,
               tap_started=self.tick-10,source="before")
        self.e._collect_stationary=Mock(return_value=True)
        _,a,f,b=self.frames("first")
        _,c,g,d=self.frames("second")
        with patch.object(zoom,"measure",return_value={"post":[fit(1.125)]*2})as measure:
            zoom.blocked_pair(self.e,p,a,f,b)
            zoom.blocked_pair(self.e,p,c,g,d)
            self.tick+=6
            zoom.blocked_pair(self.e,p,a,f,b)
            measure.assert_not_called()
            zoom.blocked_pair(self.e,p,c,g,d)
            measure.assert_called_once()
            self.assertIn("zoom_evidence",p)
            self.assertNotIn("pokemon_reload",self.cp)
