"""DEC-43. Synthetic inputs only. Real row images are replayed separately."""
import contextlib
import copy
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import sleep_cmd as cmd
import sleep_events as ev
import sleep_loop as sl
import sleep_skill_identity as si
import sleep_skill_zoom as zoom


def reject(*args,**kw):
    raise AssertionError("No physical or persistent I/O in a replay")


class SkillGate(unittest.TestCase):
    def setUp(self):
        self.left,self.frame=object(),object()
        self.first=NS(camp=True,_source_frame=lambda:self.left)
        self.last=NS(camp=True,_source_frame=lambda:self.frame)
        self.actor=si.Actor("sceptile",(460,390,650,570),(532,471),(51,1))
        self.body,self.box=si._body(self.actor)
        self.points=[(1250,1475),(1300,1475),(1250,1558),(1300,1558)]
        self.io=io=NS(adapter=NS(landscape=True),manual_wait=False,owns_input=True,
             input_serial=9,evidence=lambda f,l:"left" if f is self.left else "right",
             sweep=Mock(side_effect=self.sink),tap=reject,swipe=reject,record=reject)
        self.e=e=sl.Engine(NS(_sift_model=reject),io,state_edit=reject,state_read=reject,events=NS(),auto_zoom=False)
        e.cycle_id="cycle"
        self.start=now=time.monotonic()-20
        e.pending_sweep=self.p=dict(skill=True,source="source",track="t",tap_ack="receipt",view=object(),
                    point=[950,1260],label="helper",owner_box=(700,980,1020,1320),at=now,tap_started=now,
                    skill_serial=9,declared_skill="蜥蜴王",skill_proof="caption")
        self.run=dict(run_id=e.cycle_id,status="ACTIVE")
        self.state={"pending_sweep":e._sweep_record(self.p),"sweeps":[]}
        self.acct={}
        self.session={}
        e._state=lambda:(self.run,self.state,self.acct)
        @contextlib.contextmanager
        def txn():
            yield self.run,self.state,self.acct,self.session
        e._update=txn
        e._collect_stationary=lambda a,b:True
        e._background_change=lambda a,b:dict(kind="SCALE_CHANGED",scale=1.0669,inliers=150,patches=75)
        e._row_plan=lambda v,l,body,p:(self.points,self.box)
        self.result=dict(point=self.body,box=self.box,pose=self.actor,
                         proof=[dict(plan=[list(pt) for pt in self.points])for _ in range(2)])
        op=patch.object(si,"pair",return_value=self.result)
        self.pair=op.start()
        self.addCleanup(op.stop)

    def sink(self,frame,points,interval):
        self.assertEqual(self.points,points)
        self.assertIs(self.frame,frame)
        self.assertTrue(self.io.sweep_require_owner)
        self.assertEqual(self.start+90,self.io.skill_sweep_deadline)
        self.assertEqual(.15,interval)
        self.io.sweep_sent=list(points)
        return len(points)

    def dispatch(self):
        return self.e._pending_sweep(self.first,self.frame,self.last)

    def test_over_limit_old_projection_rejected_new_dual_proof_sent_to_fake(self):
        self.assertIsNone(self.e._scaled_sweep_projection(self.p,self.first,self.last))
        msg=self.dispatch()
        self.assertIn("雙列",msg)
        self.pair.assert_called_once()
        self.io.sweep.assert_called_once()
        self.assertIsNone(self.io.skill_sweep_deadline)
        self.assertIsNone(self.e.pending_sweep)
        item=self.state["sweeps"][-1]
        self.assertEqual("SENT",item["result"])
        self.assertEqual([2,2],item["sent_per_row"])
        self.assertEqual(["left","right"],[z["image"] for z in item["verified_fresh_owner"]])
        self.assertEqual(self.body,tuple(item["body"]))
        self.assertNotEqual(self.p["point"],item["body"])
        self.assertNotIn("skill_zoom",self.state)

    def test_old_projection_never_uses_outside_scale(self):
        for scale in (.93999,1.06001,1.06241,1.06653,1.2):
            self.e._background_change=lambda *args:dict(kind="SCALE_CHANGED",inliers=200,scale=scale,patches=100)
            self.assertIsNone(self.e._scaled_sweep_projection(self.p,self.first,self.last))

    def test_ambiguous_or_no_caption_no_new_authority(self):
        self.p.pop("declared_skill")
        self.dispatch()
        self.pair.assert_not_called()
        self.io.sweep.assert_not_called()
        self.assertIs(self.e.pending_sweep,self.p)

    def test_changed_ownership_or_input_or_stale_id(self):
        for key,val in [("skill_identity_conflict",True),("unverified_delivery",True),
                        ("full_bag_failure",True),("skill_serial",8),("skill_proof",None),("skill",False),
                        ("track",None),("source","unrelated"),("redo_count",3),("tap_ack","different")]:
            with self.subTest(key=key),patch.dict(self.p,{key:val}):
                self.dispatch()
                self.io.sweep.assert_not_called()
        for key in ("intent","pokemon_reload","game_reentry","screen_recovery","retry_event"):
            with patch.dict(self.state,{key:True}):
                self.dispatch()
                self.io.sweep.assert_not_called()

    def test_sale_manual_protection_and_no_lock_block(self):
        for key in ("active_bag_event_id","banner_recovery"):
            with patch.dict(self.acct,{key:"event"}):
                self.dispatch()
        with patch.object(self.io,"manual_wait",True):
            self.dispatch()
        with patch.object(self.io,"owns_input",False):
            self.dispatch()
        with patch.dict(self.state,{"manual_recovery":{"phase":"WAITING"}}):
            self.dispatch()
        self.io.sweep.assert_not_called()

    def test_no_missing_reused_or_disconnected_images(self):
        with patch.object(self.first,"_source_frame",return_value=None):
            self.dispatch()
        with patch.object(self.first,"_source_frame",return_value=self.frame):
            self.dispatch()
        with patch.object(self.last,"_source_frame",return_value=self.left):
            self.dispatch()
        for path in ("source","caption","repeated",""):
            with patch.object(self.io,"evidence",return_value=path):
                self.dispatch()
        self.io.sweep.assert_not_called()

    def test_incomplete_independent_pair_and_changed_new_plan(self):
        self.pair.return_value=None
        with patch.object(zoom,"blocked_pair")as failed:
            self.dispatch()
            failed.assert_called_once()
        self.pair.return_value=self.result
        self.result["proof"][0]["plan"].pop()
        self.dispatch()
        self.io.sweep.assert_not_called()

    def test_no_duplicate_sent_native_or_missing_attempt_accounting(self):
        self.p["redo_count"]=self.state["pending_sweep"]["redo_count"]=1
        self.dispatch()
        self.state["sweeps"].append(dict(track="t",tap_ack="receipt",sent=1,
                                        sent_native=[list(sl.geo.to_native(self.points[0]))]))
        self.dispatch()
        self.state["sweeps"][-1].update(sent=2)
        self.dispatch()
        self.io.sweep.assert_not_called()

    def test_early_row_veto_remains_inside_original_budget(self):
        self.p.update(needs_new_owner=True,ordinary_interruption=True)
        with patch.object(self.e,"_rebind_sweep",side_effect=reject):
            self.dispatch()
        self.pair.assert_called_once()
        self.io.sweep.assert_called_once()

    def test_expiry_after_match_preserves_protection(self):
        def late(*args):
            self.p["at"]=self.start
            now[0]=self.start+90.1
            return self.result
        now=[self.start+89]
        self.pair.side_effect=late
        with patch.object(sl.time,"monotonic",side_effect=lambda:now[0]),self.assertRaisesRegex(sl.EngineBlocked,"PROTECTED_REGION_UNCERTAIN"):
            self.dispatch()
        self.io.sweep.assert_not_called()
        self.assertIn("pending_sweep",self.state)

    def test_last_moment_check_does_not_send_late_point(self):
        for expired in (91,90):
            with patch.object(cmd.time,"monotonic",return_value=expired),patch.object(cmd.guard,"adb",side_effect=reject):
                with self.assertRaises(sl.FrameChanged):
                    cmd.send_frame_input(89,"input","tap",skill_deadline=90)
        with patch.object(cmd.time,"monotonic",return_value=89.99),patch.object(cmd.guard,"adb")as fake:
            cmd.send_frame_input(88,"input","tap",skill_deadline=90)
            fake.assert_called_once()

    def test_repeated_declaration_and_late_animation_keep_tap_time(self):
        original=dict(self.p)
        original.pop("declared_skill")
        original.pop("skill_proof")
        original["at"]=time.monotonic()
        self.assertTrue(self.e._owe_skill_resweep(original,"late"))
        new=self.e.pending_sweep
        self.assertEqual(self.start,new["at"])
        event=NS(kind="WAIT",declared_skill="蜥蜴王")
        for f in (self.frame,self.left):
            self.e._remember_declared_skill(event,f)
        self.assertEqual(self.start,new["at"])
        self.assertEqual("right",new["skill_proof"])
        self.e._remember_declared_skill(NS(kind="WAIT",declared_skill="快龍"),self.left)
        self.assertTrue(new["skill_identity_conflict"])
        self.dispatch()
        self.io.sweep.assert_not_called()


    def test_real_heracross_retry_times_never_reopen_budget(self):
        # 497 / 90bc1881, relative to the one real help acknowledgement.
        self.p.pop("declared_skill")
        self.p.pop("skill_proof")
        self.p.update(at=self.start+69.675,partial_sent=9)
        with patch.object(sl.time,"monotonic",return_value=self.start+69.675):
            self.assertTrue(self.e._owe_skill_resweep(self.p,"identity lost",sent=9))
        p=self.e.pending_sweep
        self.assertEqual(self.start,p["at"])
        self.assertEqual(1,p["redo_count"])
        for offset in [90.,92.684,98.476,103.408,107.364,133.879,138.46]:
            with self.subTest(offset=offset),patch.object(sl.time,"monotonic",return_value=self.start+offset):
                p["at"]=self.start+69.675
                with self.assertRaisesRegex(sl.EngineBlocked,"PROTECTED_REGION_UNCERTAIN"):
                    self.dispatch()
        self.io.sweep.assert_not_called()
        self.assertNotIn("pokemon_reload",self.state)
        self.assertNotIn("skill_zoom",self.state)

    def test_unreadable_skill_caption_keeps_deadline_at_row_and_does_not_grant_identity(self):
        self.p.pop("declared_skill")
        self.p.pop("skill_proof")
        self.e._background_change=lambda *a:dict(kind="STABLE")
        def check(frame,points,interval):
            self.assertEqual(self.start+90,self.io.skill_sweep_deadline)
            self.io.sweep_sent=list(points)
            return len(points)
        self.io.sweep.side_effect=check
        self.dispatch()
        self.pair.assert_not_called()
        self.io.sweep.assert_called_once()
        self.assertIsNone(self.io.skill_sweep_deadline)
        self.assertNotIn("skill_zoom",self.state)
        self.assertNotIn("independent_skill",self.state["sweeps"][-1])

class ModelTests(unittest.TestCase):
    def test_two_similar_neighbours_veto(self):
        m=si.Actor("sceptile",(380,380,650,590),(512,450),(48,1))
        other=si.Actor("sceptile",(420,380,690,590),(552,450),(48,1))
        with patch.object(si,"actors",return_value=[m,other]),patch.object(si,"_visible",return_value=True),\
             patch.object(si,"_sites"),patch.object(si,"_correspondences"),patch.object(si,"_neighbours",return_value={"ok":True}):
            self.assertIsNone(si._one(None,m,None,None))

    def test_orientation_foot_line_species_and_width_must_match(self):
        m=si.Actor("sceptile",(380,380,650,590),(512,450),(48,1))
        self.assertTrue(si._same_pose(m,copy.copy(m)))
        for change in [dict(cue=(48,-1)),dict(cue=(58,1)),dict(species="heracross"),
                       dict(core=(480,450)),dict(box=(380,380,650,591))]:
            self.assertFalse(si._same_pose(m,si.Actor(**{**vars(m),**change})))

    def test_partial_or_masked_or_duplicate_rows_not_usable(self):
        m=si.Actor("sceptile",(380,380,650,590),(512,450),(48,1))
        body,box=si._body(m)
        points=[(1100,1540),(1150,1540),(1100,1610),(1150,1610)]
        for bad in [points[:-1],points[:2],points[:3]+[points[2]],[(1100,1410),(1150,1410)]+points[2:]]:
            self.assertIsNone(si._rows(NS(_row_plan=lambda *a:(bad,box),_safe_sweep_points=lambda v,p:p),None,"helper",m))
        self.assertIsNone(si._rows(NS(_row_plan=lambda *a:(points,box),_safe_sweep_points=lambda v,p:p[1:]),None,"helper",m))
        self.assertEqual(points,si._rows(NS(_row_plan=lambda *a:(points,box),_safe_sweep_points=lambda v,p:p),None,"helper",m))

    def test_caption_must_be_explicit_single_and_not_blocked(self):
        reader=NS()
        box=NS(skill_caption=lambda:(0,0,12,9))
        f=np.zeros((10,20,3),np.uint8)
        def parse(*lines):
            reader.ocr=Mock(return_value=[NS(text=txt) for txt in lines])
            result=ev.EventReader._skill_result(reader,f,box)
            reader.ocr.assert_called_once()
            return result
        self.assertEqual((None,"蜥蜴王"),parse("蜥蜴王發動了主技能","樹果連增"))
        self.assertEqual(("快龍","快龍"),parse("快龍發動了主技能","獲得了12個食材"))
        for lines in [("樹果連增",),("快龍發動了主技能","蜥蜴王發動了主技能"),
                      ("技能等待",),("快龍發動了主技能","包包已滿"),("蜥蜴王發動了主技能","無法使用")]:
            self.assertIsNone(parse(*lines)[1])
        reader.ocr=Mock(side_effect=ev.OcrUnavailable("unavailable"))
        self.assertEqual((None,None),ev.EventReader._skill_result(reader,f,box))

    def test_passive_geometry_not_a_second_frame(self):
        camp=NS(scene_key="greengrass_isle")
        self.assertIsNone(si.pair(None,{"view":camp},camp,NS()))
        self.assertIsNone(si.pair(None,{"view":NS()},camp,camp))

    def test_no_named_actor_from_unknown_measurements(self):
        self.assertEqual([],si.actors(None,None,"unknown"))
        self.assertIsNone(si._correspondences(None,None))

class ExplicitSkillDeadline(unittest.TestCase):
    """Drive the same Phone.sweep interface as the original freshness tests."""
    def sample(self):
        from test_fs_v31_sweep_refresh import SweepRefresh
        fixture=SweepRefresh()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.io.before_sweep.side_effect=lambda f,pts:list(pts)
        return fixture

    def test_inherited_dynamic_attribute_is_not_an_installed_timer(self):
        fixture=self.sample()
        self.assertNotIn("skill_sweep_deadline",vars(fixture.io))
        self.assertEqual(2,fixture.sweep([(100,100),(200,100)],tap_seconds=.15))
        self.assertEqual(2,fixture.adb.call_count)

    def test_explicit_deadline_stops_before_second_point_even_on_fresh_frame(self):
        fixture=self.sample()
        fixture.io.skill_sweep_deadline=100.1
        self.assertEqual(1,fixture.sweep([(100,100),(200,100)],tap_seconds=.15))
        self.assertEqual([(100,100)],fixture.io.sweep_sent)
        self.assertIn("主技能原定位時限",fixture.io.sweep_interrupted)
        fixture.adb.assert_called_once()

    def test_malformed_or_infinite_deadline_never_dispatches(self):
        fixture=self.sample()
        for invalid in ("1000",Mock(),float("inf"),float("nan"),True,-1.):
            fixture.io.skill_sweep_deadline=invalid
            with self.subTest(invalid=invalid),self.assertRaises(cmd.FrameChanged):
                fixture.sweep([(100,100),(200,100)],tap_seconds=.15)
        fixture.adb.assert_not_called()
