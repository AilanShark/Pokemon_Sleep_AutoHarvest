"""A new observed camera can start its own seek after a completed lap recovery."""
import copy
import json
import unittest
from unittest.mock import patch
from pathlib import Path

import sleep_skill_zoom as zoom
from test_fs_v35_environment import REAL,ROOT


class RestartedSearch(unittest.TestCase):
    def setUp(self):
        data=json.loads((ROOT/"tests/v35/renewed521.json").read_bytes())
        self.data=data
        self.run=data["run"]
        self.cp=data["cp"]
        self.previous=self.run["stage_recovery_history"][-1]
        self.reinit=self.cp["start_reinits"][-1]
        self.reinit["evidence"]=str(REAL/self.reinit["evidence"])
        self.tab=self.cp["island_observations"]
        for row in self.tab["settling"]:
            row["before_after"]=[str(REAL/path) for path in row["before_after"]]
        read=zoom.guard.run_image
        self.enterContext(patch.object(zoom.guard,"run_image",side_effect=lambda f:read(f,data=REAL/"patrol_data")))

    def window(self):
        return zoom._seek_window(self.run,self.cp,self.data["serial"],self.data["stamp"],REAL/self.data["segment"])

    def test_521_retains_history_and_only_returns_the_new_ten_views(self):
        before=copy.deepcopy(self.data)
        rows=self.window()
        self.assertIsNotNone(rows)
        self.assertEqual([r[0]for r in rows],list(range(60,70)))
        self.assertTrue(all(r[2]!=self.reinit["evidence"] for r in rows))
        self.assertEqual(self.data,before)
        self.assertFalse(self.cp["edges"])
        self.assertEqual(self.run["completed_laps"],0)
        # This stage did not see either default reference. Only the original
        # three-member fixed-terrain cross-check may recover a local fit.
        proof=zoom._seek_landmarks(self.cp["field_binding"]["base"],rows)
        self.assertIsNotNone(proof)
        self.assertEqual([x["serial"]for x,_ in proof[1]],[66,67,68])
        self.assertTrue(all(x.get("local")for x,_ in proof[1]))
        self.assertEqual(self.data,before)

    def test_no_old_pose_or_unrelated_recovery(self):
        for entry,key,value in (
                (self.previous,"stage","patrol:seek-down"),
                (self.previous,"stage","patrol:lap-2-up"),
                (self.previous,"attempts",{"patrol:lap-1-up":24}),
                (self.previous,"reason","BOUNDARY_UNCONFIRMED"),
                (self.previous,"start_reinits",[]),
                (self.previous,"at",self.reinit["at"]),
                (self.cp,"start_reinits",[]),
                (self.cp,"edges",{"up":1}),
                (self.cp,"zoom_required",True),
                (self.reinit,"stage","patrol:lap-1-down"),
                (self.reinit,"lap",2),
                (self.reinit,"evidence",str(REAL/"not-a-camera.png")),
                (self.run,"segment_started_at",self.reinit["at"]),
                (self.run,"completed_laps",1),
                (self.run,"direction_stages",[{"lap":1,"direction":"up"}]),
                (self.run["attempts"],"patrol:lap-1-up",1),
                (self.cp["field_binding"],"at",self.reinit["at"])):
            with self.subTest(key=key,value=value),patch.dict(entry,{key:value}):
                self.assertIsNone(self.window())

    def test_no_implicit_boundary_after_reinit(self):
        with patch.object(zoom.guard,"run_image",return_value=None):
            self.assertIsNone(self.window())
        with patch.object(zoom.guard,"digest",return_value="0"*64):
            with self.assertRaises(zoom.guard.GuardError):
                self.window()
        with patch.dict(self.cp["field_binding"],{"key":"other.json"}):
            self.assertIsNone(self.window())
        with patch.dict(self.tab["traversal"][3],{"at":self.previous["at"]}):
            self.assertIsNone(self.window())
        with patch.dict(self.tab["settling"][5],{"stage":"patrol:lap-1-up"}):
            self.assertIsNone(self.window())
        with patch.dict(self.tab["traversal"][4],{"serial":78}):
            self.assertIsNone(self.window())
        self.assertFalse(self.cp["edges"])

    def test_a_reset_cannot_replace_real_motion_or_freshness(self):
        for k in ("traversal","settling"):
            with patch.dict(self.tab,{k:self.tab[k][1:]}):
                self.assertIsNone(self.window())
        with patch.dict(self.data,{"stamp":"2026-12-16T02:00:58.894000+08:00"}):
            self.assertIsNone(self.window())
        for i,row in enumerate(self.tab["traversal"]):
            row["dy"]=i*22
        self.assertIsNone(self.window())
        self.assertEqual(len(self.run["stage_recovery_history"]),1)

    def test_never_issued_skill_then_same_cycle_distinct_seek_only(self):
        proof=json.loads((ROOT/"tests/v35/cancel521.json").read_bytes())
        session=proof["session"]
        run=dict(self.run,started_at=proof["started"],run_id=proof["run_id"])
        cp=dict(self.cp,skill_zoom=proof["verified"])
        prior=session["skill_zoom_visit"]
        at=self.data["stamp"]
        self.assertTrue(zoom.locked(session,run,at))
        self.assertTrue(zoom._seek_session(session,run,cp,at))
        # The timestamp is the original shared reservation, not the restart.
        with patch.dict(cp["field_binding"],{"at":"2026-12-16T01:51:33.000+08:00"}):
            self.assertFalse(zoom._seek_session(session,run,cp,"2026-12-16T01:53:37.301+08:00"))
            self.assertTrue(zoom._seek_session(session,run,cp,"2026-12-16T01:53:37.302+08:00"))
        with patch.dict(session,{"drop_reload_reserved_at":"2026-12-16T01:23:37.302000+08:00"}):
            self.assertTrue(zoom._seek_session(session,run,cp,at))
        with patch.dict(session,{"drop_reload_reserved_at":"2026-12-16T01:23:37.302001+08:00"}):
            self.assertFalse(zoom._seek_session(session,run,cp,at))
        for old in ("VERIFIED","RESERVED","RETURNED","UNVERIFIED","SENT_UNKNOWN","malformed"):
            with patch.dict(prior,{"state":old}):
                self.assertFalse(zoom._seek_session(session,run,cp,at))
        for obj,key,value in (
            (session,"drop_reload_reserved_at",None),
            (session,"last_field_adjustment",dict(status="SENT_UNKNOWN")),
            (prior,"basis","seek"),(prior,"ack","not_a_time"),
            (cp,"last_stage","patrol:lap-1-down"),(cp,"camera_attempts",1),
            (cp,"seek_zoom",dict(state="CANCELLED")),(cp,"pokemon_reload",dict(phase="OPEN")),
            (cp,"scene_key","taupe_hollow"),(cp,"pokemon_reload_log",[dict(camp_at=at)]),
            (cp["skill_zoom"],"open_pair",["attempted"]),(cp["skill_zoom"],"run","other"),
            (cp["skill_zoom"],"state","RETURNED"),(cp["skill_zoom"],"checked",None),
            (cp["field_binding"],"at",prior["at"])):
            with self.subTest(key=key,value=value),patch.dict(obj,{key:value}):
                self.assertFalse(zoom._seek_session(session,run,cp,at))


class ReservedOnly(unittest.TestCase):
    def test_still_requires_full_scene_lock_and_original_cooldown(self):
        import test_fs_v33w_seek as legacy
        fixture=legacy.Seek("test_no_replay_after_new_input")
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        session,cp,run=fixture.s,fixture.c,fixture.r
        stamp=fixture.f.stamp
        run["started_at"]=stamp(-4200)
        old=dict(state="CANCELLED",at=stamp(-2100),ack=stamp(-2350),run=run["run_id"])
        session.update(skill_zoom_visit=old.copy(),drop_reload_reserved_at=old["at"])
        cp.update(skill_zoom=dict(state="CANCELLED",run=run["run_id"],tap_ack=old["ack"],checked=stamp(-2090)))
        for obj,key,value in ((run,"social_due",True),(fixture.a,"active_bag_event_id","pending"),
                              (cp,"pending_sweep",dict(track="somebody")),(cp,"camera_attempts",1)):
            with patch.dict(obj,{key:value}):
                self.assertFalse(fixture.reserve())
        with patch.object(fixture.io,"owns_input",False):
            self.assertFalse(fixture.reserve())
        fixture._seek_landmarks.assert_not_called()
        self.assertTrue(fixture.reserve())
        self.assertEqual(cp["seek_zoom"]["previous_cancelled_skill"],old)
        self.assertEqual(session["skill_zoom_visit"]["basis"],"seek")
        self.assertEqual(session["skill_zoom_visit"]["state"],"RESERVED")
        self.assertNotEqual(old["ack"],session["skill_zoom_visit"]["ack"])
        self.assertFalse(fixture.reserve())
        fixture.io.input_serial+=1
        fixture.e._pokemon_reload(*fixture.f.frames("open"))
        fixture.io.tap_native.assert_not_called()
        self.assertEqual(session["skill_zoom_visit"]["state"],"CANCELLED")
        self.assertFalse(zoom._seek_session(session,run,cp,stamp(3800)))
        self.assertEqual(cp["seek_zoom"]["previous_cancelled_skill"],old)
