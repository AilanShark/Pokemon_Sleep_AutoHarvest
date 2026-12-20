"""Exercise the CMD cycle with synthetic scenes and an in-memory runtime. No ADB."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from sleep_loop import Engine, EngineBlocked, FrameChanged, HumanIntervention, SkillCapReached
import sleep_loop as loop
from sleep_events import EventStep
from sleep_vision import Target, Vision


def scene(*targets, home=True, camp=True, helpers=(), feet=("CLEAR","CLEAR"), unresolved=(), edges=()):
    return Obj(camp=camp, home=home, targets=targets, helpers=helpers, feet=feet, unresolved_bubbles=unresolved,
               reframe_bubbles=edges)


class FakePhone:
    def __init__(self):
        self.frame = scene()
        self.taps = []
        self.swipes = []
        self.rejections = 0
        self.next_scene = None
        self.capture_count = 0

    def capture(self):
        self.capture_count += 1
        return self.frame

    def swipe(self, frame, *coords):
        if self.rejections:
            self.rejections -= 1
            raise FrameChanged()
        self.swipes.append(coords)

    def tap(self, frame, x, y):
        if self.rejections:
            self.rejections -= 1
            raise FrameChanged()
        self.taps.append((x, y))
        if self.next_scene:
            self.frame = self.next_scene

    def wait(self, seconds):
        pass

    def evidence(self, frame, label):
        return "fixture/" + label


class FakeVision:
    def __init__(self):
        self.motion_result = "NO_MOVEMENT_CONFIRMED"

    def inspect(self, frame):
        return frame

    def drag(self, view, direction, alternate):
        return ((100 + alternate * 120, 1300), (170 + alternate * 120, 1400))

    def motion(self, first, last, direction):
        return self.motion_result

    def background_change(self, first, last):
        return {"kind":"STABLE", "shift":(0,0), "scale":1.0}

    def ground(self, view, point):
        return True

    def feet_status(self, view, skip_ingredients=False):
        return view.feet[int(skip_ingredients)]


class EngineTests(unittest.TestCase):
    def setUp(self):
        # v15 early turn / start re-init are covered in test_v15_patrol_notices.py; these
        # tests keep checking the two-still-drag rule and the 24-drag halt.
        for name, value in (("VERIFIED_EDGE_TOLERANCE", -1.0), ("START_REINITS_PER_CYCLE", 0)):
            patcher = patch.object(loop, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.data = {"sessions": {}, "runs": {}, "devices": {"poco-f6-usb": {"binding_status": "VERIFIED"}},
                     "accounts": {"test-account": {"identity_status": "VERIFIED"}}}
        self.phone, self.vision = FakePhone(), FakeVision()
        self.events = Obj(popup=lambda *args: None)
        self.engine = self.make_engine()

    @contextmanager
    def edit(self):
        draft = deepcopy(self.data)
        yield draft
        self.data = draft

    def make_engine(self):
        return Engine(self.vision, self.phone, state_edit=self.edit, state_read=lambda: deepcopy(self.data),
                      events=self.events)

    def run_state(self):
        return self.data["runs"][self.engine.cycle_id]

    def test_only_live_verified_lapis_captures_update_scene_reference(self):
        import patrol_guard as guard
        remembered=[]
        self.vision.remember_scene=lambda view: remembered.append(view) or True
        live=scene()
        live.scene_key="cyan_grass"
        self.phone.frame=live
        self.assertIs(self.engine._capture()[1],live)
        self.assertEqual(remembered,[live])
        for camp,key in ((False,"cyan_grass"),(True,None),(True,"canyon")):
            self.phone.frame=scene(camp=camp)
            self.phone.frame.scene_key=key
            self.engine._capture()
        self.assertEqual(remembered,[live])
        historical=scene()
        historical.scene_key="cyan_grass"
        with tempfile.TemporaryDirectory() as tmp,patch.object(guard,"DATA",Path(tmp)):
            path=Path(tmp)/"runs"/"historical.png"
            path.parent.mkdir()
            cv2.imencode(".png",np.ones((4,4,3),np.uint8))[1].tofile(path)
            with patch.object(self.vision,"inspect",return_value=historical):
                self.assertIs(self.engine._source_view(path),historical)
        self.assertEqual(remembered,[live])
        self.assertFalse(self.phone.taps)
        self.assertFalse(self.phone.swipes)

    def test_continuous_no_wait_three_real_stages_per_direction(self):
        self.engine.start()
        cycle = self.engine.cycle_id
        self.assertEqual(self.data["sessions"]["poco-usb-cmd"]["trigger_count"], 1)
        for _ in range(28):  # two seek stages then 3 × 4 patrol stages, two distinct still swipes each
            self.engine.step()
        self.assertEqual(self.run_state()["completed_laps"], 3)
        self.assertEqual(len(self.run_state()["direction_stages"]), 12)
        self.assertIsNone(self.run_state()["completed_at"])
        self.assertTrue(self.engine.step().startswith("COMPLETED"))
        self.engine.step()
        self.assertNotEqual(self.engine.cycle_id, cycle)
        session = self.data["sessions"]["poco-usb-cmd"]
        self.assertEqual(session["trigger_count"], 2)
        self.assertEqual(session["interval"], 0)

    def test_manual_island_change_is_recognised_and_patrol_continues(self):
        # v17 (user rule 2026-11-30): changing island is a manual action; the
        # program recognises the current map and keeps running (was SCENE_CHANGED).
        self.phone.frame.scene_key = "canyon"
        self.engine.start()
        for _ in range(8):
            self.engine.step()
        self.assertEqual(self.run_state()["cmd_checkpoint"]["scene_key"], "canyon")
        self.phone.frame = scene()
        self.phone.frame.scene_key = "cyan_grass"
        messages = [self.engine.step() for _ in range(loop.ISLAND_CHANGE_CONFIRMATIONS)]
        cp = self.run_state()["cmd_checkpoint"]
        self.assertEqual(cp["scene_key"], "cyan_grass")
        self.assertEqual(cp["island_changes"][-1]["from"], "canyon")
        self.assertIn("目前地圖", messages[-1])
        self.assertEqual(cp["seek"], "left")
        self.assertTrue(cp["zoom_required"])

    def test_resume_on_another_island_does_not_stop(self):
        self.engine.start()
        self.engine.suspend("PAUSED")
        cycle = self.data["sessions"]["poco-usb-cmd"]["pending_cycle_run"]
        self.data["runs"][cycle]["cmd_checkpoint"].pop("scene_key")
        source = scene()
        source.scene_key = "canyon"
        self.engine._source_view = lambda *args: source
        self.phone.frame.scene_key = "cyan_grass"
        self.engine.start()
        self.assertEqual(self.engine.cycle_id, cycle)
        self.assertIsNone(self.run_state()["cmd_checkpoint"]["scene_key"])

    def test_unknown_original_scene_is_not_replaced_by_new_scene(self):
        self.engine.start()
        self.engine.suspend("PAUSED")
        self.phone.frame.scene_key = "cyan_grass"
        self.engine.start()
        cp = self.run_state()["cmd_checkpoint"]
        self.assertIsNone(cp["scene_key"])
        self.assertEqual(cp["scene_verification"]["result"], "UNKNOWN")

    def test_resume_old_identity_and_attempt_limits(self):
        self.data["sessions"]["legacy"] = {"target_profile": "poco-f6-usb", "target_account": "test-account",
                                             "trigger_count": 2, "pending_cycle_run": "old", "active_run": None}
        self.data["runs"]["old"] = {"purpose": "patrol", "session_id": "legacy", "status": "PAUSED",
            "trigger_count": 2, "social_due": False, "completed_laps": 0, "direction_stages": [],
            "lap_evidence": [], "attempts": {"patrol:seek-left": 23, "body:shuckle-west": 2}}
        self.phone.frame = scene(Target("help", "shuckle", (600,1300), (600,1150)))
        self.engine.start()
        self.engine.step()
        self.assertFalse(self.phone.taps)
        self.assertEqual(self.run_state()["attempts"]["patrol:seek-left"], 24)
        self.engine.suspend("PAUSED")
        self.engine = self.make_engine()
        self.engine.start()
        self.assertEqual(self.engine.cycle_id, "old")
        self.assertEqual(self.run_state()["trigger_count"], 2)
        with self.assertRaisesRegex(EngineBlocked, "24"):
            self.engine.step()
        self.assertFalse(self.run_state()["completed_laps"])

    def test_unknown_not_boundary_and_discrete_still_start(self):
        self.engine.start()
        self.engine.step()
        self.vision.motion_result = "UNKNOWN"
        self.engine.step()
        self.assertEqual(self.run_state()["cmd_checkpoint"]["still"], 0)
        # v11 (2026-11-25): the second UNKNOWN stops dragging and re-observes
        # without input instead of stopping the CMD; UNKNOWN is still never a
        # boundary (see tests/test_pause_recovery_v11.py for the bounded stop).
        swipes = len(self.phone.swipes)
        self.assertIn("停止拖曳，未送出操作", self.engine.step())
        self.assertEqual(len(self.phone.swipes), swipes + 1)  # only the drag that was measured UNKNOWN
        self.assertEqual(self.run_state()["cmd_checkpoint"]["seek"], "left")
        self.assertEqual(self.run_state()["cmd_checkpoint"]["still"], 0)
        diagnostics = self.run_state()["cmd_checkpoint"]["unresolved_motion"]
        self.assertEqual([row["attempt"] for row in diagnostics], [2, 3])
        for row in diagnostics:
            self.assertIn("before-motion", row["before"])
            self.assertIn("early-motion", row["early_after"])
            self.assertIn("boundary", row["after"])

    def test_unknown_motion_reobserves_same_swipe_once(self):
        self.engine.start()
        self.vision.last_shift = (230, 0)
        with patch.object(self.vision, "motion", side_effect=["UNKNOWN", "MOVED"]) as motion:
            message = self.engine.step()
        self.assertIn("MOVED", message)
        self.assertEqual(len(self.phone.swipes), 1)
        self.assertEqual(self.run_state()["attempts"]["patrol:seek-left"], 1)
        self.assertEqual(self.run_state()["cmd_checkpoint"]["position"], [230, 0])
        self.assertIs(motion.call_args_list[0].args[0], motion.call_args_list[1].args[0])

    def test_alternate_pre_frame_requires_confirmed_stationary_baseline(self):
        self.engine.start()
        with patch.object(self.vision, "motion", side_effect=["UNKNOWN", "UNKNOWN", "UNKNOWN"]) as motion:
            message = self.engine.step()
        self.assertIn("UNKNOWN", message)
        self.assertEqual(motion.call_count, 3)
        self.assertEqual(len(self.phone.swipes), 1)

    def test_reject_stale_frame_never_consumes_allowance(self):
        self.phone.frame = scene(Target("berry", "oran", (620,1410)))
        self.engine.start()
        self.phone.rejections = 3
        for _ in range(2):
            self.engine.step()
            self.assertFalse(self.run_state()["cmd_checkpoint"]["tracks"])
        self.assertIn("已保留局部複查",self.engine.step())
        self.assertFalse(self.phone.taps)
        self.assertFalse(self.run_state()["cmd_checkpoint"]["tracks"])
        self.engine.suspend("PAUSED")
        self.phone.rejections = 0
        self.engine.start()
        self.phone.next_scene = scene()
        self.engine.step()
        self.assertEqual(self.run_state()["cmd_checkpoint"]["tracks"][0]["state"], "DEPARTED")

    def test_reject_swipe_does_not_spend_direction_budget(self):
        self.engine.start()
        self.phone.rejections = 1
        self.engine.step()
        self.assertEqual(self.run_state()["attempts"]["patrol:seek-left"], 0)
        self.engine.step()
        self.assertEqual(self.run_state()["attempts"]["patrol:seek-left"], 1)

    def test_distinct_visible_helpers_are_not_one_species_wide_quota(self):
        a = Target("help", "shuckle", (300,1300), (300,1140))
        b = Target("help", "shuckle", (800,1350), (800,1190))
        self.phone.frame = scene(a, b)
        self.engine.start()
        for _ in range(5):
            self.engine.step()
        self.assertEqual(self.phone.taps, [a.point, a.point, b.point, b.point])
        self.assertEqual(len(self.run_state()["cmd_checkpoint"]["tracks"]), 2)

    def test_due_social_not_complete_without_result(self):
        self.engine.start()
        for _ in range(28):
            self.engine.step()
        self.run_state()["social_due"] = True
        self.events.social = lambda *args, **kwargs: EventStep("BLOCKED", reason="尚無結果")
        with self.assertRaisesRegex(EngineBlocked, "SOCIAL_UNCONFIRMED"):
            self.engine.step()
        self.assertIsNone(self.run_state()["completed_at"])
        self.assertNotIn("last_social_success_at", self.data["accounts"]["test-account"])

    def test_start_ignores_new_menu_or_manual_popup(self):
        self.phone.frame = scene(camp=False)
        with self.assertRaises(EngineBlocked):
            self.engine.start()
        self.assertFalse(self.data["runs"])
        self.assertFalse(self.phone.taps)

    def notice_page(self,key,*,kind="RECOVER_TAP",camp=False):
        v=scene(camp=camp)
        v.notice=EventStep(kind,(300,1700) if kind=="RECOVER_TAP" else None,
                           reason="上限已達 70%" if kind=="STOP_CAP" else key,result=key)
        self.events.interruption=lambda image:getattr(image,"notice",None)
        return v

    def test_known_page_at_start_returns_to_camp_before_start_count(self):
        self.phone.frame=self.notice_page("NAP_ISLAND")
        self.phone.next_scene=scene()
        self.engine.start()
        self.assertEqual(self.phone.taps,[(300,1700)])
        self.assertEqual(self.run_state()["trigger_count"],1)
        self.assertGreaterEqual(self.phone.capture_count,5)

    def test_missed_dismiss_is_retried_once_after_independent_observations(self):
        self.engine.start()
        self.phone.frame=self.notice_page("RANK_UP")
        self.engine.step()
        self.engine.step()
        self.engine.step()
        self.assertEqual(len(self.phone.taps),1)
        self.engine.step()
        self.assertEqual(len(self.phone.taps),2)
        with self.assertRaisesRegex(EngineBlocked,"等待頁面切換"):
            for _ in range(10):
                self.engine.step()
        self.assertEqual(len(self.phone.taps),2)

    def test_last_capture_changed_from_cancel_to_purchase_does_not_send(self):
        self.engine.start()
        self.engine.own_transition_pending = True  # This page follows our own accidental tap.
        original = self.notice_page("NAP_ISLAND")
        purchase = scene(camp=False)
        with patch.object(self.phone,"capture",side_effect=[original,original,purchase]):
            self.assertIn("未送出",self.engine.step())
        self.assertEqual(self.phone.taps,[])
        self.assertFalse(self.run_state()["cmd_checkpoint"]["screen_recovery"])

    def test_unknown_scene_is_saved_then_recovers_with_no_input(self):
        self.engine.start()
        self.phone.frame=scene(camp=False)
        with self.assertRaises(HumanIntervention):
            self.engine.step()
        self.assertEqual(self.phone.taps,[])
        self.engine.enter_manual_wait("manual")
        self.phone.frame = self.notice_page("COOK")
        self.phone.next_scene = scene()
        f,v = self.engine.observe_manual_recovery()
        self.assertEqual(self.engine.recover_manual_camp(f,v,f,v),"PROGRESS")
        f,v = self.engine.observe_manual_recovery()
        self.assertEqual(self.engine.recover_manual_camp(f,v,f,v),"READY")
        self.engine.complete_manual_recovery()
        self.assertEqual(self.phone.swipes,[])
        self.assertEqual(len(self.phone.taps),1)

    def test_notice_during_swipe_does_not_exhaust_boundary_motion_checks(self):
        self.engine.start()
        self.run_state()["cmd_checkpoint"]["unknown"]=1
        original=self.phone.swipe
        def change(*args):
            original(*args)
            self.phone.frame=self.notice_page("RANK_UP")
        self.phone.swipe=change
        self.assertIn("重新辨識",self.engine.step())
        self.assertEqual(self.run_state()["cmd_checkpoint"]["unknown"],1)
        self.phone.next_scene=scene()
        self.engine.step()
        self.assertEqual(len(self.phone.taps),1)

    def test_cap_wins_even_with_sale_social_and_underlying_camp_hud(self):
        self.engine.start()
        cycle=self.engine.cycle_id
        self.run_state().update(social_due=True)
        self.run_state()["cmd_checkpoint"]["social_phase"]="RESULT"
        acct=self.data["accounts"]["test-account"]
        acct.update(active_bag_event_id="B",bag_events={"B":{"sale_phase":"VERIFY","sale_budget_reserved":True}})
        self.phone.frame=self.notice_page("SKILL_CAP_70",kind="STOP_CAP",camp=True)
        with self.assertRaisesRegex(SkillCapReached,"70%") as stop:
            self.engine.step()
        self.engine.suspend(str(stop.exception))
        session=self.data["sessions"]["poco-usb-cmd"]
        self.assertEqual(session["status"],"STOPPED")
        self.assertEqual(session["pending_cycle_run"],cycle)
        self.assertIn("70%",session["pause_reason"])
        self.assertTrue(self.data["accounts"]["test-account"]["bag_events"]["B"]["sale_budget_reserved"])
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_cap_on_initial_screen_never_creates_a_new_cycle(self):
        self.phone.frame=self.notice_page("SKILL_CAP_70",kind="STOP_CAP")
        with self.assertRaisesRegex(SkillCapReached,"70%"):
            self.engine.start()
        self.assertFalse(self.data["runs"])
        self.assertFalse(self.phone.taps)

    def test_cap_on_cold_resume_preserves_outstanding_social_and_past_attempts(self):
        self.engine.start()
        cycle=self.engine.cycle_id
        self.run_state()["cmd_checkpoint"].update(social_phase="RESULT",social_opened_at="started")
        self.run_state().update(social_due=True,completed_laps=2,attempts={"help":2})
        self.engine.suspend("PAUSED")
        self.engine=self.make_engine()
        self.phone.frame=self.notice_page("SKILL_CAP_70",kind="STOP_CAP")
        with self.assertRaises(SkillCapReached):
            self.engine.start()
        run=self.data["runs"][cycle]
        self.assertEqual(run["cmd_checkpoint"]["social_phase"],"RESULT")
        self.assertEqual(run["cmd_checkpoint"]["social_opened_at"],"started")
        self.assertEqual((run["completed_laps"],run["attempts"],run["segment_index"]),(2,{"help":2},1))
        self.assertEqual(self.data["sessions"]["poco-usb-cmd"]["status"],"STOPPED")

    @patch("sleep_zoom.set_far", return_value="最遠視角已確認")
    def test_reentry_waits_for_title_and_camp_preserving_laps_and_social_visit(self, zoom):
        self.engine.start()
        cycle=self.engine.cycle_id
        clock=self.engine.patrol_since
        self.run_state().update(social_due=True,completed_laps=1)
        self.run_state()["cmd_checkpoint"].update(position=[80,40],social_phase="RESULT",social_opened_at="sent")
        self.phone.frame=self.notice_page("TIMEZONE_NOTICE")
        self.phone.next_scene=scene(camp=False)
        self.engine.step()
        self.assertIn("載入",self.engine.step())
        self.phone.frame=self.notice_page("GAME_TITLE")
        self.phone.next_scene=scene()
        self.engine.step()
        self.assertIn("返回營地",self.engine.step())
        # 2026-11-24: every title re-entry re-verifies the farthest view first.
        self.assertIn("最遠視角",self.engine.step())
        self.assertEqual(zoom.call_count,1)
        self.assertIn("結果未確認",self.engine.step())
        self.assertTrue(self.run_state()["social_due"])
        self.assertEqual(self.run_state()["cmd_checkpoint"]["social_phase"],"VERIFY_INTERRUPTED")
        self.assertEqual(self.engine.patrol_since,clock)
        self.assertEqual(self.run_state()["completed_laps"],1)
        self.assertEqual(self.run_state()["cmd_checkpoint"]["position"],[0,0])
        self.assertIsNone(self.run_state()["social_result"])
        self.assertEqual(self.engine.cycle_id,cycle)
        self.assertEqual(len(self.phone.taps),2)
        self.assertFalse(self.phone.swipes)

    @patch("sleep_zoom.set_far", return_value="最遠視角已確認")
    def test_reentry_uses_only_matching_frames_from_the_current_social_visit(self, zoom):
        self.engine.start()
        self.run_state().update(social_due=True,completed_laps=2)
        cp=self.run_state()["cmd_checkpoint"]
        cp.update(social_phase="RESULT",social_opened_at="current")
        self.engine.social_watch="current"
        receipt=scene(camp=False)
        previous=scene(camp=False)
        self.events.social=lambda f,*args,**kw: (EventStep("CONFIRMED",next_phase="RETURN",
            result="NO_NEW_RESEARCH" if f is receipt else "REWARD_CONFIRMED") if f is receipt or f is previous
            else EventStep("WAIT"))
        self.engine.social_images.append(("old-visit",10,previous))
        self.phone.frame=receipt
        self.engine._capture()
        self.engine._capture()
        self.engine.game_restarted("連線中斷")
        self.phone.frame=scene()
        self.engine.step()
        self.assertIn("最遠視角",self.engine.step())
        self.assertIn("已核對",self.engine.step())
        self.assertEqual(self.run_state()["social_result"]["result"],"NO_NEW_RESEARCH")
        self.assertEqual(len(self.run_state()["social_result"]["observations"]),2)
        self.assertTrue(self.engine.social_done)
        self.assertEqual(self.run_state()["cmd_checkpoint"]["social_phase"],"FINISHED")
        self.assertFalse(self.phone.taps)

    def test_cold_replay_reads_only_hash_verified_screenshots_from_the_original_visit(self):
        import patrol_guard as guard
        self.engine.start()
        self.run_state().update(social_due=True,completed_laps=3)
        cp=self.run_state()["cmd_checkpoint"]
        cp.update(social_phase="VERIFY_INTERRUPTED",social_opened_at="original")
        with tempfile.TemporaryDirectory() as tmp, patch.object(guard,"DATA",Path(tmp)):
            path=Path(tmp)/"runs"/"segment"/"screenshots"
            path.mkdir(parents=True)
            frames=[]
            for seq in range(4):
                raw=np.full((2712,1220,3),100+seq,np.uint8)
                _,data=cv2.imencode(".png",raw)
                target=path/((guard.digest(data.tobytes()) if seq!=2 else "not-the-digest")+".png")
                target.write_bytes(data.tobytes())
                frames.append({"visit":"other" if seq==3 else "original","id":str(seq),"evidence":str(target)})
            cp["social_snapshots"]=frames
            seen=[]
            def receipt(img,*args,**kw):
                seen.append(int(img[0,0,0]))
                return EventStep("CONFIRMED",next_phase="RETURN",result="REWARD_CONFIRMED")
            self.events.social=receipt
            self.assertIn("已核對",self.engine.step())
        self.assertEqual(seen,[100,101])
        self.assertEqual(self.run_state()["social_result"]["result"],"REWARD_CONFIRMED")
        self.assertFalse(self.phone.taps)

    @patch("sleep_zoom.set_far", return_value="最遠視角已確認")
    def test_unconfirmed_social_never_reopens_after_title_or_pause_and_only_accepts_positive_receipt(self, zoom):
        self.engine.start()
        cycle=self.engine.cycle_id
        self.run_state().update(social_due=True,completed_laps=3)
        self.run_state()["cmd_checkpoint"].update(social_phase="RESULT",social_opened_at="current")
        self.engine.game_restarted()
        self.engine.step()
        self.assertIn("最遠視角",self.engine.step())
        self.engine.step()
        self.engine.game_restarted()
        self.engine.step()
        self.assertIn("最遠視角",self.engine.step())
        self.engine.step()
        with self.assertRaisesRegex(EngineBlocked,"SOCIAL_UNCONFIRMED"):
            self.engine.step()
        self.assertIsNone(self.run_state()["completed_at"])
        self.engine.suspend("PAUSED")
        self.engine=self.make_engine()
        self.engine.start()
        self.assertEqual(self.engine.cycle_id,cycle)
        self.assertEqual(self.run_state()["cmd_checkpoint"]["social_phase"],"VERIFY_INTERRUPTED")
        self.phone.frame=scene(camp=False)
        self.events.social=lambda *args,**kw: EventStep("TAP",(100,250),"RESULT_RETRY","重新進入")
        self.assertIn("缺少",self.engine.step())
        self.assertFalse(self.phone.taps)
        self.events.social=lambda *args,**kw: EventStep("CONFIRMED",next_phase="RETURN",result="RESEARCH_LIST_VERIFIED")
        self.assertIn("已確認",self.engine.step())
        self.assertEqual(self.run_state()["social_result"]["result"],"RESEARCH_LIST_VERIFIED")
        self.assertFalse(self.phone.taps)

    def test_hot_relaunch_delegates_sale_reconciliation_after_zoom(self):
        self.engine.start()
        cycle=self.engine.cycle_id
        acct=self.data["accounts"]["test-account"]
        acct.update(active_bag_event_id="B",bag_events={"B":{"sale_phase":"VERIFY","sale_budget_reserved":True}})
        self.engine.game_restarted("程序已重開")
        self.engine.suspend("恢復中")
        self.engine.start()
        self.phone.pinch=lambda *args: self.fail("實機輸入")
        self.engine.step()
        calls=[]
        self.engine.sale_flow=Obj(on_camp_after_reentry=lambda e:calls.append(e) or "原交易待核對")
        with patch("sleep_zoom.set_far",return_value="最遠視角已確認") as zoom:
            self.assertIn("最遠視角",self.engine.step())
            zoom.assert_called_once()
        self.assertFalse(calls)
        self.assertIn("待核對",self.engine.step())
        self.assertTrue(calls[0]["sale_budget_reserved"])
        self.assertEqual(self.engine.cycle_id,cycle)

    def test_resume_never_replays_absent_result(self):
        item = Target("ingredient", "apple", (620,1410))
        self.phone.frame = scene(item)
        self.engine.start()
        def disconnected(*args):
            raise OSError("DEVICE_OFFLINE")
        self.phone.tap = disconnected
        with self.assertRaises(OSError):
            self.engine.step()
        self.engine.suspend("DEVICE_OFFLINE")
        self.engine.start()
        self.engine.step()
        self.assertFalse(self.phone.taps)
        self.assertEqual(self.run_state()["cmd_checkpoint"]["tracks"][0]["attempts"], 1)

    def test_bag_dialog_deduplicated_and_no_sale(self):
        self.engine.start()
        dialog = EventStep("BAG_B", (300,1500), reason="B 類")
        self.events.popup = lambda frame, trigger: dialog
        notices = []
        self.phone.notify = lambda kind: notices.append(kind) or "submitted"
        run = self.run_state()
        run["cmd_checkpoint"]["last_target"] = {"kind":"help", "label":"shuckle", "track":"first"}
        self.engine.own_trigger = "BODY"
        self.engine.own_transition_pending = True
        self.phone.frame = scene(camp=False)
        self.engine.step()
        self.engine.own_trigger = "BODY"
        self.engine.step()
        acc = self.data["accounts"]["test-account"]
        self.assertEqual(notices, ["B"])
        self.assertEqual(len(acc["bag_events"]), 1)
        event = acc["bag_events"][acc["active_bag_event_id"]]
        self.assertEqual(event["sale_submission_status"], "NOT_SUBMITTED")
        self.assertEqual(event["prompt_evidence"], "skill_bag_full_user_20261116")
        self.assertEqual(self.phone.taps, [(300,1500)] * 2)

    def test_bag_capacity_releases_only_a_until_original_skill_recovers(self):
        self.engine.start()
        self.engine.suspend("PAUSED")
        account = self.data["accounts"]["test-account"]
        account.update(cmd_ingredient_blocked="A-1", active_bag_event_id="B-1",
            bag_events={"A-1":{}, "B-1":{"blocked_helper":"shuckle", "sale_budget_reserved": True}})
        self.phone.frame = scene(camp=False)
        self.events.bag_space = lambda frame: (80,100)
        with self.assertRaisesRegex(EngineBlocked, "80/100"):
            self.engine.start()
        account = self.data["accounts"]["test-account"]
        self.assertIsNone(account["cmd_ingredient_blocked"])
        self.assertEqual(account["active_bag_event_id"], "B-1")
        self.assertTrue(account["bag_events"]["B-1"]["sale_budget_reserved"])
        helper = Target("help", "shuckle", (600,1300), (600,1100))
        self.phone.frame = scene(helper)
        self.engine.start()
        self.engine.step()
        self.assertFalse(self.phone.taps)  # same species alone is insufficient
        self.engine._same_blocked_helper = lambda *args: True
        self.engine.step()
        self.engine.step()
        self.assertEqual(self.phone.taps, [helper.point])
        self.assertEqual(self.data["accounts"]["test-account"]["active_bag_event_id"], "B-1")
        verified = EventStep("WAIT", result="INGREDIENT_SKILL_CONFIRMED", reason="原幫手發動食材技能",skill_actor="壺壺")
        self.engine._verify_skill(verified, verified, "B-1", self.phone.frame)
        account = self.data["accounts"]["test-account"]
        self.assertIsNone(account["active_bag_event_id"])
        self.assertTrue(account["bag_events"]["B-1"]["sale_budget_reserved"])

    def test_bag_space_single_or_disagreeing_frames_do_not_release_event(self):
        self.engine.start()
        self.engine.suspend("PAUSED")
        account = self.data["accounts"]["test-account"]
        account.update(cmd_ingredient_blocked="A", bag_events={"A":{}})
        readings = iter([(88,100), (100,100)])
        self.events.bag_space = lambda _: next(readings)
        self.phone.frame = scene(camp=False)
        self.engine.start()
        self.assertEqual(self.data["accounts"]["test-account"]["cmd_ingredient_blocked"], "A")

    def test_positive_social_keeps_result_if_return_interrupted(self):
        self.engine.start()
        for _ in range(28):
            self.engine.step()
        self.run_state()["social_due"] = True
        replies = {"START":EventStep("TAP", (600,2500), "RESULT", "選單"),
                   "RESULT":EventStep("CONFIRMED", next_phase="CAMP", result="REWARD"),
                   "CAMP":EventStep("DONE")}
        self.events.social = lambda frame, phase, **kwargs: replies[phase]
        self.engine.step()
        self.engine.step()
        self.engine.suspend("USER_STOP")
        self.engine.start()
        self.engine.step()
        self.assertTrue(self.engine.step().startswith("COMPLETED"))
        self.assertEqual(self.phone.taps, [(600,2500)])

    def test_one_visit_per_launch_at_completed_cycle_excluding_pauses(self):
        now = [0.0]
        self.engine.clock = lambda: now[0]
        self.data["accounts"]["test-account"]["last_social_success_at"] = "2000-01-01T00:00:00+08:00"
        self.events.social = lambda _, phase, **kw: {
            "START": EventStep("TAP", (600,2500), "MENU"),
            "MENU": EventStep("TAP", (870,2085), "RESULT"),
            "RESULT": EventStep("CONFIRMED", next_phase="RETURN", result="REWARD_CONFIRMED"),
            "RETURN": EventStep("DONE"),
        }[phase]
        self.engine.start()
        now[0] += 7200
        self.engine.suspend("PAUSED")
        now[0] += 30000
        self.engine.start()
        for _ in range(28):
            self.engine.step()
        self.assertTrue(self.engine.step().startswith("COMPLETED"))
        self.engine.step()
        now[0] += 3600
        for _ in range(28):
            self.engine.step()
        self.assertFalse(self.phone.taps)
        self.assertEqual(self.run_state()["completed_laps"], 3)
        self.phone.frame = scene(home=False)
        self.run_state()["cmd_checkpoint"]["home_position"] = [450, 0]
        self.engine.step()
        self.assertFalse(self.phone.taps)
        self.phone.frame = scene()
        self.engine.step()
        self.phone.rejections = 1
        self.engine.step()
        self.assertIsNone(self.data["accounts"]["test-account"].get("last_social_opened_at"))
        for _ in range(4):
            self.engine.step()
        self.assertEqual(self.phone.taps, [(600,2500), (870,2085)])
        now[0] += 20000
        for _ in range(31):
            self.engine.step()
        self.assertEqual(len(self.phone.taps), 2)

    def test_restarting_same_cycle_resets_timer_and_preserves_drops(self):
        now = [0.0]
        self.engine.clock = lambda: now[0]
        self.engine.start()
        now[0] += 11000
        self.engine.step()
        cycle = self.engine.cycle_id
        self.engine.suspend("USER_STOP")
        self.engine = self.make_engine()
        self.engine.clock = lambda: now[0]
        self.engine.start()
        self.assertEqual(self.engine.cycle_id, cycle)
        item = Target("berry", "oran", (620,1410))
        self.phone.frame = scene(item)
        self.phone.next_scene = scene()
        self.engine.step()
        now[0] += 10799
        while self.engine.cycle_id:
            self.engine.step()
        self.assertEqual(self.phone.taps, [item.point])

    def test_restart_inside_previous_research_only_returns_to_camp(self):
        self.engine.start()
        run = self.run_state()
        run["social_due"] = True
        run["cmd_checkpoint"]["social_phase"] = "RESULT"
        self.engine.suspend("DEVICE_OFFLINE")
        self.engine = self.make_engine()
        self.phone.frame = scene(camp=False,home=False)
        self.events.social = lambda _, phase, **kw: {
            "EXIT_PREVIOUS": EventStep("TAP", (170,2527), "RETURN_MENU"),
            "RETURN_MENU": EventStep("DONE"),
        }[phase]
        self.engine.start()
        self.assertEqual(self.run_state()["cmd_checkpoint"]["social_phase"], "EXIT_PREVIOUS")
        self.engine.step()
        self.phone.frame = scene()
        self.engine.step()
        self.assertFalse(self.run_state()["social_due"])
        self.assertFalse(self.engine.social_done)
        self.assertEqual(self.phone.taps, [(170,2527)])

    def test_stopped_cmd_cannot_stop_a_newly_resumed_controller(self):
        self.engine.start()
        self.engine.suspend("PAUSED")
        previous = self.engine
        self.engine = self.make_engine()
        self.engine.start()
        self.assertFalse(previous.stop_session())
        self.assertEqual(self.run_state()["status"], "ACTIVE")
        self.engine.suspend("PAUSED")
        self.assertTrue(self.engine.stop_session())
        self.assertEqual(self.data["sessions"][self.engine.session_id]["status"], "STOPPED")

    def test_post_swipe_can_only_supply_first_observation_once(self):
        self.engine.start()
        self.engine.step()
        count = self.phone.capture_count
        self.engine.step()
        # One new pre-action photo and one new post-action photo. Fake phone
        # does not count the real IO dispatcher's independent preflight frame.
        self.assertEqual(self.phone.capture_count - count, 2)
        self.engine.suspend("PAUSED")
        self.assertIsNone(self.engine.recent_view)

    def test_return_seeks_measured_middle_not_another_perimeter_lap(self):
        self.engine.start()
        cp = self.run_state()["cmd_checkpoint"]
        cp.update(position=[1000,-500], edges={"left":1000,"right":-1000,"up":500,"down":-500})
        view = scene(home=False)
        with patch.object(self.engine, "_move", return_value="move") as move:
            self.engine._return_home(view, view, view, self.run_state(), cp)
        self.assertEqual(move.call_args.args[-1], "right")
        self.assertEqual(move.call_args.kwargs["distance"], 1000)
        self.engine.suspend("PAUSED")
        self.engine.start()
        self.assertFalse(self.run_state()["cmd_checkpoint"]["edges"])

    def prepare_home_search(self):
        self.engine.start()
        for _ in range(28):
            self.engine.step()
        cp = self.run_state()["cmd_checkpoint"]
        cp.update(home_position=None, edges={})
        self.engine.recent_view = None
        self.phone.frame = scene(home=False)

    def test_home_interior_probes_stop_after_eight_and_keep_laps(self):
        self.prepare_home_search()
        self.vision.motion_result = "MOVED"
        self.vision.last_shift = (-200, 0)
        for index in range(8):
            expected = ("right", "up")[index % 2]
            self.assertIn("home-interior:" + expected, self.engine.step())
            if index == 2:
                self.engine.suspend("PAUSED")
                self.engine.start()
        self.assertIn("home:right", self.engine.step())
        self.assertEqual(self.run_state()["completed_laps"], 3)
        self.assertIsNone(self.run_state()["completed_at"])

    def test_home_probe_still_does_not_mark_boundary_or_home(self):
        self.prepare_home_search()
        self.assertIn("home-interior:right", self.engine.step())
        cp = self.run_state()["cmd_checkpoint"]
        self.assertTrue(cp["home_interior_closed"])
        self.assertFalse(cp["edges"])
        self.assertIsNone(self.run_state()["completed_at"])
        self.assertIn("home:right", self.engine.step())

    def test_transient_missed_bubble_reacquired_with_new_pose_point(self):
        self.engine.start()
        old = Target("help", "dragonite", (520,1360), (520,1130))
        new = Target("help", "dragonite", (575,1360), (524,1136))
        sequence = [scene(old), scene(), scene(), scene(new), scene(), scene(), scene()]  # v12: +1 post-tap observation
        with patch.object(self.phone, "capture", side_effect=sequence):
            self.engine.step()
        self.assertEqual(self.phone.taps, [new.point])
        self.assertFalse(self.phone.swipes)

    def test_one_old_detection_alone_never_produces_harvest(self):
        self.engine.start()
        old = Target("help", "dragonite", (520,1360), (520,1130))
        sequence = [scene(old), scene(), scene(), scene(), scene()]
        with patch.object(self.phone, "capture", side_effect=sequence) as capture:
            self.engine.step()
        self.assertEqual(capture.call_count, 5)
        self.assertFalse(self.phone.taps)
        self.assertEqual(len(self.phone.swipes), 1)

    def test_berry_retries_at_independently_visible_second_core_only_once(self):
        self.engine.start()
        berry=Target('berry','yacheberry',(392,1490),alternate=(401,1492))
        self.phone.frame=scene(berry)
        self.assertIn('PRESENT',self.engine.step())
        self.assertIn('PRESENT',self.engine.step())
        self.engine.step()
        self.assertEqual(self.phone.taps,[berry.point,berry.alternate])

    def test_outer_ring_item_is_reframed_before_it_can_be_tapped(self):
        self.engine.start()
        berry=Target('berry','lumberry',(610,585))
        self.phone.frame=scene()
        self.phone.frame.observed_drops=(berry,)
        self.engine.step()
        self.assertFalse(self.phone.taps)
        self.assertEqual(len(self.phone.swipes),1)
        self.assertTrue(self.run_state()['cmd_checkpoint']['pending_drops'])

    def test_stationary_camera_required_for_reacquired_target(self):
        self.engine.start()
        target = Target("candy", "dragonite", (520,1360), (520,1130))
        self.phone.frame = scene(target)
        self.vision.motion_result = "MOVED"
        self.engine.step()
        self.assertFalse(self.phone.taps)
        self.assertFalse(self.phone.swipes)
        self.assertIn("鏡頭穩定",self.engine.step())
        self.vision.motion_result = "NO_MOVEMENT_CONFIRMED"
        self.engine.step()
        self.assertEqual(self.phone.taps,[target.point])

    def test_visible_help_checked_before_returning_after_final_lap(self):
        self.engine.start()
        for _ in range(28):
            self.engine.step()
        target = Target("help", "dragonite", (520,1360), (520,1130))
        self.phone.frame = scene(target, home=True)
        message = self.engine.step()
        self.assertEqual(self.phone.taps, [target.point])
        self.assertIn("dragonite", message)
        self.assertIsNone(self.run_state()["completed_at"])

    def test_visible_unconfirmed_helper_is_rechecked_next_cycle(self):
        self.prepare_home_search()
        dragonite = Target("help", "dragonite", (520,1360), (520,1130))
        shuckle = Target("help", "shuckle", (900,1360), (900,1130))
        finish_frames = [scene(shuckle), scene(), scene(), scene(dragonite)]
        with patch.object(self.phone, "capture", side_effect=finish_frames):
            self.assertIn("已保留局部複查",self.engine.step())
        self.assertFalse(self.phone.taps)
        self.phone.frame=scene()
        self.engine.step()
        frames = [scene(dragonite),scene(dragonite),scene(),scene(),scene()]  # v12: +1 post-tap observation
        with patch.object(self.phone, "capture", side_effect=frames):
            self.engine.step()
        self.assertEqual(self.phone.taps, [dragonite.point])

    def test_help_then_four_distinct_fruits_before_patrol(self):
        self.engine.start()
        body = Target("help","heracross",(500,1450),(500,1210))
        other = Target("help","dragonite",(900,1390),(900,1180))
        berries = [Target("berry","lumberry",(x,1700)) for x in (780,830,870,915)]
        self.phone.frame = scene(body)
        self.phone.next_scene = scene(*berries, other)
        self.engine.step()
        self.assertEqual(len(self.run_state()["cmd_checkpoint"]["pending_drops"]), 4)
        self.phone.next_scene = scene(*berries)
        self.engine.step()
        self.assertEqual(self.phone.taps[-1], other.point)
        for index, fruit in enumerate(berries):
            self.phone.next_scene = scene(*berries[index+1:])
            self.engine.step()
            self.assertEqual(self.phone.taps[-1],fruit.point)
        self.assertFalse(self.phone.swipes)
        cp = self.run_state()["cmd_checkpoint"]
        self.assertFalse(cp["pending_drops"])
        self.assertEqual(sum(t["state"]=="DEPARTED" for t in cp["tracks"]),4)

    def test_candy_help_drops_then_feet_before_patrol(self):
        self.engine.start()
        candy = Target("candy","shuckle",(280,1400),(280,1240))
        help_ = Target("help","dragonite",(760,1420),(760,1220))
        berry = Target("berry","lumberry",(830,1520))
        self.phone.frame = scene(berry,help_,candy)
        for remaining in ((berry,help_),(berry,),()):
            self.phone.next_scene = scene(*remaining)
            self.engine.step()
        self.assertEqual(self.phone.taps,[candy.point,help_.point,berry.point])
        self.assertFalse(self.phone.swipes)
        self.engine.step()
        self.assertEqual(len(self.phone.swipes),1)

    def test_flickering_candy_delays_verified_help_and_drop(self):
        self.engine.start()
        candy = Target("candy","shuckle",(280,1400),(280,1220))
        help_ = Target("help","dragonite",(760,1420),(760,1220))
        berry = Target("berry","lumberry",(830,1520))
        frames = [scene(candy,berry,help_),scene(berry,help_),scene(berry,help_),scene(candy,berry,help_),
                  scene(berry,help_),scene(berry,help_),scene(berry,help_)]  # v12: +1 post-tap observation
        with patch.object(self.phone,"capture",side_effect=frames):
            self.engine.step()
        self.assertEqual(self.phone.taps,[candy.point])

    def test_unassigned_candy_never_allows_a_lower_priority_tap(self):
        self.engine.start()
        help_ = Target("help","dragonite",(760,1420),(760,1220))
        self.phone.frame = scene(help_,unresolved=("candy",))
        self.assertIn("已保留局部複查",self.engine.step())
        self.engine.step()
        self.assertFalse(self.phone.taps)
        self.assertTrue(self.phone.swipes)

    def test_known_helper_before_same_rank_clipped_owner_then_reframe_down(self):
        self.engine.start()
        known = Target("help","shuckle",(155,1237),(145,1055))
        edge = ("help",(42,1882),None)
        self.phone.frame = scene(known,edges=(edge,))
        self.phone.next_scene = scene(edges=(edge,))
        with patch.object(self.engine,"_drop_locations",side_effect=AssertionError("lower-priority lookup")):
            self.engine.step()
        self.assertEqual(self.phone.taps,[known.point])
        with patch.object(self.engine,"_move",wraps=self.engine._move) as move:
            self.engine.step()
        self.assertEqual(move.call_args.args[5:7],("reframe-bubble-help","down"))
        self.assertEqual(len(self.phone.swipes),1)

    def test_walking_pair_requires_one_recognised_owner_on_both_frames(self):
        old = Target("help","shuckle",(155,1237),(145,1055))
        new = Target("help","shuckle",(75,1242),(72,1055))
        a = scene(old,helpers=(("shuckle",old.point),))
        b = scene(new,helpers=(("shuckle",new.point),))
        self.assertEqual(self.engine._same_harvest(old,a,b),new)
        self.assertEqual(self.engine._same_harvest(new,b,a),old)
        # A second same-species body near the walker makes ownership ambiguous.
        b.helpers += (("shuckle",(230,1237)),)
        self.assertIsNone(self.engine._same_harvest(old,a,b))
        # 2026-11-24: one far away (e.g. two Heracross across the camp) no longer
        # blocks re-matching the walker that carries this balloon.
        b.helpers = (("shuckle",new.point),("shuckle",(700,1237)))
        self.assertEqual(self.engine._same_harvest(old,a,b),new)
        far_bubble = Target("help","shuckle",(700,1237),(700,1055))
        b.targets += (far_bubble,)
        self.assertEqual(self.engine._same_harvest(old,a,b),new)
        near_bubble = Target("help","shuckle",(260,1237),(250,1055))
        b.targets = (new, near_bubble)
        b.helpers = (("shuckle",new.point),("shuckle",near_bubble.point))
        self.assertIsNone(self.engine._same_harvest(old,a,b))
        b.targets = (new,)
        b.helpers = (("shuckle",new.point),)
        b.unresolved_bubbles = ("help",)
        self.assertIsNone(self.engine._same_harvest(old,a,b))

    def test_body_preflight_updates_wal_and_uses_native_point_from_latest_live_image(self):
        project = Path(__file__).resolve().parents[1]
        directory = project/"patrol_data/runs/2026-11-20/cmd-152805-9a7726d0/screenshots"
        paths = [next(directory.glob(prefix+"*.png"),None) for prefix in ("40580","9f937")]
        if any(p is None for p in paths):
            self.skipTest("需本地 15:29 壺壺實錄")
        self.engine.start()
        self.engine.vision = Vision(project)
        a,b = (cv2.imdecode(np.fromfile(p,np.uint8),1) for p in paths)
        old,new = (self.engine.vision.inspect(img) for img in (a,b))
        previous = next(t for t in old.targets if t.label=="shuckle" and t.kind=="help")
        latest = next(t for t in new.targets if t.label=="shuckle" and t.kind=="help")
        self.assertTrue(self.engine._collect_stationary(old,new))
        self.assertFalse(self.engine._collect_stationary(old,old))
        self.phone.frame = b
        def dispatch(frame,*coords):
            selected = self.engine.before_harvest(frame,b)
            wal = self.run_state()["cmd_checkpoint"]["intent"]
            self.assertEqual(wal["status"],"PLANNED")
            self.assertEqual(tuple(wal["point"]),selected)
            self.phone.taps.append(selected)
        with patch.object(self.phone,"tap",side_effect=dispatch):
            self.engine._harvest(a,previous,old)
        self.assertEqual(self.phone.taps,[latest.point])
        target = self.run_state()["cmd_checkpoint"]["last_target"]
        self.assertEqual(target["point"],list(latest.point))
        if previous != latest:
            self.assertIn("fresh-help",target["before"])

    def test_edge_candy_preempts_help_then_requires_new_in_square_observations(self):
        self.engine.start()
        candy = Target("candy","shuckle",(300,1030),(300,865))
        help_ = Target("help","dragonite",(760,1420),(760,1220))
        self.phone.frame = scene(help_,edges=(("candy",(300,715),(300,880)),))
        self.engine.step()
        self.assertFalse(self.phone.taps)
        self.assertEqual(self.run_state()["attempts"], {"reframe-bubble-candy":1})
        self.engine.recent_view=None
        self.phone.frame=scene(help_,candy)
        self.engine.step()
        self.assertEqual(self.phone.taps,[candy.point])

    def test_same_offscreen_help_cannot_trigger_unbounded_reframing(self):
        self.engine.start()
        self.phone.frame = scene(edges=(("help",(500,715),(500,870)),))
        for _ in range(3):
            self.engine.step()
        self.assertIn("已保留局部複查",self.engine.step())
        self.assertEqual(self.run_state()["attempts"]["reframe-bubble-help"],2)
        self.assertFalse(self.phone.taps or self.run_state()["direction_stages"])

    def test_occluded_feet_get_one_local_reframe_and_continue_patrol(self):
        self.engine.start()
        self.phone.frame = scene(helpers=(("dragonite",(1080,1560)),),feet=("UNKNOWN","UNKNOWN"))
        self.engine.step()
        self.assertEqual(self.run_state()["attempts"],{"recheck-feet":1})
        self.engine.step()
        self.assertIn("已保留局部複查",self.engine.step())
        self.assertEqual(self.run_state()["attempts"]["recheck-feet"],1)
        self.assertGreater(len(self.phone.swipes),1)
        self.assertFalse(self.run_state()["direction_stages"])

    def test_feet_recheck_pans_are_capped_per_stage_even_if_flag_is_cleared(self):
        # 2026-11-24 v7: a clear-view step popped feet_reframe every other step,
        # so the pan repeated 10+ times and undid the patrol direction.
        self.engine.start()
        self.phone.frame = scene(helpers=(("dragonite",(1080,1560)),),feet=("UNKNOWN","UNKNOWN"))
        from collections import Counter
        pans = Counter()
        for _ in range(8):
            self.engine.recent_view = None
            run = self.run_state()
            cp = run["cmd_checkpoint"]
            cp.pop("feet_reframe", None)
            stage = self.engine._feet_stage(run, cp)
            before = run["attempts"].get("recheck-feet", 0)
            self.engine.step()
            pans[stage] += self.run_state()["attempts"].get("recheck-feet", 0) - before
        self.assertTrue(pans)
        self.assertLessEqual(max(pans.values()), loop.FEET_PANS_PER_STAGE)
        self.assertIn(loop.FEET_PANS_PER_STAGE, pans.values())

    def test_no_corridor_reobserves_without_input_before_halting(self):
        self.engine.start()
        self.phone.frame = scene()
        with patch.object(self.vision, "drag", return_value=None):
            for n in range(1, loop.NO_PATH_REOBSERVE + 1):
                self.engine.recent_view = None
                self.assertIn(f"重新觀察（{n}/{loop.NO_PATH_REOBSERVE}）", self.engine.step())
            self.assertFalse(self.phone.swipes or self.phone.taps)
            self.engine.recent_view = None
            with self.assertRaisesRegex(EngineBlocked, "PROTECTED_REGION_UNCERTAIN"):
                self.engine.step()
        self.assertNotIn("no_path", self.run_state()["cmd_checkpoint"])

    def test_no_corridor_counter_resets_after_a_real_drag(self):
        self.engine.start()
        self.phone.frame = scene()
        with patch.object(self.vision, "drag", return_value=None):
            self.engine.recent_view = None
            self.engine.step()
        self.assertEqual(self.run_state()["cmd_checkpoint"]["no_path"]["count"], 1)
        self.engine.recent_view = None
        self.engine.step()
        self.assertTrue(self.phone.swipes)
        self.assertNotIn("no_path", self.run_state()["cmd_checkpoint"])

    def test_empty_unknown_feet_use_two_captures_but_real_pending_drop_keeps_four(self):
        self.engine.start()
        current = scene(helpers=(("heracross",(1080,1560)),), feet=("UNKNOWN","UNKNOWN"))
        self.phone.frame = current
        self.run_state()["cmd_checkpoint"]["feet_reframe"] = True
        self.engine.recent_view = None
        with patch.object(self.phone,"capture",wraps=self.phone.capture) as capture, \
                patch.object(self.vision,"inspect",wraps=self.vision.inspect) as inspect, \
                patch.object(self.engine,"_move",return_value="planned patrol"):
            self.assertIn("已保留局部複查", self.engine.step())
            self.assertEqual((capture.call_count,inspect.call_count), (2,2))
        cp = self.run_state()["cmd_checkpoint"]
        self.assertEqual(self.vision.feet_status(current), "UNKNOWN")
        self.assertTrue(cp["deferred_collection"])
        drop = {"id":"hidden-drop", "kind":"berry", "label":"oran", "state":"PRESENT",
                "source_point":[600,1400], "world":[600,1400], "attempts":2, "unlocated":True}
        cp["pending_drops"] = [deepcopy(drop)]
        self.engine.recent_view = None
        with patch.object(self.phone,"capture",wraps=self.phone.capture) as capture, \
                patch.object(self.vision,"inspect",wraps=self.vision.inspect) as inspect, \
                patch.object(self.engine,"_move",return_value="planned patrol"):
            self.engine.step()
            self.assertEqual((capture.call_count,inspect.call_count), (4,4))
        self.assertEqual(self.run_state()["cmd_checkpoint"]["pending_drops"], [drop])
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_unknown_feet_with_owner_or_bubble_keeps_extra_observations(self):
        self.engine.start()
        current = scene(helpers=(("heracross",(1080,1560)),), feet=("UNKNOWN","UNKNOWN"))
        self.phone.frame = current
        cp = self.run_state()["cmd_checkpoint"]
        cp["feet_reframe"] = True
        cp["feet_owners"] = {"triggered-owner": {"label":"heracross", "point":[600,1300],
            "world":[600,1300], "unlocated":True, "checks":0}}
        self.engine.recent_view = None
        with patch.object(self.phone,"capture",wraps=self.phone.capture) as capture, \
                patch.object(self.engine,"_move",return_value="planned patrol"):
            self.engine.step()
            self.assertEqual(capture.call_count, 4)
        cp = self.run_state()["cmd_checkpoint"]
        self.assertEqual(cp["feet_owners"]["triggered-owner"]["checks"], 1)
        cp["feet_owners"] = {}
        self.phone.frame = scene(helpers=current.helpers, feet=current.feet, unresolved=("help",))
        self.engine.recent_view = None
        with patch.object(self.phone,"capture",wraps=self.phone.capture) as capture, \
                patch.object(self.engine,"_move",return_value="planned patrol"):
            self.engine.step()
            self.assertEqual(capture.call_count, 4)
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_visible_drops_at_exhausted_feet_cannot_be_called_clear(self):
        self.engine.start()
        berry = Target("berry","lumberry",(830,1520))
        self.phone.frame = scene(berry,feet=("DROPS","DROPS"))
        for _ in range(3):
            self.engine.step()
        self.assertIn("嘗試上限",self.engine.step())
        self.assertEqual(self.phone.taps,[berry.point,berry.point])
        self.assertEqual(self.run_state()["cmd_checkpoint"]["tracks"][0]["state"],"PRESENT")

    def test_missing_owner_after_body_keeps_foot_check_open(self):
        self.engine.start()
        help_ = Target("help","dragonite",(760,1420),(760,1220))
        self.phone.frame = scene(help_,helpers=((help_.label,help_.point),))
        self.phone.next_scene = scene()
        self.engine.step()
        self.assertIn("幫手已走動",self.engine.step())
        self.assertEqual(len(self.phone.swipes),1)
        self.engine.recent_view=None
        self.phone.frame = scene(helpers=((help_.label,help_.point),))
        self.engine.step()
        self.assertEqual(len(self.phone.swipes),2)

    def test_confirmed_berry_then_rock_at_feet_can_complete_without_pausing(self):
        self.prepare_home_search()
        fruit=Target("berry","lumberry",(155,1395))
        self.phone.frame=scene(fruit)
        empty=scene(helpers=(("shuckle",(152,1237)),),feet=("UNKNOWN","UNKNOWN"))
        self.phone.next_scene=empty
        self.assertIn("DEPARTED",self.engine.step())
        self.engine.step()  # one local reframe
        cycle=self.engine.cycle_id
        self.assertIn("COMPLETED",self.engine.step())
        prior=self.data["runs"][cycle]["cmd_checkpoint"]
        self.assertEqual([t["state"] for t in prior["tracks"]],["DEPARTED"])
        self.assertTrue(prior["deferred_collection"])
        self.assertEqual(self.phone.taps,[fruit.point])

    def test_one_early_flying_berry_then_two_ground_observations_confirms_departure(self):
        self.engine.start()
        fruit=Target("berry","lumberry",(152,1395))
        frames=[scene(fruit),scene(fruit),scene(fruit),scene(),scene()]
        with patch.object(self.phone,"capture",side_effect=frames):
            self.assertIn("DEPARTED",self.engine.step())
        self.assertEqual(self.phone.taps,[fruit.point])

    def test_recorded_reborn_salamence_bubble_separated_by_two_empty_observations(self):
        r=Path(__file__).resolve().parents[1]
        folder=r/"patrol_data/runs/2026-11-20"
        paths=[next(folder.glob("*/screenshots/"+p+"*.png"),None) for p in ("48719012","af3d852a","adbb27ae","1f8b96b7")]
        if any(p is None for p in paths):
            self.skipTest("需本地 14:54 與 15:42 的暴飛龍實錄")
        self.engine.start()
        self.engine.vision=Vision(r)
        cp=self.run_state()["cmd_checkpoint"]
        track={"id":"first","kind":"help","label":"salamence","attempts":1,"state":"UNKNOWN","unlocated":True,
               "before":str(paths[0]),"after":str(paths[1]),"source_point":[662,1572],"world":[662,1572]}
        cp["tracks"].append(track)
        current=self.engine._source_view(paths[3])
        target=next(t for t in current.targets if t.label=="salamence")
        self.assertFalse(self.engine._eligible(target,self.run_state(),cp,{},current))
        cp["tracks"].append({"id":"other","kind":"berry","state":"DEPARTED","label":"yacheberry","attempts":1,
                             "before":str(paths[2]),"world":[562,1802]})
        self.assertTrue(self.engine._eligible(target,self.run_state(),cp,{},current))
        self.assertEqual(self.engine._old_bubble_cleared(track,cp),tuple(str(p) for p in paths[1:3]))
        self.assertEqual(track["attempts"],1)

    def test_top_and_bottom_bubbles_spend_independent_reframe_budgets(self):
        self.engine.start()
        top=("help",(500,710),(500,870))
        bottom=("help",(570,1885),None)
        for edge in (top,top,bottom,bottom,top):
            self.engine.recent_view=None
            self.phone.frame=scene(edges=(edge,))
            self.engine.step()
        cp=self.run_state()["cmd_checkpoint"]
        self.assertEqual(sorted(s["count"] for s in cp["bubble_reframe"]["sites"]),[2,2])
        self.assertEqual(self.run_state()["attempts"]["reframe-bubble-help"],4)

    def test_skill_camera_waits_then_reanchors_without_spending_a_direction(self):
        import time
        self.engine.start()
        cp=self.run_state()["cmd_checkpoint"]
        cp["position"]=[100,250]
        cp["pending_drops"].append({"id":"h","kind":"ingredient","label":"honey","world":[620,1165],
                                    "state":"SEEN","attempts":0})
        self.engine.skill_started=time.monotonic()
        self.engine.skill_return=True
        self.vision.motion_result="MOVED"
        for _ in range(8):
            self.assertIn("等待技能",self.engine.step())
        self.vision.motion_result="NO_MOVEMENT_CONFIRMED"
        self.assertIn("鏡頭已穩定",self.engine.step())
        cp=self.run_state()["cmd_checkpoint"]
        self.assertTrue(cp["pending_drops"][0]["unlocated"])
        self.assertEqual(cp["position"],[0,0])
        self.assertFalse(self.phone.swipes or self.phone.taps)

    def test_only_confirmed_blocked_ingredients_can_be_skipped_at_feet(self):
        self.engine.start()
        apple = Target("ingredient","apple",(830,1520))
        self.data["accounts"]["test-account"]["cmd_ingredient_blocked"] = "A1"
        self.phone.frame = scene(apple,feet=("DROPS","CLEAR"))
        self.engine.step()
        self.assertFalse(self.phone.taps)
        self.assertEqual(len(self.phone.swipes),1)

    def test_candy_on_final_preflight_defers_planned_berry_and_restores_its_budget(self):
        self.engine.start()
        candy = Target("candy","shuckle",(280,1400),(280,1220))
        berry = Target("berry","lumberry",(830,1520))
        self.phone.frame = scene(berry)
        def final_capture(frame,*args):
            self.phone.frame = scene(berry,candy)
            self.phone.before_harvest(frame,self.phone.frame)
        with patch.object(self.phone,"tap",side_effect=final_capture):
            self.assertIn("未送出",self.engine.step())
        self.assertEqual(self.run_state()["cmd_checkpoint"]["pending_drops"][0]["attempts"],0)
        self.engine.step()
        self.assertEqual(self.phone.taps,[candy.point])

    def test_initially_missed_previous_drop_forces_local_rescan_before_swipe(self):
        self.engine.start()
        target = Target("ingredient","apple",(650,1420))
        old = scene(target)
        self.engine._remember_drops(old,old)
        frames = [scene(), scene(), scene(target), scene(target), scene(), scene()]
        with patch.object(self.phone,"capture",side_effect=frames):
            self.engine.step()
        self.assertEqual(self.phone.taps,[target.point])
        self.assertFalse(self.phone.swipes)

    def test_occluded_old_drop_later_empty_is_a_visible_site_not_a_verified_pick(self):
        self.engine.start()
        target = Target("berry","lumberry",(650,1420))
        self.engine._remember_drops(scene(target),scene(target))
        with patch.object(self.vision,"ground",return_value=False):
            self.assertIn("0 處可見空地",self.engine.step())
        self.engine.step()
        item = self.run_state()["cmd_checkpoint"]["pending_drops"][0]
        self.assertEqual((item["state"],item["attempts"]),("NO_LONGER_VISIBLE",0))
        self.assertFalse(self.phone.taps)

    def test_distinct_nearby_fruit_keep_separate_two_tap_limits(self):
        self.engine.start()
        a,b = (Target("berry","lumberry",(x,1470)) for x in (630,670))
        self.phone.frame = scene(a,b)
        for _ in range(4):
            self.engine.step()
        self.assertEqual(self.phone.taps,[a.point,a.point,b.point,b.point])
        self.assertEqual(sorted(t["attempts"] for t in self.run_state()["cmd_checkpoint"]["tracks"]),[2,2])

    def test_one_recovery_pan_is_not_patrol_progress_or_coordinate_replay(self):
        self.engine.start()
        fruit = Target("berry","lumberry",(100,1400))
        self.engine._remember_drops(scene(fruit),scene(fruit))
        cp = self.run_state()["cmd_checkpoint"]
        cp["position"] = [-400,0]
        key = "recover-drop:" + cp["pending_drops"][0]["id"]
        self.engine.step()
        self.assertEqual(self.run_state()["attempts"], {key:1})
        self.assertEqual(self.run_state()["cmd_checkpoint"]["pending_drops"][0]["reposition_count"],1)
        self.assertEqual(self.run_state()["completed_laps"],0)
        self.assertFalse(self.phone.taps)
        self.engine.step()
        self.assertEqual(self.run_state()["attempts"][key],1)

    def test_ambiguously_related_old_attempt_allows_one_fresh_tap(self):
        self.engine.start()
        fruit = Target("berry","lumberry",(508,1125))
        cp = self.run_state()["cmd_checkpoint"]
        cp["tracks"].append({"id":"old","kind":"berry","label":"lumberry","attempts":1,"state":"UNKNOWN",
                            "unlocated":True,"world":[555,1890],"source_point":[555,1890]})
        self.phone.frame = scene(fruit)
        self.engine.step()
        self.engine.step()
        self.assertEqual(self.phone.taps,[fruit.point])
        new = self.run_state()["cmd_checkpoint"]["tracks"][-1]
        self.assertEqual(new["attempts"],1)
        self.assertEqual(new["possible_prior_ids"],["old"])

    def test_registered_drop_site_reused_until_camera_is_invalidated(self):
        self.engine.start()
        cp=self.run_state()["cmd_checkpoint"]
        fruit=Target("berry","lumberry",(650,1450))
        cp["pending_drops"].append({"id":"old","kind":fruit.kind,"label":fruit.label,"state":"SEEN",
                                   "attempts":0,"unlocated":True,"world":[300,1400],"source_point":[300,1400]})
        cp["position"]=[25,0]
        ref,current=scene(fruit),scene()
        with patch.object(self.engine,"_source_view",return_value=ref), patch.object(
                self.vision,"register",return_value=(350,50),create=True) as register:
            self.engine._drop_locations(cp,{},current,current)
            cp=self.run_state()["cmd_checkpoint"]
            self.assertEqual(cp["pending_drops"][0]["world"],[625,1450])
            self.engine._drop_locations(cp,{},current,scene())
            self.assertEqual(register.call_count,1)
        self.engine.suspend("PAUSED")
        self.engine.start()
        self.assertTrue(self.run_state()["cmd_checkpoint"]["pending_drops"][0]["unlocated"])

    def test_budget_follows_corresponding_site_when_wide_registration_fails(self):
        self.engine.start()
        cp = self.run_state()["cmd_checkpoint"]
        a,b = (Target("berry","lumberry",(x,1470)) for x in (630,700))
        cp["tracks"].append({"id":"exhausted","kind":"berry","label":"lumberry","state":"PRESENT",
                              "attempts":2,"unlocated":True,"world":[220,1300],"source_point":[220,1300]})
        view = scene(a,b)
        self.vision.register = lambda *args:None
        self.vision.same_drop_site = lambda old,p,current,q:q == a.point
        with patch.object(self.engine,"_source_view",return_value=scene(a)):
            self.phone.frame=view
            self.engine.step()
        self.assertEqual(self.phone.taps,[b.point])

    def test_exhausted_site_under_same_helper_does_not_get_a_third_tap_after_pan(self):
        self.engine.start()
        old_fruit = Target("berry","lumberry",(630,1470))
        a,b = (Target("berry","lumberry",(x,1470)) for x in (230,280))
        old = scene(old_fruit,helpers=(("heracross",(600,1350)),))
        new = scene(a,b,helpers=(("heracross",(200,1350)),))
        cp = self.run_state()["cmd_checkpoint"]
        cp["tracks"].append({"id":"exhausted","kind":"berry","label":"lumberry","state":"UNKNOWN",
                              "attempts":1,"possible_prior_ids":["older"],"unlocated":True,
                              "world":list(old_fruit.point),"source_point":list(old_fruit.point)})
        self.vision.register = lambda *args: None
        self.vision.same_drop_site = lambda *args: None
        with patch.object(self.engine,"_source_view",return_value=old):
            self.phone.frame=new
            self.engine.step()
        self.assertEqual(self.phone.taps,[b.point])

    def test_last_preflight_frame_can_defer_swipe_and_persist_a_new_fruit(self):
        self.engine.start()
        fruit = Target("berry","lumberry",(508,1125))
        def preflight(frame,*coords):
            self.phone.frame = scene(fruit)
            self.phone.before_swipe(frame,self.phone.frame)
        with patch.object(self.phone,"swipe",side_effect=preflight):
            self.assertIn("未送出", self.engine.step())
        self.assertEqual(self.run_state()["attempts"]["patrol:seek-left"],0)
        self.phone.next_scene=scene()
        self.engine.step()
        self.assertEqual(self.phone.taps,[fruit.point])

    def test_recorded_heracross_four_berries_survive_pan_and_old_unknown(self):
        project = Path(__file__).resolve().parents[1]
        runs = project / "patrol_data/runs/2026-11-20"
        inputs = [("cmd-142132-98c8f1d7","24d97e880"),("cmd-143021-cb59045c","6e66b169"),
                  ("cmd-143021-cb59045c","f04922b6")]
        files = [next((runs/directory/"screenshots").glob(prefix+"*.png"),None) for directory,prefix in inputs]
        if any(path is None for path in files):
            self.skipTest("需本地 14:31 採集實錄")
        self.engine.start()
        self.engine.vision = Vision(project)
        original, first, after = files
        def read(path):
            data = cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
            return data,self.engine.vision.inspect(data)
        img,view = read(first)
        _,later = read(after)
        cp = self.run_state()["cmd_checkpoint"]
        cp["tracks"].append({"id":"legacy","kind":"berry","label":"lumberry","attempts":1,
                             "state":"UNKNOWN","world":[555,1890],"unlocated":True,"before":str(original)})
        self.engine._remember_drops(img,view,source=str(first))
        cp = self.run_state()["cmd_checkpoint"]
        # v17d (drops are no longer hidden by helper boxes): the genuine yache
        # berry beside Shuckle at (855,600) is now recorded too.
        self.assertEqual(sorted(t["label"] for t in cp["pending_drops"]), ["lumberry"]*4 + ["yacheberry"])
        cp["pending_drops"] = [t for t in cp["pending_drops"] if t["label"] == "lumberry"]
        for item in cp["pending_drops"]:
            item["unlocated"] = True
        shift = self.engine.vision.register(view,later)
        self.assertIsNotNone(shift)
        self.assertLess(abs(shift[0]+572),3)
        berries = [t for t in later.targets if t.label == "lumberry"]
        self.assertEqual(len(berries),4)
        ids = set()
        for fruit in berries:
            matched = self.engine._track(fruit,cp,later)
            ids.add(matched["id"])
            self.assertLess(abs(fruit.point[0]-(matched["source_point"][0]+shift[0])),8)
            self.assertTrue(self.engine._eligible(fruit,self.run_state(),cp,{},later))
        self.assertEqual(len(ids),4)
        capped = self.engine._track(berries[0],cp,later)
        cp["pending_drops"].remove(capped)
        capped.update(attempts=2,state="PRESENT")
        cp["tracks"].append(capped)
        self.assertEqual([self.engine._eligible(t,self.run_state(),cp,{},later) for t in berries],
                         [False,True,True,True])

    def test_pending_and_uncertain_drop_quotas_continue_across_cycles(self):
        self.prepare_home_search()
        self.phone.frame = scene(home=True)
        old = self.engine.cycle_id
        cp = self.run_state()["cmd_checkpoint"]
        for key,id_,attempts,status in (("pending_drops","new",0,"SEEN"),("tracks","one",1,"UNKNOWN")):
            cp[key].append({"id":id_,"kind":"berry","label":"lumberry","world":[100,1111],
                            "attempts":attempts,"state":status,"unlocated":True})
        self.assertTrue(self.engine.step().startswith("COMPLETED"))
        self.engine.step()
        cp = self.run_state()["cmd_checkpoint"]
        self.assertEqual([(r["id"],r["attempts"]) for r in cp["pending_drops"]+cp["tracks"]],[("new",0),("one",1)])
        self.assertEqual(cp["tracks"][0]["carried_from"],old)

    def test_legacy_stage_pair_adds_missed_honey_once_without_input(self):
        project = Path(__file__).resolve().parents[1]
        base = project / "patrol_data/runs/2026-11-20"
        inputs = [("cmd-145112-bc3d0543","594d786a"),("cmd-145717-c5bad9c4","79c7c2d8"),
                  ("cmd-145717-c5bad9c4","c9502ef2")]
        paths = [next((base/d/"screenshots").glob(stem+"*.png"),None) for d,stem in inputs]
        if any(p is None for p in paths):
            self.skipTest("需本地 15:02 營地原圖")
        self.prepare_home_search()
        run = self.run_state()
        run["direction_stages"][-1]["evidence"] = [str(p) for p in paths[1:]]
        cp = run["cmd_checkpoint"]
        cp.pop("stage_drop_recovery")
        cp["tracks"].append({"id":"owner","kind":"help","label":"heracross","attempts":1,"state":"UNKNOWN",
                             "world":[600,1300],"after":str(paths[0])})
        swipes = list(self.phone.swipes)
        self.engine.suspend("PAUSED")
        self.engine.vision = Vision(project)
        self.phone.frame = cv2.imdecode(np.fromfile(paths[2],np.uint8),1)
        read_source = self.engine._source_view
        def historical_detector(filename):
            image = read_source(filename)
            if filename in (str(paths[1]),str(paths[2])):
                return replace(image, targets=tuple(t for t in image.targets if t.label != "honey"))
            return image
        # Simulate the older model that detected honey only in the action
        # result, while retaining the actual pixels of both later images.
        with patch.object(self.engine,"_source_view",side_effect=historical_detector):
            self.engine.start()
        cp = self.run_state()["cmd_checkpoint"]
        [item] = [t for t in cp["pending_drops"] if t["label"] == "honey"]
        self.assertLess(np.linalg.norm(np.subtract(item["source_point"],(622,1168))),6)
        self.assertTrue(item["unlocated"])
        self.assertEqual(item["attempts"],0)
        self.assertEqual(item["source_pair"],[str(p) for p in paths[1:]])
        self.assertEqual(item["recognised_source"],str(paths[0]))
        self.assertEqual(cp["stage_drop_recovery"]["added"],[item["id"]])
        self.engine.suspend("PAUSED")
        self.engine.start()
        self.assertEqual([t["id"] for t in self.run_state()["cmd_checkpoint"]["pending_drops"]],[item["id"]])
        self.assertFalse(self.phone.taps)
        self.assertEqual(self.phone.swipes,swipes)

    def test_stage_upgrade_does_not_restore_picked_or_exhausted_items(self):
        self.engine.start()
        a,b,c,d = [Target("ingredient","honey",(x,1168)) for x in (220,400,630,900)]
        old = scene(a,b,c)
        new = scene(a,b,c,d)  # latest frame alone is not sufficient
        cp = self.run_state()["cmd_checkpoint"]
        cp["tracks"] = [{"id":id_,"kind":"ingredient","label":"honey","attempts":attempts,"source":"older",
                         "state":state,"unlocated":True,"world":list(fruit.point),"source_point":list(fruit.point)}
                        for id_,attempts,state,fruit in (("picked",1,"DEPARTED",a),("capped",2,"UNKNOWN",b))]
        history = {"direction_stages":[{"evidence":["old","new"]}],"cmd_checkpoint":cp}
        self.vision.register = lambda *args:(0,0)
        with patch.object(self.engine,"_source_view",side_effect=lambda name:{"old":old,"new":new,"older":old}[name]):
            report = self.engine._recover_stage_drops(history,cp)
        self.assertEqual(len(report["added"]),1)
        self.assertEqual(cp["pending_drops"][0]["source_point"],list(c.point))
        self.assertEqual([t["attempts"] for t in cp["tracks"]],[1,2])

    def test_local_preflight_rejection_keeps_first_boundary_observation(self):
        self.engine.start()
        self.engine.step()
        cp = self.run_state()["cmd_checkpoint"]
        first_start = cp["last_start"]
        self.assertEqual(cp["still"], 1)
        self.phone.rejections = 1
        self.engine.step()
        cp = self.run_state()["cmd_checkpoint"]
        self.assertEqual((cp["still"], cp["last_start"]), (1, first_start))
        self.engine.step()
        self.assertEqual(self.run_state()["cmd_checkpoint"]["seek"], "down")
        self.assertEqual(len(self.phone.swipes), 2)

    def test_unrelated_moving_helper_does_not_cancel_clear_drag(self):
        self.engine.start()
        planned = scene()
        current = scene(helpers=(("dragonite", (1000, 1600)),), feet=("UNKNOWN", "UNKNOWN"))
        self.vision.register = lambda *args: (0, 0)
        self.engine.planned_swipe_view = planned
        self.assertTrue(self.engine.before_swipe(planned, current, ((100,1300),(170,1400))))

    def test_moved_drop_is_present_and_keeps_original_retry_budget(self):
        fruit = Target("berry", "oran", (600, 1400))
        moved = replace(fruit, point=(638, 1400))
        self.phone.frame = scene(fruit)
        self.engine.start()
        self.phone.next_scene = scene(moved)
        self.assertIn("PRESENT", self.engine.step())
        track = self.run_state()["cmd_checkpoint"]["tracks"][0]
        self.assertEqual(track["source_point"], list(moved.point))
        self.phone.next_scene = scene()
        self.assertIn("DEPARTED", self.engine.step())
        self.assertEqual(self.phone.taps, [fruit.point, moved.point])
        self.assertEqual(self.run_state()["cmd_checkpoint"]["tracks"][0]["attempts"], 2)

    def test_two_ambiguous_residuals_never_count_as_departed(self):
        fruit = Target("berry", "oran", (600, 1400))
        self.phone.frame = scene(fruit)
        self.engine.start()
        self.phone.next_scene = scene(replace(fruit,point=(638,1400)), replace(fruit,point=(640,1430)))
        self.assertIn("UNKNOWN", self.engine.step())
        self.assertEqual(self.run_state()["cmd_checkpoint"]["tracks"][0]["state"], "UNKNOWN")
        self.engine.step()
        self.engine.step()
        self.assertEqual(len(self.phone.taps), 2)  # uncertainty never creates two fresh quotas

    def test_residual_retry_budget_survives_resume_and_registered_camera(self):
        fruit = Target("berry", "oran", (600,1400))
        a, b = replace(fruit,point=(638,1400)), replace(fruit,point=(640,1430))
        self.phone.frame = scene(fruit)
        self.engine.start()
        self.phone.next_scene = scene(a,b)
        self.engine.step()
        self.engine.step()
        self.assertEqual(len(self.phone.taps), 2)
        self.engine.suspend("PAUSED")
        self.phone.frame, self.phone.next_scene = scene(b), None
        self.vision.register = lambda *args: (0,0)
        self.engine._source_view = lambda *args: scene(a,b)
        self.engine.start()
        self.engine.step()
        self.engine.step()
        self.assertEqual(len(self.phone.taps), 2)

    def test_unknown_geometry_in_manual_recovery_never_zooms(self):
        self.engine.start()
        self.engine.enter_manual_wait("manual")
        self.engine.zoom_pending = True
        self.vision.background_change = lambda *args: {"kind":"UNKNOWN"}
        f,v = self.engine.observe_manual_recovery()
        with patch("sleep_zoom.set_far") as zoom:
            self.assertEqual(self.engine.recover_manual_camp(f,v,f,v), "UNKNOWN")
        zoom.assert_not_called()

    def test_old_foot_region_clears_individually_without_original_helper(self):
        self.engine.start()
        cp = self.run_state()["cmd_checkpoint"]
        cp["feet_owners"] = {
            "clear": {"label":"dragonite","point":[600,1300],"world":[600,1300],"foot_box":[550,1400,650,1480]},
            "missing": {"label":"shuckle","point":[300,1300],"world":[300,1300]}}
        current = scene()
        current.image = np.zeros((1356,610,3),np.uint8)
        current.visible_floor = np.full((1356,610),255,np.uint8)
        self.engine._check_feet(current,current,current,self.run_state(),cp,{},False)
        self.assertEqual(set(self.run_state()["cmd_checkpoint"]["feet_owners"]), {"missing"})
        self.engine._check_feet(current,current,current,self.run_state(),self.run_state()["cmd_checkpoint"],{},False)
        cp = self.run_state()["cmd_checkpoint"]
        self.assertFalse(cp["feet_owners"])
        self.assertEqual(cp["retired_feet"][0]["result"], "UNKNOWN")

    def test_repeated_body_for_same_helper_does_not_duplicate_feet_task(self):
        help_ = Target("help", "dragonite", (760,1420), (760,1220))
        self.phone.frame = scene(help_, helpers=((help_.label,help_.point),))
        self.engine.start()
        self.engine.step()
        self.engine.step()
        self.assertEqual(len(self.run_state()["cmd_checkpoint"]["feet_owners"]), 1)
        self.assertEqual(len(self.phone.taps), 2)

    def test_occluded_owner_recheck_expires_without_clearing_real_drop_ledger(self):
        self.engine.start()
        cp = self.run_state()["cmd_checkpoint"]
        cp["feet_reframe"] = True
        cp["feet_owners"] = {"owner": {"label":"heracross", "point":[518,1052],
            "world":[518,1052], "unlocated":True, "checks":0}}
        drop = {"id":"actual-drop", "kind":"berry", "label":"oran", "state":"PRESENT",
                "source_point":[600,1400], "world":[600,1400], "attempts":2, "unlocated":True}
        cp["pending_drops"] = [deepcopy(drop)]
        cp["deferred_collection"] = [
            {"reason":"old owner", "task_ids":["owner"], "area":[]},
            {"reason":"owners retired separately", "task_ids":["earlier-owner","owner"], "area":[]},
            {"reason":"real drop remains", "task_ids":["owner","actual-drop"], "area":[]}]
        current = scene(helpers=(("mew",(1000,1600)),), feet=("UNKNOWN","UNKNOWN"))
        self.engine._check_feet(current,current,current,self.run_state(),cp,{},True)
        cp = self.run_state()["cmd_checkpoint"]
        self.assertEqual(cp["feet_owners"]["owner"]["checks"], 1)
        self.engine._check_feet(current,current,current,self.run_state(),cp,{},True)
        cp = self.run_state()["cmd_checkpoint"]
        self.assertFalse(cp["feet_owners"])
        self.assertEqual(cp["retired_feet"][0]["result"], "UNKNOWN")
        self.assertEqual(cp["pending_drops"], [drop])
        reasons = {item["reason"] for item in cp["deferred_collection"]}
        self.assertNotIn("old owner", reasons)
        self.assertNotIn("owners retired separately", reasons)
        self.assertIn("real drop remains", reasons)
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_local_old_floor_proof_is_independent_of_other_unknown_helper(self):
        self.engine.start()
        cp = self.run_state()["cmd_checkpoint"]
        cp["feet_reframe"] = True
        cp["feet_owners"] = {"clear": {"label":"heracross", "point":[600,1300],
            "world":[600,1300], "foot_box":[550,1400,650,1480]}}
        current = scene(helpers=(("mew",(1080,1900)),), feet=("UNKNOWN","UNKNOWN"))
        current.image = np.zeros((1356,610,3),np.uint8)
        current.visible_floor = np.full((1356,610),255,np.uint8)
        self.engine._check_feet(current,current,current,self.run_state(),cp,{},False)
        cp = self.run_state()["cmd_checkpoint"]
        self.assertFalse(cp["feet_owners"])
        self.assertFalse(cp.get("retired_feet"))
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_visible_owner_with_occluded_feet_is_never_marked_clear(self):
        self.engine.start()
        cp = self.run_state()["cmd_checkpoint"]
        cp["feet_reframe"] = True
        cp["feet_owners"] = {"owner": {"label":"heracross", "point":[600,1300],
            "world":[600,1300], "checks":0}}
        current = scene(helpers=(("heracross",(600,1300)),), feet=("UNKNOWN","UNKNOWN"))
        self.engine._check_feet(current,current,current,self.run_state(),cp,{},False)
        cp = self.run_state()["cmd_checkpoint"]
        self.assertIn("owner", cp["feet_owners"])
        self.engine._check_feet(current,current,current,self.run_state(),cp,{},False)
        cp = self.run_state()["cmd_checkpoint"]
        self.assertFalse(cp["feet_owners"])
        self.assertEqual(cp["retired_feet"][0]["result"], "UNKNOWN")
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_major_background_change_propagates_without_input(self):
        self.engine.start()
        self.vision.background_change = lambda *args: {"kind":"TRANSLATED","shift":(70,0),"scale":1}
        with self.assertRaises(HumanIntervention):
            self.engine.step()
        self.assertFalse(self.phone.taps or self.phone.swipes)
        self.assertFalse(self.run_state()["attempts"])

    def test_preflight_manual_pan_rolls_back_unsubmitted_harvest(self):
        fruit = Target("berry", "oran", (600,1400))
        self.phone.frame = scene(fruit)
        self.engine.start()
        def tap(frame,*point):
            self.vision.background_change = lambda *args: {"kind":"SCALE_CHANGED","shift":None,"scale":1.2}
            self.phone.before_harvest(frame,scene(fruit))
        self.phone.tap = tap
        with self.assertRaises(HumanIntervention):
            self.engine.step()
        self.assertFalse(self.run_state()["cmd_checkpoint"]["tracks"])

    def test_manual_page_cannot_be_closed_before_wait(self):
        self.engine.start()
        self.phone.frame = self.notice_page("COOK")
        with self.assertRaises(HumanIntervention):
            self.engine.step()
        self.assertFalse(self.phone.taps)

    def test_manual_wait_preserves_progress_and_freezes_active_time(self):
        now = [100.0]
        self.engine.clock = lambda: now[0]
        self.engine.start()
        cp = self.run_state()["cmd_checkpoint"]
        self.run_state()["completed_laps"] = 2
        self.run_state()["attempts"]["patrol:lap-3-up"] = 7
        cp["tracks"].append({"id":"x","kind":"berry","state":"UNKNOWN","attempts":2,"world":[600,1400]})
        now[0] = 115.0
        self.engine.enter_manual_wait("manual")
        self.assertEqual(self.engine.patrol_elapsed,15.0)
        self.assertIsNone(self.engine.patrol_since)
        with self.assertRaisesRegex(EngineBlocked,"MANUAL_RECOVERY_ACTIVE"):
            self.engine.step()
        f,v = self.engine.observe_manual_recovery()
        self.assertEqual(self.engine.recover_manual_camp(f,v,f,v),"READY")
        now[0] = 235.0
        self.engine.complete_manual_recovery()
        self.assertEqual(self.engine.patrol_since,235.0)
        self.assertEqual(self.run_state()["completed_laps"],2)
        self.assertEqual(self.run_state()["attempts"]["patrol:lap-3-up"],7)
        self.assertEqual(self.run_state()["cmd_checkpoint"]["tracks"][0]["attempts"],2)

    def test_stale_transaction_marker_cannot_explain_new_manual_page(self):
        self.phone.input_serial = 0
        self.phone.last_input_at = None
        self.engine.start()
        account = self.data["accounts"]["test-account"]
        account.update(active_bag_event_id="old",bag_events={"old":{"sale_phase":"MANUAL_REQUIRED"}})
        self.phone.frame = self.notice_page("COOK")
        with self.assertRaises(HumanIntervention):
            self.engine.step()
        self.assertFalse(self.phone.taps)

    def test_unsupported_camp_never_creates_cycle_or_input(self):
        self.phone.frame = scene(camp=False)
        self.phone.frame.scene_status = "UNSUPPORTED_CAMP_SCENE"
        with self.assertRaisesRegex(EngineBlocked,"UNSUPPORTED_CAMP_SCENE"):
            self.engine.start()
        self.assertFalse(self.data["runs"] or self.phone.taps or self.phone.swipes)


if __name__ == "__main__":
    unittest.main()
