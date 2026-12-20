"""v25a: segment entry must classify the current screen without old tap authority."""
from pathlib import Path
import sys
import unittest
from collections import deque



ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import test_sleep_loop as base
from sleep_loop import EngineBlocked


class PageLifetime(unittest.TestCase):
    def setUp(self):
        case = base.EngineTests("test_reject_stale_frame_never_consumes_allowance")
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.case, self.e, self.phone = case, case.engine, case.phone
        case.data["accounts"][self.e.account] = {"identity_status": "VERIFIED"}
        case.data["devices"][self.e.profile] = {"binding_status": "VERIFIED"}
        self.e.start()

    def suspend(self, phase="PAGE"):
        with self.e._update() as (run, cp, account, _):
            run["completed_laps"] = 2
            cp.update(screen_recovery={"page":"GAME_NOTICE", "action":"RECOVER_TAP", "rechecks":1,
                                       "attempts":{"GAME_NOTICE":1}},
                      pokemon_reload={"phase":phase, "before":"expired.png"},
                      camera_candidate="old.png", camera_return="old.png",
                      intent={"kind":"pokemon_reload","point":[999,999]},
                      wait_stage={"key":"notice","count":89}, frame_changes=3)
            account.update(active_bag_event_id="a", bag_events={"a":{"sale_budget_reserved":True}},
                           cmd_ingredient_blocked="b")
            account["social_schedule"]["last_success_at"] = "2026-12-07T04:35:51+08:00"
        self.e.suspend("STALE_FRAME")

    def test_resume_camp_forgets_button_and_wait_but_not_business_state(self):
        self.suspend()
        self.e.away_page = self.e.notice_pending = "old"
        self.e._checked_camp = self.e._capture_reuse_ref = self.e.planned_target = object()
        self.e.own_transition_pending = True
        self.e.error_001100_state["count"] = 1
        self.e.rank_up_exits.append(123)
        self.phone.frame = base.scene()
        self.phone.natives, self.phone.frames = deque([1]), deque([2])
        self.phone.last_native = object()
        self.e.vision._inspection_key = self.e.vision._inspection_view = object()
        self.e.start()
        run, cp, account = self.e._state()
        self.assertEqual(run["completed_laps"],2)
        self.assertTrue(self.e.zoom_pending and cp["zoom_required"])
        self.assertFalse(cp["wait_stage"] or cp["intent"] or cp["frame_changes"])
        self.assertFalse(set(cp).intersection({"screen_recovery","pokemon_reload","camera_candidate","camera_return"}))
        self.assertFalse(self.e.away_page or self.e.notice_pending or self.e._checked_camp or self.e.planned_target)
        self.assertFalse(self.e.own_transition_pending or self.e.vision._inspection_key)
        self.assertFalse(self.phone.frames or self.phone.natives or self.phone.last_native)
        self.assertIs(self.e.observation_baseline[0],self.phone.frame)
        self.assertEqual(self.e.error_001100_state["count"],1)
        self.assertEqual(list(self.e.rank_up_exits),[123])
        self.assertTrue(account["bag_events"]["a"]["sale_budget_reserved"])
        self.assertEqual(account["cmd_ingredient_blocked"],"b")
        self.assertEqual(account["social_schedule"]["last_success_at"],"2026-12-07T04:35:51+08:00")
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_reset_on_pokemon_page_only_uses_newly_verified_exit(self):
        self.suspend("OPEN")
        self.phone.frame = self.case.notice_page("POKEMON_PAGE")
        self.phone.next_scene = base.scene()
        e = self.case.make_engine()
        e.start()
        _, cp, _ = e._state()
        self.assertNotIn("pokemon_reload",cp)
        self.assertNotIn("page",cp.get("screen_recovery",{}))
        self.assertFalse(self.phone.taps)
        e.step()
        self.assertEqual(self.phone.taps, [(300,1700)])
        e.step()
        self.assertNotIn("screen_recovery",e._state()[1])
        self.assertEqual(self.phone.taps, [(300,1700)])

    def test_aborted_cycle_retains_history_without_transferring_exit(self):
        old = self.e.cycle_id
        self.suspend("CAMP")
        self.e.reset_pending_cycle("STALE_FRAME")
        self.phone.frame = base.scene()
        self.e.start()
        run, cp, _ = self.e._state()
        self.assertNotEqual(run["cycle_id"],old)
        self.assertEqual(self.case.data["runs"][old]["status"],"ABORTED")
        self.assertEqual(self.case.data["runs"][old]["cmd_checkpoint"]["intent"]["point"],[999,999])
        self.assertFalse(cp.get("intent") or cp.get("screen_recovery") or cp.get("pokemon_reload"))
        self.assertEqual(run["completed_laps"],0)
        self.assertFalse(self.phone.taps)

    def test_stale_reentry_does_not_force_camp_on_unrelated_fresh_page(self):
        with self.e._update() as (_, cp, __, ___):
            cp.update(game_reentry={"phase":"CAMP"}, wait_stage={"key":"reentry-load"})
        self.e.suspend("STALE_FRAME")
        self.phone.frame = self.case.notice_page("RANK_UP")
        e = self.case.make_engine()
        e.start()
        self.assertNotIn("game_reentry",e._state()[1])
        self.assertFalse(self.phone.taps)
        e.step()
        self.assertEqual(self.phone.taps,[(300,1700)])

    def test_unknown_start_never_reuses_a_cached_exit(self):
        self.suspend()
        self.e.reset_pending_cycle()
        self.e.start_recovery.update(screen_recovery={"page":"POKEMON_PAGE","action":"RECOVER_TAP"})
        self.e.events.bag_space = lambda frame: None
        self.phone.frame = base.scene(camp=False)
        with self.assertRaisesRegex(EngineBlocked,"UNKNOWN_SCREEN"):
            self.e.start()
        self.assertFalse(self.phone.taps or self.phone.swipes)
        self.assertNotIn("screen_recovery",self.e.start_recovery)


if __name__ == "__main__":
    unittest.main()

