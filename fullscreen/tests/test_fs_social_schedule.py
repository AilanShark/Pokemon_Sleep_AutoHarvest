"""v25 wall-clock schedule and UI interlocks. No real account writes or ADB."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]
import patrol_guard as guard
import sleep_social as social
import test_sleep_loop as base
from sleep_events import EventStep
from sleep_loop import EngineBlocked

NOON = "2026-12-07T12:00:00+08:00"
LATE = "2026-12-07T12:03:00+08:00"
NEXT = "2026-12-07T16:00:00+08:00"
RECEIPT = {"at": LATE, "result": "REWARD_CONFIRMED", "evidence": "reward.png"}


class Schedule(unittest.TestCase):
    def setUp(self):
        self.account = {}
        self.s = social.tick(self.account, NOON)

    def succeed(self, result="REWARD_CONFIRMED"):
        social.begin(self.account, NOON)
        social.received(self.account, dict(RECEIPT, result=result))
        social.complete(self.account, LATE, "camp.png")

    def test_six_slots(self):
        for hour in range(24):
            with self.subTest(hour=hour):
                self.assertEqual(social.slot(f"2026-12-07T{hour:02}:59:59+08:00"),
                                 f"2026-12-07T{hour // 4 * 4:02}:00:00+08:00")

    def test_one_second_early(self):
        self.succeed()
        self.assertFalse(social.ready(self.s, "2026-12-07T15:59:59+08:00"))

    def test_marks_pending_at_boundary(self):
        self.succeed()
        self.assertEqual(social.tick(self.account, NEXT)["pending_slot"], NEXT)
        self.assertTrue(social.ready(self.s, NEXT))

    def test_never_repeat_completed_slot(self):
        self.succeed()
        with self.assertRaises(ValueError):
            social.begin(self.account, LATE)

    def test_restart_real_atomic_ledger_and_manual_record(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(guard, "STATE", Path(tmp) / "runtime.json"), \
                patch.object(guard, "LOCKS", Path(tmp)):
            with guard.state_edit(create=True) as data:
                data["accounts"][guard.ACCOUNT] = {"sales": ["untouched"]}
            social.record_verified_visit(NOON, "REWARD_CONFIRMED", "reward.png", "camp.png", LATE)
            restored = guard.state_read()["accounts"][guard.ACCOUNT]
            self.assertFalse(social.ready(restored["social_schedule"], LATE))
            self.assertEqual(restored["sales"], ["untouched"])

    def test_reset_during_return_no_second_visit(self):
        social.begin(self.account, NOON)
        social.received(self.account, RECEIPT)
        restored = json.loads(json.dumps(self.account))
        self.assertFalse(social.ready(restored["social_schedule"], NEXT))
        self.assertNotIn("last_social_success_at", restored)
        social.complete(restored, NEXT, "camp.png")
        self.assertEqual(restored["social_schedule"]["last_success_slot"], NOON)
        self.assertEqual(restored["social_schedule"]["pending_slot"], NEXT)

    def test_midnight(self):
        self.assertEqual(social.next_slot("2026-12-31T23:55:20+08:00"), "2027-01-01T00:00:00+08:00")

    def test_catch_up(self):
        self.succeed()
        self.assertEqual(social.begin(self.account, "2026-12-07T17:00:00+08:00"), NEXT)

    def test_many_missed_slots_collapse(self):
        self.succeed()
        newest = "2026-12-10T04:00:00+08:00"
        self.assertEqual(social.begin(self.account, newest), newest)
        social.received(self.account, RECEIPT)
        social.complete(self.account, newest, "camp.png")
        self.assertIsNone(social.due(self.s, newest))

    def test_failure_backoff_and_limit(self):
        for minute in (0, 2, 4):
            now = f"2026-12-07T12:{minute:02}:00+08:00"
            social.begin(self.account, now)
            social.fail(self.account, now, "TIMEOUT", "blocked.png")
            self.assertFalse(social.ready(self.s, now))
            self.assertNotIn("last_success_slot", self.s)
        self.assertFalse(social.ready(self.s, "2026-12-07T12:30:00+08:00"))
        self.assertTrue(social.ready(self.s, NEXT))

    def test_no_reward_confirmed(self):
        self.succeed("NO_NEW_RESEARCH")
        self.assertEqual(self.s["result"], "NO_NEW_RESEARCH")
        self.assertEqual(self.s["last_success_slot"], NOON)

    def test_late_never_slides(self):
        self.succeed()
        self.assertEqual(self.s["next_slot"], NEXT)

    def test_device_timezone_does_not_change_slot(self):
        self.assertEqual(social.slot("2026-12-06T23:03:00-05:00"), NOON)
        self.assertEqual(social.slot("2026-12-07T18:03:00+14:00"), NOON)
        with self.assertRaises(ValueError):
            social.slot("2026-12-07T12:00:00")

    def test_camp_evidence_required(self):
        social.begin(self.account, NOON)
        social.received(self.account, RECEIPT)
        social.fail(self.account, LATE, "CAMERA", "camera.png")
        self.assertEqual(self.s["result"], "RETURN_PENDING")
        with self.assertRaises(ValueError):
            social.complete(self.account, LATE, None)
        self.assertNotIn("last_success_at", self.s)


class EngineIntegration(unittest.TestCase):
    def setUp(self):
        case = base.EngineTests("test_reject_stale_frame_never_consumes_allowance")
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.case, self.e, self.phone = case, case.engine, case.phone
        case.data["accounts"][self.e.account] = {"identity_status": "VERIFIED"}
        case.data["devices"][self.e.profile] = {"binding_status": "VERIFIED"}
        self.e.events.social = lambda _, phase, **kw: {
            "START": EventStep("TAP", (330, 2100), "MENU", "選單"),
            "MENU": EventStep("TAP", (650, 1120), "RESULT", "社群"),
            "RESULT": EventStep("CONFIRMED", next_phase="ACK", result="REWARD_CONFIRMED"),
            "ACK": EventStep("TAP", (610, 2010), "RETURN", "糖果 OK"),
            "RETURN": EventStep("TAP", (100, 2270), "RETURN_MENU", "返回"),
            "RETURN_MENU": EventStep("DONE"),
        }[phase]
        self.e.start()

    def test_first_safe_point_no_lap_gate_then_camera_gate(self):
        for _ in range(3):
            self.e.step()
        run, _, account = self.e._state()
        self.assertEqual(run["completed_laps"], 0)
        self.assertEqual(account["social_schedule"]["result"], "RETURN_PENDING")
        self.assertNotIn("last_social_success_at", account)
        for _ in range(3):
            self.e.step()
        self.e.zoom_pending = True
        with patch.object(self.e, "_confirm_camp_zoom", return_value="camera"):
            self.assertEqual(self.e.step(), "camera")
        self.assertNotIn("last_social_success_at", self.e._state()[2])
        self.e.zoom_pending = False
        self.e.step()
        self.assertIn("last_social_success_at", self.e._state()[2])
        self.assertEqual(len(self.phone.taps), 4)
        self.assertFalse(self.phone.swipes)

    def test_manual_wait_precedes_due_task(self):
        with self.e._update() as (_, cp, __, ___):
            cp["manual_recovery"] = {"phase": "WAITING"}
        with self.assertRaisesRegex(EngineBlocked, "MANUAL_RECOVERY_ACTIVE"):
            self.e.step()
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_failed_visit_records_evidence(self):
        self.e.events.social = lambda *a, **kw: EventStep("BLOCKED", reason="unknown")
        with self.assertRaisesRegex(EngineBlocked, "SOCIAL_UNCONFIRMED"):
            self.e.step()
        state = self.e._state()[2]["social_schedule"]
        self.assertEqual(state["result"], "FAILED")
        self.assertTrue(state["failure"]["evidence"])
        self.assertNotIn("last_success_slot", state)

    def test_generic_ok_cannot_steal_reward(self):
        self.e.step()
        self.e.step()
        self.phone.frame = base.scene(camp=False, home=False)
        self.e.events.generic_notice = lambda _: EventStep("RECOVER_TAP", (120, 110), result="GAME_NOTICE")
        self.e.step()
        self.assertEqual(self.e._state()[2]["social_schedule"]["result"], "RETURN_PENDING")
        self.assertEqual(len(self.phone.taps), 2)


    def test_start_native_preflight_rechecks_actual_camp(self):
        def read(_, phase, camp_ready=False):
            if phase == "START" and camp_ready:
                return EventStep("TAP", (1920, 2210), "MENU", "選單", native=True)
            return EventStep("WAIT")
        self.e.events.social = read
        self.phone.exit_page = lambda f, verify, **kw: self.phone.taps.append(verify(self.phone.frame).point)
        self.e.step()
        self.assertEqual(self.phone.taps, [(1920, 2210)])

    def test_start_preflight_rejects_lost_camp(self):
        self.e.events.social = lambda _, phase, camp_ready=False: (
            EventStep("TAP", (1920, 2210), "MENU", "選單", native=True) if camp_ready else EventStep("WAIT"))
        self.phone.exit_page = lambda f, verify, **kw: self.phone.taps.append(verify(base.scene(camp=False)).point)
        self.e.step()
        self.assertFalse(self.phone.taps)
        self.assertEqual(self.e._state()[1]["social_phase"], "START")

    def test_resume_after_claim_does_not_reopen(self):
        for _ in range(3):
            self.e.step()
        self.e.suspend("USER_STOP")
        self.e = self.case.make_engine()
        self.e.reset_pending_cycle()
        self.e.start()
        self.e.step()
        self.assertEqual(len(self.phone.taps), 2)
        self.assertEqual(self.e._state()[2]["social_schedule"]["result"], "REWARD_CONFIRMED")

    def test_first_step_after_timeout_respects_retry_cooldown(self):
        self.e.events.social = lambda *a, **kw: EventStep("BLOCKED", reason="unknown")
        with self.assertRaisesRegex(EngineBlocked, "SOCIAL_UNCONFIRMED"):
            self.e.step()
        self.e.suspend("SOCIAL_UNCONFIRMED")
        self.e.start()
        self.assertFalse(self.e._state()[0]["social_due"])
        self.assertFalse(social.ready(self.e._state()[2]["social_schedule"], guard.now()))
