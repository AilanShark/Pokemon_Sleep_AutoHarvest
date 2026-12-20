"""Offline tests only: no test sends an ADB command to a real device."""
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from datetime import datetime
from unittest.mock import patch

from PIL import Image

SPEC = importlib.util.spec_from_file_location("patrol_guard", Path(__file__).resolve().parents[1] / "tools" / "patrol_guard.py")
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        (root / "AGENTS.md").write_text("SPEC_VERSION: 0.3\nSERVICE_ID = TEST123\nAGENTS_END: POKEMON_SLEEP_V0_3_2026_11_16\n", encoding="utf-8")
        self.paths = patch.multiple(guard, ROOT=root, DATA=root / "patrol_data",
                                    STATE=root / "patrol_data/state/runtime.json",
                                    LOCKS=root / "patrol_data/locks")
        self.paths.start()
        self.no_real_device = patch.object(guard, "adb", side_effect=AssertionError("Real ADB forbidden in offline tests"))
        self.no_real_device.start()

    def tearDown(self):
        self.no_real_device.stop()
        self.paths.stop()
        self.temp.cleanup()

    def begin(self, purpose="identity"):
        guard.initialize(SimpleNamespace(session="test", authorization="test only", identity_navigation_authorized=True))
        if purpose == "patrol":
            with guard.state_edit() as state:
                state["accounts"][guard.ACCOUNT]["identity_status"] = "VERIFIED"
                state["devices"][guard.PROFILE]["binding_status"] = "VERIFIED"
        with patch.object(guard, "phone_status", return_value={"awake": True}):
            result = guard.run_start(SimpleNamespace(session="test", run_id=None, purpose=purpose))
        return SimpleNamespace(session="test", run=result["run_id"], token=result["token"])

    def capture(self, args):
        raw = io.BytesIO()
        Image.new("RGB", (1220, 2712), (60, 80, 100)).save(raw, format="PNG")
        with patch.object(guard, "phone_status", return_value={"awake": True}), patch.object(guard, "adb", return_value=raw.getvalue()):
            return guard.save_capture(args)

    def input_args(self, args, meta):
        return SimpleNamespace(**vars(args), command="tap", mode="identity", before=meta["path"],
            reason="Caller inspected the visible identity button", screen_state="OWN_MENU_FLOW",
            target_type="identity", target_id="identity-page", forbidden="[]", margin=8,
            x=500, y=2200, wait_seconds=1.5)

    def test_parse_status_requires_unlocked_and_foreground(self):
        status = "topResumedActivity=ActivityRecord{x u0 jp.pokemon.pokemonsleep/.Activity}\nmKeyguardShowing=false\nmHoldScreenWindow=Window{x u0 jp.pokemon.pokemonsleep/.Activity}"
        self.assertTrue(guard.parse_status("mWakefulness=Awake", status)["awake"])
        for changed in (status.replace("false", "true"), status.replace(guard.PACKAGE, "other.app"), status.split("\n")[0]):
            with self.assertRaises(guard.GuardError):
                guard.parse_status("mWakefulness=Awake", changed)

    def test_native_keep_awake_requires_game_hold_window(self):
        status = "topResumedActivity=ActivityRecord{x u0 jp.pokemon.pokemonsleep/.Activity}\nmKeyguardShowing=false"
        for hold in ("", "\nmHoldScreenWindow=null", "\nmHoldScreenWindow=Window{x u0 other.app/.Activity}"):
            with self.assertRaisesRegex(guard.GuardError, "KEEP_AWAKE_FAILED"):
                guard.parse_status("mWakefulness=Awake", status + hold)
        verified = guard.parse_status("mWakefulness=Awake", status + "\nmHoldScreenWindow=Window{x u0 jp.pokemon.pokemonsleep/.Activity}")
        self.assertEqual(verified["screen_keep"]["status"], "VERIFIED_AT_CHECK")
        self.assertFalse(verified["screen_keep"]["system_setting_changed"])

    def test_status_queries_are_parallel_and_all_checked(self):
        rendezvous = threading.Barrier(3)
        calls = []
        def fake_adb(*parts, **kwargs):
            calls.append(parts)
            if parts == ("get-state",):
                return "device"
            rendezvous.wait(timeout=3)
            if parts[2] == "power":
                return "mWakefulness=Awake"
            if parts[2] == "window":
                return "mKeyguardShowing=false\nmHoldScreenWindow=Window{x u0 jp.pokemon.pokemonsleep/.Activity}"
            return "topResumedActivity=ActivityRecord{x u0 jp.pokemon.pokemonsleep/.Activity}"
        with patch.object(guard, "adb", side_effect=fake_adb):
            self.assertTrue(guard.phone_status()["awake"])
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[0], ("get-state",))

    def test_status_query_failures_are_not_ignored(self):
        seen = []
        def fake_adb(*parts, **kwargs):
            if parts == ("get-state",):
                return "device"
            seen.append(parts[2])
            raise guard.GuardError("fake failure " + parts[2])
        with patch.object(guard, "adb", side_effect=fake_adb):
            with self.assertRaisesRegex(guard.GuardError, "power.*window.*activity"):
                guard.phone_status()
        self.assertCountEqual(seen, ["power", "window", "activity"])

    def speed_preference(self):
        return {"requested_at": guard.now(),
                "request": "Faster bubble/body and berry/ingredient collection",
                "policy": "shorten observation waits after visual verification; single-step only"}

    def test_fast_observation_requires_latest_authorization_and_supported_target(self):
        args = SimpleNamespace(command="tap", mode="camp", target_type="drop", wait_seconds=0.5, fast_observe=True)
        for session in ({}, {"speed_preference": {}},
                        {"speed_preference": {**self.speed_preference(), "requested_at": "invalid"}}):
            with self.assertRaisesRegex(guard.GuardError, "FAST_OBSERVE_NOT_AUTHORIZED"):
                guard.validate_observation_wait(args, session)
        session = {"speed_preference": self.speed_preference()}
        self.assertEqual(guard.validate_observation_wait(args, session)["animation_complete"], "UNKNOWN")
        args.fast_observe = False
        with self.assertRaisesRegex(guard.GuardError, "1.5"):
            guard.validate_observation_wait(args, session)
        args.fast_observe, args.mode = True, "navigation"
        with self.assertRaisesRegex(guard.GuardError, "limited to camp"):
            guard.validate_observation_wait(args, session)

    def test_fast_observation_preserves_single_step_and_unconfirmed_result(self):
        args = self.begin()
        meta = self.capture(args)
        with guard.state_edit() as state:
            state["accounts"][guard.ACCOUNT]["identity_status"] = "VERIFIED"
            state["sessions"]["test"]["speed_preference"] = self.speed_preference()
        input_args = self.input_args(args, meta)
        input_args.mode, input_args.screen_state, input_args.target_type = "camp", "CAMP_READY", "drop"
        input_args.y, input_args.forbidden = 1200, "[[900,900,1000,1100]]"
        input_args.wait_seconds, input_args.fast_observe = 0.5, True
        raw, calls = Path(meta["path"]).read_bytes(), []
        def fake_adb(*parts, **kwargs):
            calls.append(parts)
            return raw if parts[0] == "exec-out" else ""
        with patch.object(guard, "phone_status", return_value={"awake": True}) as status, patch.object(guard, "adb", side_effect=fake_adb):
            result = guard.perform_input(input_args)
        self.assertEqual(status.call_count, 3)
        self.assertEqual(sum(parts[:3] == ("shell", "input", "tap") for parts in calls), 1)
        self.assertEqual(result["verification_status"], "UNCONFIRMED")
        self.assertEqual(result["observation"]["animation_complete"], "UNKNOWN")
        self.assertTrue(result["after"]["path"])

    def test_fast_authorization_rechecked_after_status_before_input(self):
        args = self.begin()
        meta = self.capture(args)
        with guard.state_edit() as state:
            state["accounts"][guard.ACCOUNT]["identity_status"] = "VERIFIED"
            state["sessions"]["test"]["speed_preference"] = self.speed_preference()
        input_args = self.input_args(args, meta)
        input_args.mode, input_args.screen_state, input_args.target_type = "camp", "CAMP_READY", "drop"
        input_args.y, input_args.forbidden = 1200, "[[900,900,1000,1100]]"
        input_args.wait_seconds, input_args.fast_observe = 0.5, True
        def revoke_preference():
            with guard.state_edit() as state:
                state["sessions"]["test"].pop("speed_preference")
        with patch.object(guard, "phone_status", side_effect=revoke_preference):
            with self.assertRaisesRegex(guard.GuardError, "FAST_OBSERVE_NOT_AUTHORIZED"):
                guard.perform_input(input_args)
        self.assertEqual(guard.state_read()["runs"][args.run]["input_revision"], 0)

    def test_geometry_rejects_crossing_midpath_and_sq_edges(self):
        with self.assertRaises(guard.GuardError):
            guard.validate_geometry(1220, 2712, "camp", [(100, 1000), (1000, 1000)], [[400, 900, 600, 1100]], 8)
        with self.assertRaises(guard.GuardError):
            guard.validate_geometry(1220, 2712, "camp", [(200, 745)], [[900, 900, 1000, 1100]], 0)
        guard.validate_geometry(1220, 2713, "camp", [(200, 747)], [[900, 900, 1000, 1100]], 0)
        with self.assertRaises(guard.GuardError):
            guard.validate_geometry(1220, 2712, "navigation", [(-1, 500)], [], 0)

    def test_second_trigger_skips_and_does_not_replace_owner(self):
        args = self.begin("patrol")
        result = guard.run_start(SimpleNamespace(session="test", run_id=None, purpose="patrol"))
        self.assertEqual(result["reason"], "LOCK_HELD")
        state = guard.state_read()
        self.assertEqual(state["sessions"]["test"]["trigger_count"], 1)
        self.assertEqual(state["sessions"]["test"]["active_run"], args.run)

    def test_capture_input_is_single_step_and_consumes_before(self):
        args = self.begin()
        meta = self.capture(args)
        input_args = self.input_args(args, meta)
        raw = Path(meta["path"]).read_bytes()
        commands = []
        def fake_adb(*parts, **kwargs):
            commands.append(parts)
            return raw if parts[0] == "exec-out" else ""
        with patch.object(guard, "phone_status", return_value={"awake": True}), patch.object(guard, "adb", side_effect=fake_adb):
            result = guard.perform_input(input_args)
        self.assertEqual(result["input_status"], "SUBMITTED")
        self.assertEqual(result["verification_status"], "UNCONFIRMED")
        self.assertEqual(sum(parts[:3] == ("shell", "input", "tap") for parts in commands), 1)
        with self.assertRaises(guard.GuardError):
            guard.perform_input(input_args)
        events = [json.loads(line) for line in (Path(guard.state_read()["runs"][args.run]["directory"]) / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        statuses = [e["input_status"] for e in events if e.get("action_id") == result["action_id"]]
        self.assertEqual(statuses[:2], ["PLANNED", "SUBMITTED"])

    def test_control_file_stops_before_device_access(self):
        args = self.begin()
        (guard.DATA / "control").mkdir()
        (guard.DATA / "control/STOP").write_text("stop", encoding="utf-8")
        with self.assertRaisesRegex(guard.GuardError, "STOP"):
            guard.save_capture(args)

    def test_cycle_has_no_600_second_timeout(self):
        args = self.begin()
        with guard.state_edit() as state:
            state["runs"][args.run]["started_monotonic"] -= 601
        self.assertIsNone(guard.get_run(args)[2]["timeout_seconds"])
        self.assertTrue(self.capture(args)["path"])

    def record_kind(self, args, kind, **extra):
        meta = self.capture(args)
        return guard.record(SimpleNamespace(**vars(args), kind=kind, result="CONFIRMED",
            evidence=meta["path"], reason="Offline caller-verified fixture evidence", action_id=None, **extra))

    def record_laps(self, args, count):
        for _ in range(count):
            for direction in guard.DIRECTIONS:
                self.record_kind(args, "direction", direction=direction, help_checked=True,
                                 candy_checked=True, boundary_basis="verified_direct_boundary")
            self.record_kind(args, "lap")

    def finish(self, args, status):
        return guard.run_finish(SimpleNamespace(**vars(args), status=status, reason="Offline result"))

    def test_three_laps_cannot_complete_or_create_due_time(self):
        args = self.begin("patrol")
        self.record_laps(args, 3)
        self.record_kind(args, "camp")
        with self.assertRaisesRegex(guard.GuardError, "four verified laps"):
            self.finish(args, "COMPLETED")
        self.assertIsNone(guard.state_read()["sessions"]["test"]["next_due_at"])

    def test_direction_order_and_both_bubble_checks_are_required(self):
        args = self.begin("patrol")
        with self.assertRaisesRegex(guard.GuardError, "both verified"):
            self.record_kind(args, "lap")
        with self.assertRaisesRegex(guard.GuardError, "up/down"):
            self.record_kind(args, "direction", direction="right", help_checked=True,
                             candy_checked=True, boundary_basis="verified_direct_boundary")
        with self.assertRaisesRegex(guard.GuardError, "Both help and candy"):
            self.record_kind(args, "direction", direction="up", help_checked=True,
                             candy_checked=False, boundary_basis="verified_direct_boundary")
        self.assertEqual(guard.state_read()["runs"][args.run]["completed_laps"], 0)

    def test_complete_requires_camp_and_due_social_then_schedules_90_minutes(self):
        args = self.begin("patrol")
        with guard.state_edit() as state:
            state["runs"][args.run]["social_due"] = True
        self.record_laps(args, 4)
        with self.assertRaisesRegex(guard.GuardError, "due social result"):
            self.finish(args, "COMPLETED")
        self.record_kind(args, "social")
        with self.assertRaisesRegex(guard.GuardError, "returned-camp"):
            self.finish(args, "COMPLETED")
        self.record_kind(args, "camp")
        result = self.finish(args, "COMPLETED")
        self.assertEqual((datetime.fromisoformat(result["next_due_at"]) -
                          datetime.fromisoformat(result["completed_at"])).total_seconds(), 5400)
        session = guard.state_read()["sessions"]["test"]
        self.assertEqual(session["schedule"]["next_trigger"], result["next_due_at"])
        self.assertIsNone(session["pending_cycle_run"])
        early = guard.run_start(SimpleNamespace(session="test", run_id=None, purpose="patrol"))
        self.assertEqual(early["reason"], "NOT_DUE")
        self.assertEqual(early["trigger_count"], 1)

    def test_partial_has_no_due_and_resume_preserves_cycle_attempts_progress(self):
        args = self.begin("patrol")
        self.record_laps(args, 1)
        social = self.record_kind(args, "social")
        with guard.state_edit() as state:
            state["runs"][args.run]["attempts"]["body:same-helper"] = 2
            state["accounts"][guard.ACCOUNT]["bag_events"]["blocked"] = {"sale_budget_reserved": 1}
        result = self.finish(args, "PARTIAL")
        self.assertIsNone(result["next_due_at"])
        skipped = guard.run_start(SimpleNamespace(session="test", run_id=None, purpose="patrol"))
        self.assertEqual(skipped["reason"], "PENDING_CYCLE_RESUME_REQUIRED")
        with self.assertRaisesRegex(guard.GuardError, "Explicit user authorization"):
            guard.run_resume(SimpleNamespace(session="test", run=args.run, user_authorization=""))
        resumed = guard.run_resume(SimpleNamespace(session="test", run=args.run,
                                   user_authorization="User explicitly authorized continuing this pending cycle"))
        self.assertNotEqual(resumed["token"], args.token)
        self.assertEqual(resumed["cycle_id"], args.run)
        self.assertEqual(resumed["trigger_count"], 1)
        state = guard.state_read()
        run = state["runs"][args.run]
        self.assertEqual(run["completed_laps"], 1)
        self.assertEqual(run["attempts"]["body:same-helper"], 2)
        self.assertEqual(len(run["direction_stages"]), 2)
        self.assertEqual(run["social_result"], social)
        self.assertEqual(state["accounts"][guard.ACCOUNT]["bag_events"]["blocked"]["sale_budget_reserved"], 1)
        self.assertIsNone(run["latest_capture"])
        self.assertIsNone(state["sessions"]["test"]["next_due_at"])

    def test_migration_preserves_old_pending_cycle_and_pause_without_adb(self):
        args = self.begin("patrol")
        self.finish(args, "PAUSED")
        old_rules = {"spec_version": "0.2", "sha256": "old-rule-hash"}
        with guard.state_edit() as state:
            state["runs"][args.run].update(rules=old_rules, timeout_seconds=600,
                attempts={"drop:uncertain": 2}, actions={"prior-action": {"input_status": "UNKNOWN"}})
            state["sessions"]["test"]["rules"] = old_rules
            state["sessions"]["test"]["parameters"]["run_timeout_seconds"] = 600
            state["sessions"]["test"]["schedule"].update(schedule_anchor="old-anchor",
                requested_anchor_policy="fixed", rrule="old-rrule", scheduler_wakeup="old-wakeup")
            state["sessions"]["test"]["schedule_anchor"] = "legacy-session-anchor"
        result = guard.migrate_session(SimpleNamespace(session="test",
            user_authorization="User changed to three full laps then wait 90 minutes; do not operate phone"))
        self.assertEqual(result["status"], "PAUSED")
        self.assertEqual(result["pending_cycle_run"], args.run)
        state = guard.state_read()
        run = state["runs"][args.run]
        self.assertEqual(run["original_rules"], old_rules)
        self.assertEqual(run["rules"]["spec_version"], "0.3")
        self.assertIsNone(run["timeout_seconds"])
        self.assertEqual(run["attempts"]["drop:uncertain"], 2)
        self.assertEqual(run["actions"]["prior-action"]["input_status"], "UNKNOWN")
        self.assertEqual(state["sessions"]["test"]["trigger_count"], 1)
        self.assertIsNone(state["sessions"]["test"]["next_due_at"])
        schedule = state["sessions"]["test"]["schedule"]
        self.assertEqual(schedule["mode"], "completion_relative")
        self.assertIsNone(schedule["scheduler_wakeup"])
        for legacy in ("schedule_anchor", "requested_anchor_policy", "rrule"):
            self.assertNotIn(legacy, schedule)
            self.assertNotIn(legacy, state["sessions"]["test"])
        self.assertEqual(state["sessions"]["test"]["migration_history"][-1]["previous_schedule"]["rrule"], "old-rrule")
        resumed = guard.run_resume(SimpleNamespace(session="test", run=args.run,
                                                   user_authorization="User authorized resume"))
        new_args = SimpleNamespace(session="test", run=args.run, token=resumed["token"])
        self.assertEqual(guard.get_run(new_args)[2]["attempts"]["drop:uncertain"], 2)

    def test_control_file_prevents_resume_without_clearing_it(self):
        args = self.begin("patrol")
        self.finish(args, "PAUSED")
        (guard.DATA / "control").mkdir()
        flag = guard.DATA / "control/PAUSE"
        flag.write_text("User pause", encoding="utf-8")
        with self.assertRaisesRegex(guard.GuardError, "PAUSE"):
            guard.run_resume(SimpleNamespace(session="test", run=args.run, user_authorization="Resume"))
        self.assertTrue(flag.exists())
        self.assertEqual(guard.state_read()["sessions"]["test"]["status"], "PAUSED")

    def test_new_cycle_verifies_device_before_incrementing_counter(self):
        guard.initialize(SimpleNamespace(session="test", authorization="test", identity_navigation_authorized=True))
        with patch.object(guard, "phone_status", side_effect=guard.GuardError("DEVICE_UNAVAILABLE")):
            with self.assertRaisesRegex(guard.GuardError, "DEVICE_UNAVAILABLE"):
                guard.run_start(SimpleNamespace(session="test", run_id=None, purpose="patrol"))
        self.assertEqual(guard.state_read()["sessions"]["test"]["trigger_count"], 0)

    def test_third_new_cycle_has_social_due(self):
        guard.initialize(SimpleNamespace(session="test", authorization="test", identity_navigation_authorized=True))
        with guard.state_edit() as state:
            state["accounts"][guard.ACCOUNT]["identity_status"] = "VERIFIED"
            state["devices"][guard.PROFILE]["binding_status"] = "VERIFIED"
            state["sessions"]["test"]["trigger_count"] = 2
        with patch.object(guard, "phone_status", return_value={"awake": True}):
            result = guard.run_start(SimpleNamespace(session="test", run_id=None, purpose="patrol"))
        self.assertTrue(result["social_due"])
        self.assertEqual(result["trigger_count"], 3)

    def test_stale_and_tampered_images_rejected(self):
        args = self.begin()
        meta = self.capture(args)
        _, _, run = guard.get_run(args)
        with patch.object(guard.time, "monotonic", return_value=meta["captured_monotonic"] + 91):
            with self.assertRaisesRegex(guard.GuardError, "90 seconds"):
                guard.validate_before(run, meta["path"])
        Path(meta["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(guard.GuardError, "altered"):
            guard.validate_before(run, meta["path"])

    def test_corrupted_state_is_not_overwritten(self):
        self.begin()
        guard.STATE.write_text("invalid json", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            with guard.state_edit():
                pass
        self.assertEqual(guard.STATE.read_text(), "invalid json")

    def test_state_lock_excludes_second_handle(self):
        with guard.file_lock(guard.LOCKS / "test.lock"):
            with self.assertRaisesRegex(guard.GuardError, "LOCK_HELD"):
                with guard.file_lock(guard.LOCKS / "test.lock"):
                    pass

    def test_identity_mismatch_rejected(self):
        args = self.begin()
        meta = self.capture(args)
        with self.assertRaisesRegex(guard.GuardError, "ACCOUNT_MISMATCH"):
            guard.bind_identity(SimpleNamespace(**vars(args), evidence=meta["path"], service_id="WRONG", display_name="test", reason="test"))
        self.assertEqual(guard.state_read()["accounts"][guard.ACCOUNT]["identity_status"], "UNKNOWN")

    def test_real_wrapper_uses_explicit_serial_and_timeout_without_shell(self):
        self.no_real_device.stop()
        completed = SimpleNamespace(returncode=0, stderr=b"", stdout=b"device\n")
        with patch.object(guard.subprocess, "run", return_value=completed) as execute:
            self.assertEqual(guard.adb("get-state"), "device")
        argv = execute.call_args.args[0]
        self.assertEqual(argv[:3], [str(guard.ADB), "-s", "d70a3fe"])
        self.assertEqual(execute.call_args.kwargs["timeout"], 15)
        self.assertFalse(execute.call_args.kwargs.get("shell", False))
        self.no_real_device.start()


if __name__ == "__main__":
    unittest.main()
