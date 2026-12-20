"""Offline checks for display discovery, external foreground and the return wait."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import patrol_guard as guard
import sleep_cmd as cmd
import sleep_loop
import sleep_manual
import sleep_reconnect as rc
import sleep_vision


class Offline(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch.object(cmd.time, "sleep", side_effect=AssertionError("real wait")))
        self.enterContext(patch.object(sys.modules["__main__"], "HEARTBEAT", Mock(), create=True))
        self.enterContext(patch.multiple(guard, ADB=Path("fixture-only"), SERIAL="fixture:123",
                                       DATA=Path("fixture-only"), PROFILE="fixture",
                                       DISPLAY_ID=6, LAUNCHER_BOUND=False))
        self.enterContext(patch.multiple(cmd, ADAPTER=None, ACTIVE_CONTROLS=None,
                                       SELECTED_SERIAL=None, REQUESTED_SERIAL=None, HEARTBEAT=Mock()))
        for name in ("atomic_json", "read_json", "state_edit", "state_read"):
            self.enterContext(patch.object(guard, name, side_effect=AssertionError(name)))
        self.adb = self.enterContext(patch.object(guard, "adb", side_effect=AssertionError("ADB")))
        self.status = self.enterContext(patch.object(guard, "phone_status",
                                                     side_effect=AssertionError("phone status")))


class BindingChecks(Offline):
    def binding(self, required):
        profile = dict(device_type="emulator_mumu", android_user_or_profile="u0",
                       adb_serial="fixture:123", model="model", game_version={"name": "fixture"})
        rule = {"sha256": "fixture", "spec_version": "0.3"}
        adapter = Mock(android_display=6, multi_display=True, game_bound=True)
        status = {"foreground": guard.PACKAGE}
        calls = []

        def read(*args, **kwargs):
            if args == ("shell", "getprop", "ro.product.model"):
                return "model"
            if args == ("shell", "dumpsys", "package", guard.PACKAGE):
                return "  versionName=fixture"
            raise AssertionError(args)

        guard.read_json.side_effect = None
        guard.read_json.return_value = {"profiles": {"fixture": profile}}
        self.adb.side_effect = read
        self.status.side_effect = lambda **kwargs: calls.append("focus") or status
        adapter.discover.side_effect = lambda: calls.append("discover")
        with patch.object(cmd.sleep_adb_init, "ensure", return_value="fixture") as ensure, \
             patch.object(cmd.sleep_adb_init, "ACTIVE_SERIAL", "fixture:123"), \
             patch.object(cmd, "_choose_adb", return_value=Path("fixture-only")), \
             patch.object(cmd, "_select_serial", return_value="fixture:123") as serial, \
             patch.object(cmd, "verify_snapshot") as verify, \
             patch.object(cmd, "DisplayAdapter", return_value=adapter), \
             patch.object(cmd, "note_new_game_version", side_effect=AssertionError("version write")), \
             patch.object(guard, "rules", return_value=rule), \
             patch.object(cmd, "fullscreen_init", side_effect=lambda a: calls.append("init")) as init:
            answer = cmd.verify_binding(require_foreground=required)
        self.assertEqual(answer, (profile, status if required else None, rule))
        ensure.assert_called_once()
        serial.assert_called_once()
        self.assertIn(call("shell", "getprop", "ro.product.model"), self.adb.call_args_list)
        adapter.discover.assert_called_once()
        verify.assert_called_once()
        self.assertIs(cmd.ADAPTER, adapter)
        if required:
            init.assert_called_once_with(adapter)
            self.status.assert_called_once_with(require_hold=False)
            self.assertEqual(calls, ["discover", "init", "focus"])
        else:
            init.assert_not_called()
            self.status.assert_not_called()
            self.assertEqual(calls, ["discover"])

    def test_background_discovery_rechecks_device_without_initializing(self):
        self.binding(False)

    def test_normal_discovery_initializes_and_checks_foreground(self):
        self.binding(True)


EXTERNAL = ("com.android.vending/.AssetBrowserActivity", "com.google.android.gms/.Account")


def other(component):
    return guard.GuardError(f"OTHER_APP_FOREGROUND: Pokémon Sleep focus unconfirmed (focus={component})")


class ExternalReturn(Offline):
    def route(self, rematch, lingering):
        for app in EXTERNAL:
            with self.subTest(app=app, rematch=rematch, lingering=lingering):
                phone = NS(owns_input=True, frames=[], profile={"android_user_or_profile": "u0"},
                           wait=Mock(), record=Mock())
                external = other(app)
                error = guard.GuardError("DISPLAY_UNAVAILABLE：舊顯示器已消失") if rematch else external
                replies = [external] * (int(rematch) + (2 if lingering else 0))
                verify = Mock(side_effect=[*replies, ("profile", {"foreground": guard.PACKAGE}, "rule")])
                connection = rc.ConnectionRecovery(phone, verify)
                # A HOME check is permitted, a relaunch or an account interaction is not.
                with patch.object(connection, "_relaunch_from_launcher", return_value=None), \
                     patch.object(connection, "_launcher_focused", return_value=False), \
                     patch.object(connection, "_reserve", side_effect=AssertionError("restart")):
                    result = connection.recover(error)
                self.assertEqual(result, "OTHER_APP_CLOSED")
                self.assertEqual(verify.call_count, len(replies) + 1)
                self.assertFalse(connection.launches or connection.force_restarts)
                self.adb.assert_not_called()

    def test_external_stays_visible_then_closes(self):
        self.route(False, True)

    def test_external_already_closed_on_next_check(self):
        self.route(False, False)

    def test_rematch_sees_external_then_game(self):
        self.route(True, True)

    def test_rematch_must_remember_even_one_confirmed_external(self):
        self.route(True, False)


class ReachedVerification(BaseException):
    """Stop at the first post-wait verification, before any recovery action."""


class WaitDispatch(Offline):
    def test_active_patrol_after_external_return_waits_120_before_verifying(self):
        # Execute the real patrol dispatcher and ManualRecovery wait with a fake clock.
        # Only the route result is supplied here. ExternalReturn covers its production.
        elapsed = [0.0]
        controls = Mock(dialog_001100=False)
        controls.restore_protection.side_effect = [None, AssertionError("unexpected retry")]
        phone = Mock(owns_input=True, frames=[], controls=controls, adapter=None,
                     profile={"android_user_or_profile": "u0"}, metrics={})
        phone.exclusive.return_value = nullcontext()
        phone.wait.side_effect = lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds)
        engine = Mock(io=phone, cycle_id=None, error_001100_state={}, start_recovery={})
        err = other(EXTERNAL[1])
        engine.step.side_effect = [err, AssertionError("continued before the manual wait")]
        engine.observe_manual_recovery.side_effect = ReachedVerification()
        recovery = Mock()
        recovery.recover.return_value = "OTHER_APP_CLOSED"
        manual = sleep_manual.ManualRecovery(engine, clock=lambda: elapsed[0])
        startup = ({"game_version": {"name": "fixture"}}, {"foreground": guard.PACKAGE},
                   {"spec_version": "0.3", "sha256": "fixture"})
        args = NS(diagnose=False, resume=True, cycles=0)
        with patch.object(cmd, "host_keep_awake", return_value=True), \
             patch.object(cmd, "startup_verify", return_value=startup), \
             patch.object(cmd, "verify_binding", return_value=startup), \
             patch.object(cmd, "Phone", return_value=phone), \
             patch.object(cmd, "supervised", return_value=False), \
             patch.object(cmd, "step_timing", return_value=()), \
             patch.object(cmd.shutil, "disk_usage", return_value=NS(free=100 * 2**30)), \
             patch.object(sleep_vision, "Vision"), \
             patch.object(sleep_loop, "Engine", return_value=engine), \
             patch.object(sleep_manual, "ManualRecovery", return_value=manual), \
             patch.object(rc, "ConnectionRecovery", return_value=recovery):
            with self.assertRaises(ReachedVerification):
                cmd._run(args, controls)
        recovery.recover.assert_called_once_with(err)
        phone.protect_manual.assert_called_once_with(120.0, False)
        self.assertEqual(elapsed[0], 120.0)
        engine.observe_manual_recovery.assert_called_once()
        engine.step.assert_called_once()
        self.adb.assert_not_called()
        for action in ("capture", "tap", "swipe", "tap_native", "exit_page"):
            getattr(phone, action).assert_not_called()
