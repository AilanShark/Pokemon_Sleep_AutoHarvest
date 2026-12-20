"""F.4/F.5 initialization uses the game display's own, fresh records only."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import sleep_display as sd  # noqa: E402


def window(did, portrait=False):
    size, rot = ("2400x3840", 0) if portrait else ("3840x2400", 1)
    return (f"  Display: mDisplayId={did} (organized)\n"
            f"    init=2400x3840 600dpi cur={size} app={size}\n"
            f"    mRotation={rot}\n"
            "    mCurrentFocus=Window{abc u0 jp.pokemon.pokemonsleep/.commonutility.UnityPlayerActivity}\n"
            "    isKeyguardShowing=false\n")


def configuration(portrait=False):
    bounds, land, rot = ("2400, 3840", "port", 0) if portrait else ("3840, 2400", "land", 90)
    return ("      CurrentConfiguration={1.0 460mcc?mnc [zh_TW_#Hant] ldltr 600dpi lrg "
            f"{land} night finger winConfig={{ mBounds=Rect(0, 0 - {bounds}) "
            f"mAppBounds=Rect(0, 0 - {bounds}) mMaxBounds=Rect(0, 0 - {bounds}) "
            f"mDisplayRotation=ROTATION_{rot} mWindowingMode=fullscreen "
            f"mActivityType=standard mRotation=ROTATION_{rot}}} s.6 fontWeightAdjustment=0}}\n"
            "      overrideOrientation=SCREEN_ORIENTATION_USER\n"
            "      requestedOrientation=SCREEN_ORIENTATION_PORTRAIT\n")


def activity(did, portrait=False, visible=True, config=True):
    flag = str(visible).lower()
    task = 241 + did
    record = (f"ActivityRecord{{4308531{did} u0 jp.pokemon.pokemonsleep/"
              f".commonutility.UnityPlayerActivity t{task}}}")
    return (f"Display #{did} (activities from top to bottom):\n"
            f"  * Task{{3b9667{did} #{task} type=standard A=10056:jp.pokemon.pokemonsleep "
            f"U=0 visible={flag} visibleRequested={flag} mode=fullscreen translucent=false sz=1}}\n"
            + (f"    topResumedActivity={record}\n" if visible else "")
            + f"    * Hist  #0: {record}\n"
            + (configuration(portrait) if config else ""))


class LandscapeBinding(unittest.TestCase):
    def setUp(self):
        self.adapter = sd.DisplayAdapter({"multi_display": True, "android_user_or_profile": "u0"})
        self.adapter.android_display = 6
        self.adapter.game_bound = True
        self.writes = []
        self.portrait = False
        self.queries = {}
        self.activities = None
        self.wms = None
        self.activity_reads = 0
        self.wms_reads = 0

    def expected(self):
        did = str(self.adapter.android_display)
        return [
                ("wm", "set-ignore-orientation-request", "-d", did, "true"),
                ("wm", "fixed-to-user-rotation", "-d", did, "enabled"),
                ("wm", "user-rotation", "-d", did, "lock", "1")]

    def fake(self, *args, **kwargs):
        self.assertEqual(args[0], "shell")
        command = args[1:]
        did = self.adapter.android_display
        portrait = self.portrait and len(self.writes) < 3
        if command == ("dumpsys", "window", "displays"):
            self.wms_reads += 1
            if self.wms is not None:
                return self.wms
            return window(9) + window(did, portrait)
        if command == ("dumpsys", "activity", "activities"):
            self.activity_reads += 1
            if self.activities is not None:
                return self.activities() if callable(self.activities) else self.activities
            return activity(did, portrait) + "Display #9 (activities from top to bottom):\n"
        if command[:1] == ("wm",) and command[2:] == ("-d", str(did)):
            data = {"size": "Physical size: 2400x3840",
                    "user-rotation": "free" if portrait else "lock 1",
                    "get-ignore-orientation-request":
                        f"ignoreOrientationRequest {'false' if portrait else 'true'} for displayId={did}",
                    "fixed-to-user-rotation": "default" if portrait else "enabled"}
            data.update(self.queries)
            return data[command[1]]
        self.assertIn(command, self.expected())
        self.writes.append(command)
        return ""

    def run_init(self, apply=True):
        with patch.object(sd.guard, "adb", side_effect=self.fake), patch.object(sd.time, "sleep"):
            return self.adapter.ensure_landscape(log=lambda message: None, apply=apply)

    def refuse(self):
        with self.assertRaises(sd.guard.GuardError):
            self.run_init()
        self.assertEqual(self.writes, [])

    def test_verified_landscape_never_resets(self):
        record = self.run_init()
        self.assertFalse(record["problems_after"])
        self.assertEqual(self.writes, [])
        self.assertGreater(self.wms_reads, 0)
        self.assertGreater(self.activity_reads, 0)

    def test_confirmed_portrait_sets_only_bound_nonzero_id_and_rechecks(self):
        self.adapter.android_display = 14
        self.portrait = True
        record = self.run_init()
        self.assertEqual(self.writes, self.expected())
        self.assertEqual(record["after"]["cur"], "3840x2400")
        self.assertEqual(record["after"]["activity"]["app_bounds"], (0, 0, 3840, 2400))
        self.assertFalse(record["problems_after"])
        self.assertGreaterEqual(self.wms_reads, 2)

    def test_display_zero_is_never_written(self):
        self.adapter.android_display = 0
        self.portrait = True
        self.refuse()

    def test_verify_only_does_not_correct_portrait(self):
        self.portrait = True
        with self.assertRaises(sd.guard.GuardError):
            self.run_init(apply=False)
        self.assertFalse(self.writes)

    def test_missing_display_segment_rejects_without_applying(self):
        self.wms = window(16) + window(60)
        self.refuse()

    def test_duplicate_wms_rejects_first_even_if_valid(self):
        self.wms = window(6) + window(6, True)
        self.refuse()

    def test_missing_current_size_or_rotation_is_unknown(self):
        for field in ("cur=3840x2400", "mRotation=1"):
            with self.subTest(field=field):
                self.wms = window(6).replace(field, "") + window(9)
                self.refuse()

    def test_wrong_display_configuration_cannot_fill_missing_record(self):
        self.activities = activity(6, config=False) + activity(8, visible=False)
        self.refuse()

    def test_other_hist_configuration_cannot_fill_game_record(self):
        self.activities = (activity(6, config=False)
                           + "    * Hist  #1: ActivityRecord{af28 u0 other.app/.Main t247}\n"
                           + configuration())
        self.refuse()

    def test_moved_game_cannot_write_to_old_id(self):
        self.portrait = True
        self.activities = "Display #6 (activities from top to bottom):\n" + activity(8)
        self.refuse()

    def test_two_visible_displays_are_ambiguous(self):
        self.portrait = True
        self.activities = activity(6, True) + activity(8)
        self.refuse()

    def test_gone_task_does_not_enable_writes(self):
        self.portrait = True
        self.activities = "Display #0 (activities from top to bottom):\n  * Task{e #1 type=home U=0 visible=true}\n"
        self.refuse()

    def test_missing_or_changed_physical_geometry_cannot_enable_writes(self):
        for response in ("", "Physical size: 3840x2400", "Physical size: 1920x1200"):
            with self.subTest(response=response):
                self.queries["size"] = response
                self.refuse()

    def test_move_before_first_setting_blocks_all_writes(self):
        self.portrait = True
        self.activities = lambda: activity(6, True) if self.activity_reads == 1 else activity(8)
        self.refuse()

    def test_move_after_first_setting_stops_remaining_commands(self):
        self.portrait = True
        self.activities = lambda: activity(8) if self.writes else activity(6, True)
        with self.assertRaises(sd.guard.GuardError):
            self.run_init()
        self.assertEqual(self.writes, self.expected()[:1])

    def test_reject_duplicated_activity_header(self):
        self.activities = activity(6, True) + "Display #6 (activities from top to bottom):\n"
        self.portrait = True
        self.refuse()

    def test_reject_ambiguous_task(self):
        extra = activity(6, True).split("\n", 1)[1]
        self.activities = activity(6, True) + extra
        self.portrait = True
        self.refuse()

    def test_reject_unbound_foreground(self):
        self.activities = activity(6, True).replace("jp.pokemon.pokemonsleep/", "other.app/", 1)
        self.portrait = True
        self.refuse()

    def test_reject_old_history_token(self):
        self.activities = activity(6, True).replace("43085316", "ffee3221", 1)
        self.portrait = True
        self.refuse()

    def test_reject_malformed_settings(self):
        for name, response in (("fixed-to-user-rotation", "error"), ("user-rotation", ""),
                               ("size", "Physical size: 2400x3840\nOverride size: unknown"),
                               ("get-ignore-orientation-request", "ignoreOrientationRequest true for displayId=9")):
            with self.subTest(name=name):
                self.queries = {name: response}
                self.refuse()

    def test_hidden_other_display_cannot_override_visible(self):
        self.activities = activity(8, True, visible=False) + activity(6)
        self.run_init()
        self.assertEqual(self.writes, [])
        self.assertEqual(self.activity_reads, 1)
        self.assertEqual(self.wms_reads, 1)

    def test_display_owner_gone_before_last_write(self):
        self.portrait = True
        self.activities = lambda: activity(8) if len(self.writes) == 3 else activity(6, True)
        with self.assertRaises(sd.guard.GuardError):
            self.run_init()
        self.assertEqual(self.writes, self.expected()[:3])

    def test_foreground_guard_preserves_shop_and_account(self):
        for name in ["com.android.vending/.Store", "com.google.android.gms/.Account"]:
            with self.subTest(name=name):
                self.portrait = True
                self.activities = activity(6, visible=False)
                self.wms = window(6, True).replace("jp.pokemon.pokemonsleep/.commonutility.UnityPlayerActivity", name)
                with self.assertRaises(sd.guard.GuardError) as caught:
                    self.run_init()
                self.assertIn("OTHER_APP_FOREGROUND", str(caught.exception))
                self.assertIn("(focus="+name+")", str(caught.exception))
                self.assertEqual(self.writes, [])

    def test_different_task_same_display_is_veto(self):
        self.portrait = True
        self.activities = activity(6, True) + (
            "  * Task{6 #27 type=standard A=12725:com.android.vending U=0 visible=true sz=1}\n"
            "    topResumedActivity=ActivityRecord{c26 u0 com.android.vending/.Store t27}\n")
        with self.assertRaisesRegex(sd.guard.GuardError,"OTHER_APP_FOREGROUND.*vending"):
            self.run_init()
        self.assertEqual(self.writes, [])

    def test_focus_conflict_between_writes(self):
        self.portrait = True
        self.activities = lambda: activity(6, True).replace(
            "jp.pokemon.pokemonsleep/", "com.google.android.gms/", 1) if self.writes else activity(6, True)
        with self.assertRaisesRegex(sd.guard.GuardError,"OTHER_APP_FOREGROUND.*gms"):
            self.run_init()
        self.assertEqual(self.writes, self.expected()[:1])

    def test_setup_needs_game_window_and_unlock(self):
        target = window(6, True)
        self.portrait = True
        for value in [target.replace("mCurrentFocus=", "noFocus="),
                      target + "    mCurrentFocus=null\n",
                      target.replace("isKeyguardShowing=false", "isKeyguardShowing=true"),
                      target.replace("isKeyguardShowing=false", "")]:
            with self.subTest(value=value):
                self.wms = value + window(11)
                self.refuse()

    def test_other_display_does_not_veto_the_game(self):
        self.wms = window(9).replace("jp.pokemon.pokemonsleep/", "com.google.android.gms/") + window(6)
        self.activities = activity(6) + activity(9).replace("jp.pokemon.pokemonsleep", "other.app")
        self.run_init()
        self.assertEqual(self.writes, [])
