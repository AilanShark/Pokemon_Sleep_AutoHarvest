"""v23 (user rules 2026-12-04): HUD-row reframe trigger, social-timer
continuity across jobs (v25), launch timeouts and recovery codes."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools")]
import sleep_geometry as geo
import sleep_loop
from sleep_loop import Engine


def target(box_native, kind="help", bubble_native=None):
    l, t, r, b = box_native
    box = geo.to_virtual((l, t)) + geo.to_virtual((r, b))
    point = geo.to_virtual(((l + r) // 2, (t + b) // 2))
    bubble = geo.to_virtual(bubble_native) if bubble_native else None
    return SimpleNamespace(kind=kind, label="helper", point=point, owner_box=box, bubble=bubble)


class HudRowSide(unittest.TestCase):
    def test_helper_behind_the_bottom_button_row(self):
        # Heracross standing behind 睡眠票證／商店 (2026-12-04 02:10 live view).
        self.assertEqual(Engine._hud_row_side(target((1640, 1700, 1960, 2050))), "down")

    def test_helper_below_the_row_also_pulls_down(self):
        self.assertEqual(Engine._hud_row_side(target((1500, 1900, 1800, 2140))), "down")

    def test_helper_left_of_the_buttons_is_not_moved(self):
        self.assertIsNone(Engine._hud_row_side(target((300, 1700, 700, 2050))))

    def test_helper_in_open_floor(self):
        self.assertIsNone(Engine._hud_row_side(target((1500, 900, 1800, 1300), bubble_native=(1650, 820))))

    def test_balloon_under_the_top_row_pulls_up(self):
        self.assertEqual(Engine._hud_row_side(target((1500, 520, 1800, 900), bubble_native=(1650, 430))), "up")

    def test_drops_are_never_reframed(self):
        self.assertIsNone(Engine._hud_row_side(target((1640, 1700, 1960, 2050), kind="berry")))


class SocialTimer(unittest.TestCase):
    def test_restarts_keep_success_across_background_jobs(self):
        import json
        import sleep_social as schedule
        now = "2026-12-07T12:03:00+08:00"
        account = {}
        with mock.patch.dict(os.environ, {"PMS_BACKGROUND_SESSION": "job-1"}):
            schedule.begin(account, now)
            schedule.received(account, {"result": "NO_NEW_RESEARCH", "evidence": "list"})
            schedule.complete(account, now, "camp")
        with mock.patch.dict(os.environ, {"PMS_BACKGROUND_SESSION": "job-2"}):
            restored = json.loads(json.dumps(account))
            self.assertFalse(schedule.ready(restored["social_schedule"], now))

    def test_no_relative_timer_is_consulted(self):
        self.assertFalse(hasattr(Engine, "_restore_social_timer"))
        self.assertFalse(hasattr(Engine, "_social_threshold"))


class RecoveryCodes(unittest.TestCase):
    def test_landscape_loss_is_bounded_recovery_not_a_final_stop(self):
        import sleep_cmd
        self.assertTrue(sleep_cmd.reset_eligible("LANDSCAPE_UNVERIFIED：遊戲顯示器 2 未達橫向基準"))
        self.assertTrue("LANDSCAPE_UNVERIFIED：x".startswith(sleep_cmd.GUARD_AUTO_RESUME_CODES))
        self.assertTrue(sleep_cmd.display_problem("LANDSCAPE_UNVERIFIED：x"))

    def test_crash_relaunch_waits_like_the_desktop_relaunch(self):
        source = (Path(__file__).resolve().parents[1] / "tools" / "sleep_reconnect.py").read_text(encoding="utf-8")
        self.assertNotIn("_start_target(user),timeout=8)", source)


if __name__ == "__main__":
    unittest.main()
