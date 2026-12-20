"""v12f (2026-11-26): post-help horizontal sweep bound to the help-bubble harvest."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import sleep_vision as sv  # noqa: E402
from sleep_vision import Target  # noqa: E402
import test_sleep_loop as base  # noqa: E402


class SweepPointTests(unittest.TestCase):
    def view(self, block=None):
        return base.Obj(sweep_block=block)

    def test_rows_follow_each_helper_profile(self):
        body = (600, 1200)
        for label, rows in (("shuckle", (150,)), ("heracross", (190,)), ("mew", (290,)), ("unknownmon", (185, 250))):
            pts = sv.sweep_points(self.view(), label, body)
            self.assertEqual(sorted({y - body[1] for _, y in pts}), sorted(rows), label)
            self.assertLessEqual(len(pts), sv.SWEEP_MAX_POINTS)
            xs = sorted({x for x, _ in pts})
            self.assertTrue(all(b - a <= sv.SWEEP_SPACING + 1 for a, b in zip(xs, xs[1:])), label)

    def test_points_never_leave_red_frame_or_enter_protected_mask(self):
        block = np.zeros((sv.WORK[1], sv.WORK[0]), np.uint8)
        wx, wy = sv.reduced((600, 1390))
        block[wy-10:wy+10, wx-10:wx+10] = 255          # e.g. Snorlax / facility pixel
        pts = sv.sweep_points(self.view(block), "heracross", (600, 1200))
        self.assertNotIn((600, 1390), pts)
        self.assertTrue(all(sv.in_action(p, 8) for p in pts))
        edge = sv.sweep_points(self.view(), "shuckle", (40, sv.ACTION_RECT[3] - 50))
        self.assertEqual(edge, [])


class SweepPhone(base.FakePhone):
    def __init__(self):
        super().__init__()
        self.sweeps = []

    def sweep(self, frame, points, interval):
        self.sweeps.append(list(points))
        return len(points)


class HarvestSweepTests(unittest.TestCase):
    def setUp(self):
        self.case = base.EngineTests("test_reject_stale_frame_never_consumes_allowance")
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.case.data["accounts"].setdefault(self.case.engine.account, {"identity_status":"VERIFIED"})
        self.case.phone = SweepPhone()
        self.case.engine = self.case.make_engine()
        self.engine, self.phone = self.case.engine, self.case.phone
        self.engine.start()

    def harvest(self, target, after):
        self.phone.frame = base.scene(target)
        self.phone.next_scene = after
        return self.engine.step()

    def test_triggered_help_bubble_sweeps_even_without_any_recognised_drop(self):
        helper = Target("help", "shuckle", (600, 1200), (600, 1000))
        with base.patch.object(base.loop, "bubble_patch_cleared", return_value=True):
            message = self.harvest(helper, base.scene(helpers=(("shuckle", (600, 1200)),)))
        self.assertEqual(self.phone.taps, [helper.point])
        self.assertEqual(len(self.phone.sweeps), 1)
        self.assertTrue(all(y == 1350 for _, y in self.phone.sweeps[0]))
        self.assertIn("水平連點", message)

    def test_candy_bubble_never_sweeps(self):
        candy = Target("candy", "shuckle", (600, 1200), (600, 1000))
        with base.patch.object(base.loop, "bubble_patch_cleared", return_value=True):
            self.harvest(candy, base.scene(helpers=(("shuckle", (600, 1200)),)))
        self.assertEqual(self.phone.taps, [candy.point])
        self.assertEqual(self.phone.sweeps, [])

    def test_bubble_still_present_sweeps_after_the_attempt(self):
        helper = Target("help", "shuckle", (600, 1200), (600, 1000))
        with base.patch.object(base.loop, "bubble_patch_cleared", return_value=False):
            self.harvest(helper, base.scene(helper))
        self.assertEqual(len(self.phone.sweeps), 1)

    def test_sweep_uses_current_helper_position(self):
        helper = Target("help", "heracross", (600, 1200), (600, 1000))
        with base.patch.object(base.loop, "bubble_patch_cleared", return_value=True):
            self.harvest(helper, base.scene(helpers=(("heracross", (680, 1210)),)))
        xs = [x for x, _ in self.phone.sweeps[0]]
        self.assertEqual((min(xs) + max(xs)) // 2, 680)
        self.assertTrue(all(y == 1400 for _, y in self.phone.sweeps[0]))

    def test_after_main_skill_relocates_or_refuses_stale_coordinates(self):
        self.engine.pending_sweep = {"label": "heracross", "point": [600, 1200], "view": base.scene(),
                                     "at": base.loop.time.monotonic()}
        # v13h (2026-11-26 user correction): after a main skill the sweep runs
        # when drops are present around the re-located helper.
        view = base.scene(Target("ingredient", "honey", (520, 1290)), helpers=(("heracross", (500, 1100)),))
        msg = self.engine._pending_sweep(view, view, view)
        self.assertIn("水平連點", msg)
        self.assertTrue(all(y == 1290 for _, y in self.phone.sweeps[-1]))
        # camera moved and helper not found: no sweep on the old coordinates
        self.engine.pending_sweep = {"label": "helper", "point": [600, 1200], "view": base.scene(),
                                     "at": base.loop.time.monotonic()}
        self.case.vision.background_change = lambda a, b: {"kind": "TRANSLATED"}
        count = len(self.phone.sweeps)
        self.assertIn("不用舊座標", self.engine._pending_sweep(view, view, view))
        self.assertEqual(len(self.phone.sweeps), count)


if __name__ == "__main__":
    unittest.main()
