"""v13h (2026-11-26 user correction): harvest strategy after help / candy / main skill.

Checks the real Engine.step() operation order with fake phone and vision:
the horizontal sweep follows every triggered help bubble regardless of how
many drops were recognised, a main skill sweeps after it settles when drops
are present, candy never sweeps but its hidden help bubble is taken next, and
precise single taps remain the residual / leftover tool.
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import sleep_vision as sv  # noqa: E402
from sleep_vision import Target  # noqa: E402
import test_sleep_loop as base  # noqa: E402
from test_v12_help_sweep import SweepPhone  # noqa: E402

loop = base.loop


class OrderPhone(SweepPhone):
    """Records taps and sweeps in one ordered log."""

    def __init__(self):
        super().__init__()
        self.log = []

    def tap(self, frame, x, y):
        super().tap(frame, x, y)
        self.log.append(("tap", (x, y)))

    def sweep(self, frame, points, interval):
        self.log.append(("sweep", len(points)))
        return super().sweep(frame, points, interval)


def berry(x, y):
    return Target("berry", "berry", (x, y))


class Strategy(unittest.TestCase):
    def setUp(self):
        self.case = base.EngineTests("test_reject_stale_frame_never_consumes_allowance")
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.case.data["accounts"].setdefault(self.case.engine.account, {"identity_status":"VERIFIED"})
        self.case.phone = OrderPhone()
        self.case.engine = self.case.make_engine()
        self.engine, self.phone = self.case.engine, self.case.phone
        self.engine.start()

    def tap_bubble(self, target, after, cleared=True):
        self.phone.frame = base.scene(target, helpers=((target.label, target.point),))
        self.phone.next_scene = after
        with base.patch.object(loop, "bubble_patch_cleared", return_value=cleared), \
                base.patch.object(loop, "bubble_gone_after", return_value=cleared):
            return self.engine.step()

    def kinds(self):
        return [k for k, _ in self.phone.log]


class NormalHelpTests(Strategy):
    def test_a_few_drops_still_sweep_then_residual_single_tap(self):
        helper = Target("help", "shuckle", (600, 1200), (600, 1000))
        residual = berry(900, 1500)   # outside the sweep path
        msg = self.tap_bubble(helper, base.scene(residual, helpers=(("shuckle", (600, 1200)),)))
        self.assertIn("水平連點", msg)
        self.assertEqual(self.kinds()[:2], ["tap", "sweep"])
        self.engine.step()            # residual recognised on the fresh frame
        self.assertEqual(self.phone.log[2], ("tap", residual.point))

    def test_empty_recognition_still_sweeps(self):
        helper = Target("help", "heracross", (600, 1200), (600, 1000))
        self.tap_bubble(helper, base.scene(helpers=(("heracross", (600, 1200)),)))
        self.assertEqual(self.kinds(), ["tap", "sweep"])

    def test_large_backlog_from_normal_help_widens_the_path(self):
        # e.g. first start / long pause / Reset: many drops, no main skill
        helper = Target("help", "heracross", (600, 1200), (600, 1000))
        pile = [berry(600 + dx, 1200 + dy) for dx in (-230, -120, 0, 120, 230) for dy in (190, 330)]
        self.tap_bubble(helper, base.scene(*pile, helpers=(("heracross", (600, 1200)),)))
        self.assertEqual(self.kinds(), ["tap", "sweep"])
        points = self.phone.sweeps[0]
        self.assertGreater(len(points), sv.SWEEP_MAX_POINTS)
        self.assertLessEqual(len(points), sv.SWEEP_MAX_POINTS_LARGE)
        rows = {y - 1200 for _, y in points}
        self.assertIn(190, rows)
        self.assertTrue(any(abs(r - 330) <= 10 for r in rows))
        xs = [x for x, _ in points]
        self.assertLessEqual(min(xs), 600 - 230)
        self.assertGreaterEqual(max(xs), 600 + 230)

    def test_deferred_normal_help_sweep_never_needs_a_recognised_drop(self):
        self.engine.pending_sweep = {"label": "shuckle", "point": [600, 1200], "view": base.scene(),
                                     "at": loop.time.monotonic(), "skill": False, "checks": 0}
        view = base.scene(helpers=(("shuckle", (620, 1200)),))
        msg = self.engine._pending_sweep(view, view, view)
        self.assertIn("水平連點", msg)
        self.assertEqual(len(self.phone.sweeps), 1)
        self.assertIsNone(self.engine.pending_sweep)

    def test_help_after_reset_relaunch_behaves_the_same(self):
        # A relaunched (Reset / restarted) program has no memory of earlier
        # harvests; the first triggered help bubble still sweeps.
        self.engine = self.case.engine = self.case.make_engine()
        self.engine.start()
        helper = Target("help", "mew", (600, 1100), (600, 900))
        self.tap_bubble(helper, base.scene(helpers=(("mew", (600, 1100)),)))
        self.assertEqual(self.kinds(), ["tap", "sweep"])


class MainSkillTests(Strategy):
    def skill_tap(self, label="heracross", body=(600, 1200)):
        helper = Target("help", label, body, (body[0], body[1] - 200))
        msg = self.tap_bubble(helper, base.scene(camp=False))   # skill cut-in screen
        self.assertEqual(self.phone.sweeps, [])
        self.assertTrue(self.engine.pending_sweep and self.engine.pending_sweep["skill"])
        self.assertIn("主技能", msg)
        self.engine.skill_return = False        # animation and camera settled
        return helper

    def settled(self, view):
        return self.engine._pending_sweep(view, view, view)

    def test_skill_with_large_drops_sweeps_after_settling_at_new_position(self):
        self.skill_tap()
        pile = [berry(520 + dx, 1100 + dy) for dx in (-200, 0, 200) for dy in (190, 320)]
        msg = self.settled(base.scene(*pile, helpers=(("heracross", (520, 1100)),)))
        self.assertIn("水平連點", msg)
        self.assertEqual(len(self.phone.sweeps), 1)
        self.assertTrue(all(y - 1100 in {190} or abs(y - 1100 - 320) <= 10 for _, y in self.phone.sweeps[0]))

    def test_skill_without_own_drops_but_with_help_drops_still_sweeps(self):
        self.skill_tap()
        msg = self.settled(base.scene(berry(640, 1390), helpers=(("heracross", (600, 1200)),)))
        self.assertIn("水平連點", msg)
        self.assertEqual(len(self.phone.sweeps), 1)

    def test_skill_without_drops_sweeps_once_on_first_stable_pair(self):
        self.skill_tap()
        view = base.scene(helpers=(("heracross", (600, 1200)),))
        self.assertIn("水平連點", self.settled(view))
        self.assertEqual(len(self.phone.sweeps), 1)
        self.assertIsNone(self.engine.pending_sweep)

    def test_bottom_side_of_landscape_still_sweeps_outside_hud(self):
        self.skill_tap(body=(600, 1800))
        view = base.scene(helpers=(("heracross", (600, 1800)),))
        self.assertIn("水平連點", self.settled(view))
        self.assertEqual(len(self.phone.sweeps), 1)

    def test_camera_moved_and_helper_lost_uses_no_old_coordinates(self):
        self.skill_tap(label="helper")
        self.case.vision.background_change = lambda a, b: {"kind": "TRANSLATED"}
        msg = self.settled(base.scene(berry(600, 1400)))
        self.assertIn("不用舊座標", msg)
        self.assertEqual(self.phone.sweeps, [])


class CandyTests(Strategy):
    def test_candy_alone_never_sweeps(self):
        candy = Target("candy", "shuckle", (600, 1200), (600, 1000))
        self.tap_bubble(candy, base.scene(helpers=(("shuckle", (600, 1200)),)))
        self.engine.step()
        self.assertEqual(self.phone.sweeps, [])
        self.assertIsNone(self.engine.candy_followup)

    def test_help_hidden_under_candy_is_taken_next_then_swept(self):
        candy = Target("candy", "shuckle", (600, 1200), (600, 1000))
        hidden = Target("help", "shuckle", (600, 1200), (600, 1005))
        msg = self.tap_bubble(candy, base.scene(hidden, helpers=(("shuckle", (600, 1200)),)))
        self.assertIn("幫忙氣泡", msg)
        self.phone.next_scene = base.scene(helpers=(("shuckle", (600, 1200)),))
        with base.patch.object(loop, "bubble_patch_cleared", return_value=True), \
                base.patch.object(loop, "bubble_gone_after", return_value=True):
            self.engine.step()
        self.assertEqual(self.phone.log[0], ("tap", candy.point))
        self.assertEqual(self.phone.log[1], ("tap", hidden.point))
        self.assertEqual(self.phone.log[2][0], "sweep")
        self.assertIsNone(self.engine.candy_followup)


if __name__ == "__main__":
    unittest.main()
