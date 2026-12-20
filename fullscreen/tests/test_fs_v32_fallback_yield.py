"""v32 (F.39): a residual-drop fallback is cancelled at most once per window by a
higher bubble that the planner already passed over; new bubbles always cancel it."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sleep_loop import Engine, FrameChanged, FALLBACK_YIELD_SECONDS  # noqa: E402
from sleep_vision import Target, View  # noqa: E402

DROP = Target("ingredient", "soothingcacao", (3900, 2300))
HELP = Target("help", "heracross", (2300, 2350), (2310, 2180), owner_box=(2200, 2200, 2420, 2450))


class FallbackYieldTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        e = Engine.__new__(Engine)
        e.clock = lambda: self.now
        e.vision_seconds = 0.0
        e.registrations = {}
        e.alternate_touch = False
        e.planned_skill_retry = None
        e._drop_fallback_over_walking = True
        e._guard_manual_page = lambda *a: None
        e._guard_geometry = lambda *a: (_ for _ in ()).throw(AssertionError("stationary fast path expected"))
        e._state = lambda: ({}, {}, {})
        e._eligible = lambda t, *a: True
        e._remember_drops = lambda *a: None
        e._collect_stationary = lambda *a: True
        self.match = {}

        def same(target, old, view):
            if target.kind == "ingredient":
                return target
            return self.match.get(target.bubble)
        e._same_harvest = same
        self.e = e

    def preflight(self, fresh_targets, old_targets=(DROP, HELP)):
        old = View(True, tuple(old_targets), True)
        fresh = View(True, tuple(fresh_targets), True)
        fresh._stationary_ref_id = id(old)
        fresh.stage_timing = {"fast_preflight": True}
        self.e.vision = SimpleNamespace(inspect=lambda frame: fresh)
        self.e.planned_target = DROP
        self.e.harvest_observation = ("f0", old, DROP, "ev.png", "tid")
        return self.e.before_harvest("f0", "f1")

    def test_settled_higher_cancels_once_then_the_drop_is_collected(self):
        moved = Target("help", "heracross", (2320, 2350), (2330, 2180))
        self.match[moved.bubble] = HELP
        with self.assertRaisesRegex(FrameChanged, "出現優先度更高的目標"):
            self.preflight((DROP, moved))
        self.now += 14
        self.assertEqual(self.preflight((DROP, moved)), DROP.point)

    def test_window_expiry_restores_one_renewed_chance(self):
        self.match[HELP.bubble] = HELP
        with self.assertRaises(FrameChanged):
            self.preflight((DROP, HELP))
        self.now += FALLBACK_YIELD_SECONDS + 1
        with self.assertRaises(FrameChanged):
            self.preflight((DROP, HELP))
        self.now += 10
        self.assertEqual(self.preflight((DROP, HELP)), DROP.point)

    def test_new_bubble_always_cancels_even_after_the_window_is_used(self):
        self.match[HELP.bubble] = HELP
        with self.assertRaises(FrameChanged):
            self.preflight((DROP, HELP))
        newcomer = Target("help", "pikachu", (900, 900), (910, 730))
        for _ in range(3):
            self.now += 10
            with self.assertRaisesRegex(FrameChanged, "出現優先度更高的目標"):
                self.preflight((DROP, HELP, newcomer))

    def test_new_bubble_does_not_use_the_settled_window(self):
        newcomer = Target("help", "pikachu", (900, 900), (910, 730))
        self.match[HELP.bubble] = HELP
        with self.assertRaises(FrameChanged):
            self.preflight((DROP, HELP, newcomer))
        self.now += 10
        with self.assertRaises(FrameChanged):
            self.preflight((DROP, HELP))
        self.now += 10
        self.assertEqual(self.preflight((DROP, HELP)), DROP.point)

    def test_a_different_far_helper_gets_its_own_chance(self):
        far = Target("help", "pikachu", (900, 900), (910, 730))
        self.match[HELP.bubble] = HELP
        self.match[far.bubble] = far
        with self.assertRaises(FrameChanged):
            self.preflight((DROP, HELP))
        self.now += 10
        with self.assertRaises(FrameChanged):
            self.preflight((DROP, HELP, far), old_targets=(DROP, HELP, far))
        self.now += 10
        self.assertEqual(self.preflight((DROP, HELP, far), old_targets=(DROP, HELP, far)), DROP.point)

    def test_unmatched_walking_bubble_still_does_not_cancel(self):
        walking = Target("help", "heracross", (2400, 2350), (2410, 2180))
        self.assertEqual(self.preflight((DROP, walking)), DROP.point)

    def test_ordinary_planned_drop_keeps_yielding_every_time(self):
        self.e._drop_fallback_over_walking = False
        self.match[HELP.bubble] = HELP
        for _ in range(3):
            self.now += 10
            with self.assertRaisesRegex(FrameChanged, "出現優先度更高的目標"):
                self.preflight((DROP, HELP), old_targets=(DROP,))

    def test_other_cancellation_causes_are_unchanged(self):
        self.match[HELP.bubble] = HELP
        self.e._collect_stationary = lambda *a: False
        old = View(True, (DROP, HELP), True)
        fresh = View(True, (DROP, HELP), True)
        fresh.stage_timing = {}
        self.e.vision = SimpleNamespace(inspect=lambda frame: fresh, register=lambda *a: (0.0, 0.0))
        self.e._guard_geometry = lambda *a: None
        self.e._registered_shift = lambda *a: (0.0, 0.0)
        self.e.planned_target = DROP
        self.e.harvest_observation = ("f0", old, DROP, "ev.png", "tid")
        with self.assertRaisesRegex(FrameChanged, "營地未確認靜止"):
            self.e.before_harvest("f0", "f1")
        self.assertEqual(getattr(self.e, "_fallback_yields", []), [])


if __name__ == "__main__":
    unittest.main()
