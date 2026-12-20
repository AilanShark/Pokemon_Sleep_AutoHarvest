"""ISS-28. In-memory replay of cycle 467, lap 4 (step-0336.md). No device or files."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sleep_loop import Engine, EngineBlocked
from sleep_vision import View


GREEN = "greengrass_isle"
KEY = "patrol:lap-4-down"
EDGES = dict(up=2013.0, down=-136.0)
STILL = "NO_MOVEMENT_CONFIRMED"


def camp():
    return View(True, scene_key=GREEN)


class GreenStillRetry(unittest.TestCase):
    def setUp(self):
        self.prepare()

    def prepare(self):
        # The fourth up stage is already complete. A single failed departure
        # must not invalidate the first three laps or add a down stage.
        self.stages = [dict(lap=lap, direction=side)
                       for lap in range(1, 5) for side in ("up", "down")
                       if (lap, side) != (4, "down")]
        self.run = dict(trigger_count=467, completed_laps=3,
                        direction_stages=deepcopy(self.stages), attempts={})
        self.cp = dict(scene_key=GREEN, position=[0.0, 2013.0], edges=dict(EDGES),
                       last_stage="patrol:lap-4-up", last_motion=STILL, still=0,
                       seek=None, unknown=0, tracks=[], pending_drops=[])
        self.first, self.before, self.early, self.late = (camp() for _ in range(4))
        self.retry = Mock(return_value=True)
        e = self.e = Engine.__new__(Engine)

        @contextmanager
        def edit():
            yield self.run, self.cp, {}, {}

        e._update = edit
        e.captured_at = 0
        e.io = NS(adapter=NS(landscape=True), swipe=Mock(return_value=None), wait=Mock(),
                  evidence=Mock(side_effect=lambda frame, label: frame + ".png"))
        e.vision = NS(motion=Mock(return_value="UNKNOWN"), edge_rebound=Mock(return_value=None),
                      green_still_after_tag_motion=self.retry, ground=lambda *args: True,
                      drag=lambda *args: ((1620, 1956), (1620, 1284)))
        e._capture = Mock(side_effect=[("early", self.early), ("late", self.late)])
        e._remember_drops = Mock()
        e._record_screen = Mock()

    def move(self, **options):
        return self.e._move(self.first, "before", self.before, self.run, self.cp,
                            KEY, "down", **options)

    def check(self, cp=None, key=KEY, direction="down", views=None):
        frames = views if views is not None else (self.before, self.early, self.late)
        return self.e._green_still_retry(self.cp if cp is None else cp, key, direction, *frames)

    def assert_no_turn(self):
        self.assertEqual(self.run["completed_laps"], 3)
        self.assertEqual(self.run["direction_stages"], self.stages)
        self.assertEqual(self.e._stage(self.run, self.cp), (KEY, "down"))
        self.assertIsNone(self.cp["intent"])
        self.assertFalse(self.cp.get("hud_pan_edges"))

    def test_reverified_unknown_preserves_upper_edge_charges_once_and_rejects_turn(self):
        self.move()
        self.retry.assert_called_once()
        before, early, late, direction = self.retry.call_args.args
        self.assertIs(before, self.before)
        self.assertIs(early, self.early)
        self.assertIs(late, self.late)
        self.assertEqual(direction, "down")
        self.assertEqual(self.e._capture.call_count, 2)
        self.e.io.evidence.assert_any_call("before", "green-tag-planned")
        self.e.io.evidence.assert_any_call("early", "green-tag-early")
        self.assertEqual(self.cp["latest_evidence"], "late.png")
        self.e.io.swipe.assert_called_once()
        self.assertEqual(self.cp["edges"], EDGES)
        self.assertEqual(self.cp["position"], [0.0, 2013.0])
        self.assertEqual(self.cp["last_motion"], STILL)
        self.assertEqual(self.cp["still"], 0)
        self.assertEqual(self.cp["unknown"], 0)
        self.assertIsNone(self.cp["last_start"])
        self.assertFalse(self.cp.get("unresolved_motion"))
        self.assertEqual(self.run["attempts"], {KEY: 1})
        self.assertTrue(self.e._green_retry_right(self.cp, "down", False))
        self.assert_no_turn()

    def test_absent_unknown_counter_and_only_verified_upper_edge_are_supported(self):
        del self.cp["unknown"]
        del self.cp["edges"]["down"]
        prior = deepcopy(self.cp)
        self.assertIs(self.check(), True)
        self.assertEqual(self.cp, prior)
        self.retry.assert_called_once()

    def test_unproven_top_overlapping_edges_wrong_scene_or_prior_unknown_fail_closed(self):
        for change in (dict(scene_key="taupe_hollow"), dict(scene_key=None),
                       dict(position=[0, 1000]), dict(position=[0, -136]),
                       dict(edges={}), dict(edges={"down": -136}),
                       dict(edges=dict(up=2013, down=2013)),
                       dict(edges=dict(up=2013, down=1990)),
                       dict(seek="down"), dict(unknown=1)):
            with self.subTest(change=change):
                self.assertFalse(self.check(cp=dict(self.cp, **change)))
        self.retry.assert_not_called()

    def test_only_downward_lap_keys(self):
        for key, direction in (("patrol:lap-4-up", "up"), (KEY, "up"),
                               ("patrol:lap-4-up", "down"), ("patrol:seek-down", "down"),
                               ("hud-reframe:down", "down"), ("home:down", "down"),
                               ("patrol:lap-0-down", "down"), ("patrol:lap-5-down", "down")):
            with self.subTest(key=key, direction=direction):
                self.assertFalse(self.check(key=key, direction=direction))
        self.retry.assert_not_called()

    def test_each_observation_must_be_independent_and_from_the_same_camp(self):
        frames = (self.before, self.early, self.late)
        for i in range(3):
            for invalid in (View(False, scene_key=GREEN), View(True, scene_key="taupe_hollow"),
                            View(True), frames[(i + 1) % 3]):
                with self.subTest(index=i, scene=invalid.scene_key, camp=invalid.camp):
                    views = list(frames)
                    views[i] = invalid
                    self.assertFalse(self.check(views=views))
        self.retry.assert_not_called()

    def test_insufficient_terrain_evidence_follows_original_unknown_path(self):
        self.retry.return_value = False
        self.move()
        self.retry.assert_called_once()
        self.e.io.swipe.assert_called_once()
        self.assertEqual(self.cp["edges"], {})
        self.assertEqual(self.cp["unknown"], 1)
        self.assertEqual(self.cp["last_motion"], "UNKNOWN")
        diagnostic, = self.cp["unresolved_motion"]
        self.assertEqual((diagnostic["before"], diagnostic["early_after"], diagnostic["after"]),
                         ("before.png", "early.png", "late.png"))
        self.assertEqual(self.run["attempts"][KEY], 1)
        self.assert_no_turn()

    def test_previous_unknown_keeps_two_failure_recovery(self):
        self.cp["unknown"] = 1
        self.move()
        self.retry.assert_not_called()
        self.assertEqual(self.cp["edges"], {})
        self.assertEqual(self.cp["motion_recovery"][KEY], 1)
        self.e.io.swipe.assert_called_once()
        self.assert_no_turn()

    def test_real_short_motion_on_second_capture_never_becomes_a_retry(self):
        self.e.vision.motion.side_effect = ["UNKNOWN", "MOVED"]
        self.e.vision.last_shift = (0, -10)
        self.move()
        self.retry.assert_not_called()
        self.assertEqual(self.cp["last_motion"], "MOVED")
        self.assertEqual(self.cp["position"], [0.0, 2003.0])
        self.assert_no_turn()

    def test_confirmed_rebound_precedes_tag_fallback(self):
        self.e.vision.edge_rebound.return_value = (0, 5)
        self.move()
        self.assertEqual(self.e.vision.edge_rebound.call_count, 2)
        self.retry.assert_not_called()
        self.assertEqual(self.cp["position"], [0.0, 2018.0])
        self.assertEqual(self.cp["edge_rebounds"][-1]["stage"], KEY)
        self.assert_no_turn()

    def test_single_noncamp_capture_cannot_trigger_a_retry(self):
        self.early.camp = False
        self.move()
        self.assertEqual(self.e._capture.call_count, 1)
        self.retry.assert_not_called()
        self.assertEqual(self.cp["last_motion"], "UNKNOWN")
        self.assert_no_turn()

    def test_return_and_observation_swipes_keep_ordinary_unknown_handling(self):
        for options in (dict(returning=True), dict(observation_swipe=True),
                        dict(recover_drops=("pending",))):
            with self.subTest(options=options):
                self.prepare()
                self.move(**options)
                self.retry.assert_not_called()
                self.assertEqual(self.cp["last_motion"], "UNKNOWN")
                self.assertEqual(self.cp["edges"], {})
                self.assert_no_turn()

    def test_attempt_24_is_charged_and_the_next_swipe_is_refused(self):
        self.run["attempts"][KEY] = 23
        self.move()
        self.assertEqual(self.run["attempts"][KEY], 24)
        self.e._restart_from_start = Mock(return_value=False)
        self.e._limit_recovery = Mock(return_value="test")
        self.e._halt = Mock(side_effect=EngineBlocked("24"))
        with self.assertRaises(EngineBlocked):
            self.move()
        self.e.io.swipe.assert_called_once()
        self.assert_no_turn()
