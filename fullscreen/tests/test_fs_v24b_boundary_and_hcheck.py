"""FullScreen v25：真正跨界才計圈，地圖只垂直拖曳，回收連點獨立。"""
from __future__ import annotations

import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import sleep_cmd
import sleep_loop
from sleep_loop import Engine, EngineBlocked


class VerticalBoundaryTurnTests(unittest.TestCase):
    def _make_engine(self, *, edges=None, position=None, seek=None):
        e = Engine.__new__(Engine)
        e.run = dict(attempts={}, trigger_count=1, completed_laps=0, direction_stages=[], lap_evidence=[])
        e.cp = dict(
            edges=dict(edges or {"down": 0.0, "up": 638.0}),
            position=list(position or [0.0, 0.0]),
            seek=seek,
            pending_drops=[],
            tracks=[],
            still=0,
            scene_key="taupe_hollow",
        )
        e.boundary_views = {}
        e.captured_at = 0.0
        e.zoom_pending = False
        e.force_zoom_pinch = False

        @contextmanager
        def edit():
            yield e.run, e.cp, {}, {}

        e._update = edit
        e._remember_drops = Mock()
        e._record_screen = Mock()
        e.io = NS(
            adapter=NS(landscape=True),
            swipe=Mock(),
            wait=Mock(),
            evidence=Mock(return_value="boundary.png"),
            notify_text=Mock(),
        )
        return e

    def test_completion_requires_four_full_laps_and_reentry_repeats_only_unfinished_lap(self):
        e = self._make_engine()
        e.cycle_id = "cycle"
        e._guard_scene = Mock()
        e._state = lambda: (e.run, e.cp, {})
        e.run["social_due"] = False
        e.cp["first_boundary_evidence"] = "boundary"
        view = NS(targets=())
        for _ in range(3):
            e._advance(e.run, e.cp, "up", "top")
            e._advance(e.run, e.cp, "down", "bottom")
        with self.assertRaisesRegex(EngineBlocked, "四圈"):
            e._complete("frame", view)
        e._advance(e.run, e.cp, "up", "fourth-top")
        self.assertTrue(e.restart_lap_from_start("reentry"))
        self.assertEqual(e.run["completed_laps"], 3)
        self.assertEqual(len(e.run["direction_stages"]), 6)
        self.assertTrue(e.cp["zoom_required"])
        self.assertEqual(e._stage(e.run, e.cp)[0], "patrol:seek-down")
        e._advance(e.run, e.cp, "down", "seek")
        self.assertEqual(e.run["completed_laps"], 3)
        e._advance(e.run, e.cp, "up", "top")
        e._advance(e.run, e.cp, "down", "bottom")
        self.assertIn("已完成四圈", e._complete("frame", view))
        self.assertEqual(e.run["status"], "COMPLETED")
        self.assertIsNone(e.cycle_id)

    def test_moved_to_recorded_boundary_view_turns_immediately_without_extra_confirm(self):
        e = self._make_engine(edges={"down": 0.0, "up": 638.0}, position=[0.0, 0.0])
        top_ref = NS(camp=True, scene_key="taupe_hollow", tag="TOP_EDGE")
        bot_view = NS(camp=True, scene_key="taupe_hollow", tag="BOT_EDGE")
        arrived_top = NS(camp=True, scene_key="taupe_hollow", tag="TOP_EDGE")
        e.boundary_views[("taupe_hollow", "up")] = top_ref

        def fake_motion(a, b, direction):
            if getattr(a, "tag", None) == getattr(b, "tag", None):
                return "NO_MOVEMENT_CONFIRMED"
            e.vision.last_shift = (0.0, 636.0)
            return "MOVED"

        e.vision = NS(
            ground=lambda *a: True,
            drag=lambda v, d, n: ((1900, 1400), (1900, 900)),
            motion=fake_motion,
            last_shift=(0.0, 636.0),
        )
        e._capture = lambda: ("after-frame", arrived_top)

        msg = e._move(bot_view, "before-frame", bot_view, e.run, e.cp, "patrol:lap-1-up", "up")
        self.assertIn("畫面符合已紀錄邊界，立即換邊", msg)
        self.assertEqual(len(e.run["direction_stages"]), 1)
        self.assertEqual(e.run["direction_stages"][0]["direction"], "up")
        self.assertEqual(e.run["direction_stages"][0]["boundary_basis"], "arrived_at_recorded_boundary")
        # 僅執行 1 次拖曳即完成換邊，不重複確認 2～3 次
        self.assertEqual(e.io.swipe.call_count, 1)

    def test_absorbed_reverse_drag_at_top_edge_never_turns_or_counts_lap(self):
        e = self._make_engine(edges={"down": 0.0, "up": 638.0}, position=[0.0, 638.0])
        e.run["direction_stages"] = [dict(lap=1, direction="up")]
        top_view = NS(camp=True, scene_key="taupe_hollow", tag="TOP_EDGE")
        bot_ref = NS(camp=True, scene_key="taupe_hollow", tag="BOT_EDGE")
        e.boundary_views[("taupe_hollow", "down")] = bot_ref

        def fake_motion(a, b, direction):
            return "NO_MOVEMENT_CONFIRMED" if getattr(a, "tag", None) == getattr(b, "tag", None) else "MOVED"

        e.vision = NS(
            ground=lambda *a: True,
            drag=lambda v, d, n: ((1900, 900), (1900, 1400)),
            motion=fake_motion,
        )
        e._capture = lambda: ("after-frame", top_view)

        msg = e._move(top_view, "before-frame", top_view, e.run, e.cp, "patrol:lap-1-down", "down")
        self.assertIn("不計圈", msg)
        self.assertEqual(e.run["completed_laps"], 0)

    def test_seek_down_turns_after_one_still_when_previous_step_moved(self):
        e = self._make_engine(edges={}, position=[0.0, -500.0], seek="down")
        e.cp["last_motion"] = "MOVED"
        bot_view = NS(camp=True, scene_key="taupe_hollow", tag="BOT_EDGE")
        e.vision = NS(
            ground=lambda *a: True,
            drag=lambda v, d, n: ((1900, 900), (1900, 1400)),
            motion=lambda *a: "NO_MOVEMENT_CONFIRMED",
        )
        e._capture = lambda: ("after-frame", bot_view)

        e._move(bot_view, "before-frame", bot_view, e.run, e.cp, "patrol:seek-down", "down")
        self.assertIsNone(e.cp["seek"])
        self.assertIn(("taupe_hollow", "down"), e.boundary_views)
        self.assertEqual(e.cp["vertical_calibration"]["down"]["gesture"], [[1900, 900], [1900, 1400]])


class VerticalPatrolTests(unittest.TestCase):
    def test_no_horizontal_probe_or_lap_zoom(self):
        self.assertFalse(hasattr(Engine, "_horizontal_coverage_check"))
        self.assertFalse(hasattr(Engine, "_lap_far_check"))
        for direction in ("left", "right"):
            engine = Engine.__new__(Engine)
            engine.io = Mock()
            with self.assertRaisesRegex(EngineBlocked, "垂直"):
                engine._move(None, None, None, {}, {}, "home:" + direction, direction)
            engine.io.swipe.assert_not_called()

    def test_native_swipe_proof_survives_invalidation_without_restoring_input(self):
        import numpy as np
        phone = sleep_cmd.Phone.__new__(sleep_cmd.Phone)
        phone.manual_wait = False
        phone.frames = [("old", None)]
        before = np.zeros((8, 12, 3), dtype=np.uint8)
        fresh = np.full_like(before, 123)
        phone.last_native = (1, before)
        def dispatch(*args):
            phone.last_capture_at = 32.5
            phone.last_native = (2, fresh)
            phone.frames.clear()
        phone._input = dispatch
        stamp, proof = phone.swipe("old", 900, 900, 900, 1150, 700)
        phone.last_native = (3, before)
        self.assertIs(proof, fresh)
        self.assertEqual(stamp, 32.5)
        self.assertEqual(phone.frames, [])

    def test_input_rejects_horizontal_diagonal_and_empty_but_allows_vertical(self):
        phone = sleep_cmd.Phone.__new__(sleep_cmd.Phone)
        phone._input = Mock()
        phone.manual_wait = True
        with self.assertRaisesRegex(sleep_cmd.guard.GuardError, "HUMAN_WAIT"):
            phone.swipe("frame", 900, 900, 900, 1150, 700)
        phone.manual_wait = False
        for end in ((1200, 900), (1200, 1150), (900, 900)):
            with self.assertRaisesRegex(sleep_cmd.guard.GuardError, "垂直"):
                phone.swipe("frame", 900, 900, *end, 700)
        phone._input.assert_not_called()
        phone.swipe("frame", 900, 900, 900, 1150, 700)
        phone._input.assert_called_once_with("frame", [(900, 900), (900, 1150)], 700)

    def test_bottom_seek_not_counted_four_laps_reject_fifth_and_preserve_partial(self):
        import json
        run = dict(completed_laps=0, direction_stages=[], lap_evidence=[])
        cp = dict(seek="down", position=[0, 0], first_boundary_evidence="e")
        Engine._advance(run, cp, "down", "start")
        self.assertEqual(run["direction_stages"], [])
        self.assertEqual(run["completed_laps"], 0)
        for lap in range(1, 5):
            self.assertEqual(Engine._stage(run, cp), (f"patrol:lap-{lap}-up", "up"))
            cp["position"][1] = 800
            Engine._advance(run, cp, "up", "top")
            run, cp = json.loads(json.dumps((run, cp)))  # persisted mid-lap
            self.assertEqual(Engine._stage(run, cp), (f"patrol:lap-{lap}-down", "down"))
            cp["position"][1] = 0
            Engine._advance(run, cp, "down", "bottom")
            self.assertEqual(run["completed_laps"], lap)
        self.assertEqual(len(run["lap_evidence"]), 4)
        self.assertEqual(len(run["direction_stages"]), 8)
        with self.assertRaises(EngineBlocked):
            Engine._advance(run, cp, "up", "fifth")

    def test_home_search_ignores_horizontal_goal(self):
        engine = Engine.__new__(Engine)
        engine._move = Mock()
        cp = dict(position=[0, 120], home_position=[980, 320], edges={})
        view = NS(home=False)
        engine._return_home(view, "frame", view, {}, cp)
        self.assertEqual(engine._move.call_args.args[-1], "up")
        self.assertEqual(engine._move.call_args.kwargs["distance"], 200)


if __name__ == "__main__":
    unittest.main()
