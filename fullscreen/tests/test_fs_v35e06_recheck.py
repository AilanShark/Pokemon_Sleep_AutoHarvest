"""v35e-06 (AGENTS F.70 item 2, 2026-12-19) offline tests.

12-19 04:22 to 04:47 (v35e05, 萌綠之島, camera 1.059 then 1.125 of the
default): the third "尚無可靠地形與水平中心" re-check set zoom_required, the
camera gate built a new local view, and the route reset its re-check count
for the new camera. The sixth re-check, where v35e-04 asked for the page
return, never came, so the route rebuilt local views without progress.
"""
from __future__ import annotations

import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import sleep_station_route as stations  # noqa: E402
from sleep_loop import EngineBlocked  # noqa: E402

CAUSE = "定點複核不足，尚無可靠地形與水平中心"


class ThirdRecheck(unittest.TestCase):
    def setUp(self):
        self.run = dict(run_id="run1", status="ACTIVE", completed_laps=2, trigger_count=610, attempts={})
        route = dict(next=12, blocked=0, adjustments=0, recheck=2, camera="local-a.json", corrections=0, visits=[])
        self.cp = dict(scene_key="greengrass_isle", camera_key="local-a.json", station_route=route)
        frame = object()
        self.view = NS(scene_key="greengrass_isle", _source_frame=lambda: frame)
        self.frame = frame
        self.model = dict(camera="local-a.json", y={})

        @contextmanager
        def update():
            yield self.run, self.cp, None, None
        self.e = NS(io=NS(manual_wait=False, owns_input=True), pending_sweep=None, recent_view=object(),
                    zoom_pending=False, _update=update, _halt=mock.Mock(side_effect=EngineBlocked("halt")),
                    _state=lambda: (self.run, self.cp, None))
        self.location = mock.Mock(return_value=None)
        self.patches = [mock.patch.object(stations, "_activate", side_effect=lambda e, r, c: (r, c)),
                        mock.patch.object(stations.field, "usable", return_value=True),
                        mock.patch.object(stations, "_binding", return_value=True),
                        mock.patch.object(stations, "reference", side_effect=lambda e, cp: dict(self.model)),
                        mock.patch.object(stations, "_location", self.location),
                        mock.patch.object(stations.recovery, "due", return_value=False)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def patrol(self):
        return stations.patrol(self.e, "first", self.frame, self.view, self.run, self.cp)

    def test_third_recheck_books_before_the_view_is_rebuilt(self):
        with mock.patch.object(stations, "_zoom_return", return_value="booked") as hook:
            self.assertEqual(self.patrol(), "booked")
        self.assertEqual(hook.call_args.args[-1], CAUSE)
        self.assertEqual(self.cp["station_route"]["recheck"], 2)     # nothing counted
        self.assertNotIn("zoom_required", self.cp)                    # no rebuild requested
        self.assertFalse(self.e.zoom_pending)
        self.e._halt.assert_not_called()

    def test_declined_third_recheck_rebuilds_exactly_as_before(self):
        with mock.patch.object(stations, "_zoom_return", return_value=None) as hook:
            note = self.patrol()
        hook.assert_called_once()
        self.assertIn("第 3 次重新取得營地雙幀", note)
        self.assertTrue(self.cp["zoom_required"])
        self.assertTrue(self.e.zoom_pending)
        self.assertIsNone(self.e.recent_view)
        self.e._halt.assert_not_called()

    def test_fourth_and_fifth_still_ask_and_the_sixth_still_stops(self):
        for count, expect in ((3, "第 4 次"), (4, "第 5 次")):
            self.cp["station_route"]["recheck"] = count
            with mock.patch.object(stations, "_zoom_return", return_value=None) as hook:
                self.assertIn(expect, self.patrol())
            hook.assert_called_once()
        self.cp["station_route"]["recheck"] = 5
        with mock.patch.object(stations, "_zoom_return", return_value=None):
            with self.assertRaises(EngineBlocked):
                self.patrol()
        self.assertEqual(self.e._halt.call_args.args[1:],
                         ("BOUNDARY_UNCONFIRMED：定點複核不足 尚無可靠地形與水平中心", "resume"))

    def test_the_live_loop_now_reaches_the_hook_every_rebuild(self):
        """Replay the 04:22 to 04:47 pattern: three re-checks, a new local view
        (count reset), three re-checks... The hook is asked once per view."""
        calls = []

        def hook(e, run, cp, first, frame, view, cause):
            calls.append((cp["station_route"]["camera"], cp["station_route"]["recheck"]))
            return None
        self.cp["station_route"]["recheck"] = 0
        with mock.patch.object(stations, "_zoom_return", side_effect=hook):
            for view_no, camera in enumerate(("local-a.json", "local-b.json", "local-c.json")):
                if view_no:
                    # The camera gate's rebuild, then one located step on the new view.
                    self.cp.pop("zoom_required", None)
                    self.e.zoom_pending = False
                    self.model = dict(camera=camera, y={})
                    with self.e._update() as (_, c, __, ___):
                        stations._route_camera(c["station_route"], c, camera)
                        c["station_route"]["recheck"] = 0
                for _ in range(3):
                    self.patrol()
        self.assertEqual(calls, [("local-a.json", 2), ("local-b.json", 2), ("local-c.json", 2)])
        self.e._halt.assert_not_called()

    def test_other_retry_paths_are_unchanged(self):
        with mock.patch.object(stations.field, "usable", return_value=False):
            with mock.patch.object(stations, "_zoom_return", return_value="booked") as hook:
                note = self.patrol()
        hook.assert_not_called()
        self.assertIn("區域或有效畫面不足", note)


if __name__ == "__main__":
    unittest.main()
