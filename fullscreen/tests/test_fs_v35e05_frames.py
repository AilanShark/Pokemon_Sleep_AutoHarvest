"""v35e-05 (AGENTS F.70 item 2, 2026-12-19) offline tests with real numpy frames.

12-19 01:20 to 03:10: every live page-return measurement raised
"ValueError: The truth value of an array ... is ambiguous" because the
source-frame check used "array in (None, frame)". request() swallowed it, so
no station stop was ever booked. The earlier tests used object() frames.
"""
from __future__ import annotations

import copy
import json
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import sleep_station_zoom as zoomfix  # noqa: E402

ENV = dict(scene="greengrass_isle", profile="mumu-0-fs", model="SM-A546E", version="3.10.0",
           native=[3840, 2400], virtual=[4666, 2916], work=[1866, 1166], rotation=90)
FITS = [dict(scale=1.1241, dx=-119.5, dy=-300.0, inliers=372), dict(scale=1.125, dx=-119.0, dy=-301.0, inliers=387)]
NOW = "2026-12-19T03:05:00.000+08:00"


def _frames():
    a = np.zeros((1166, 1866, 3), np.uint8)
    b = np.full((1166, 1866, 3), 7, np.uint8)
    return a, b


class MeasureWithArrays(unittest.TestCase):
    def setUp(self):
        self.frame_a, self.frame_b = _frames()
        self.first = NS(scene_key="greengrass_isle", image=self.frame_a, _source_frame=lambda: self.frame_a)
        self.view = NS(scene_key="greengrass_isle", image=self.frame_b, _source_frame=lambda: self.frame_b)
        self.native = np.full((2400, 3840, 3), 9, np.uint8)
        self.e = NS(camera=NS(base_environment=ENV), io=NS(profile={}, native_for=lambda f: self.native),
                    _collect_stationary=lambda a, b: True)

    def measure(self, frame=None):
        default = NS(path=NS(name="8786885acf84abc1.json"))
        default.measure = mock.Mock(side_effect=copy.deepcopy(FITS))
        with (mock.patch.object(zoomfix.field, "binding", return_value={"key": "local"}),
              mock.patch.object(zoomfix.field, "usable", return_value=True),
              mock.patch.object(zoomfix.camera, "environment", return_value=ENV),
              mock.patch.object(zoomfix, "_defaults", return_value=[default]),
              mock.patch.object(zoomfix, "_end_reference", return_value=None)):
            return zoomfix.measure(self.e, self.first, self.frame_b if frame is None else frame, self.view), default

    def test_live_numpy_frames_are_measured(self):
        fits, default = self.measure()
        self.assertEqual([(f["scale"], f["layout"]) for f in fits],
                         [(1.1241, "8786885acf84abc1.json"), (1.125, "8786885acf84abc1.json")])
        used = [c.args[0] for c in default.measure.call_args_list]
        self.assertIs(used[0], self.frame_a)      # the earlier frame's own work image
        self.assertIs(used[1], self.native)       # the native capture of this frame

    def test_the_old_membership_check_raises_on_arrays(self):
        with self.assertRaises(ValueError):
            _ = self.frame_a in (None, self.frame_b)

    def test_source_frame_identity_rules(self):
        self.first._source_frame = lambda: None             # the earlier frame is gone
        self.assertIsNone(self.measure()[0])
        self.first._source_frame = lambda: self.frame_b     # both views from one capture
        self.assertIsNone(self.measure()[0])
        self.first._source_frame = lambda: self.frame_a
        self.view._source_frame = lambda: self.frame_a      # view not from this frame
        self.assertIsNone(self.measure()[0])

    def test_stationarity_still_required(self):
        self.e._collect_stationary = lambda a, b: False
        self.assertIsNone(self.measure()[0])


class DeclineReasons(unittest.TestCase):
    def setUp(self):
        self.run = dict(run_id="run1", status="ACTIVE", completed_laps=2, trigger_count=607, attempts={},
                        session_id="s1")
        self.cp = dict(scene_key="greengrass_isle", camera_key="local.json",
                       station_route=dict(next=12, blocked=6, adjustments=0, recheck=0, camera="local.json",
                                          corrections=0, visits=[]))
        self.run["cmd_checkpoint"] = self.cp
        self.owner, self.session = {}, {}
        self.lines = []
        e = NS(cycle_id="run1", session_id="s1", camera=NS(path=NS(name="local.json")), zoom_pending=False,
               recent_view=None, _record_screen=self.lines.append)
        e.io = NS(pokemon_reload_enabled=True, adapter=NS(landscape=True), manual_wait=False, owns_input=True,
                  profile={}, evidence=lambda frame, label: "D:/runs/" + "a" * 64 + ".png", native_for=lambda f: None)
        e._state = lambda: (self.run, self.cp, self.owner)

        @contextmanager
        def update():
            yield self.run, self.cp, self.owner, self.session
        e._update = update
        e.read = lambda: {"sessions": {"s1": self.session}, "runs": {"run1": self.run}}
        self.e = e
        self.patches = [mock.patch.object(zoomfix.field, "safe_context", return_value=True),
                        mock.patch.object(zoomfix.guard, "now", return_value=NOW)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def reasons(self):
        return [json.loads(x.split(" ", 1)[1]) for x in self.lines if x.startswith("CAMERA_RECOVERY ")]

    def request(self, **measure):
        with mock.patch.object(zoomfix, "measure", **measure):
            return zoomfix.request(self.e, self.run, self.cp, "first", "frame", "view", "定點受阻")

    def test_each_decline_is_recorded_and_the_stop_goes_ahead(self):
        self.assertIsNone(self.request(return_value=None))
        self.assertIsNone(self.request(side_effect=ValueError("The truth value of an array is ambiguous")))
        with mock.patch.object(zoomfix.field, "safe_context", return_value=False):
            self.assertIsNone(self.request(return_value=copy.deepcopy(FITS)))
        self.session["station_zoom_return"] = [dict(at="2026-12-19T02:50:00.000+08:00")]
        self.assertIsNone(self.request(return_value=copy.deepcopy(FITS)))
        rows = self.reasons()
        self.assertEqual([r["why"] for r in rows], ["no_measurement", "error", "ineligible", "recent_page"])
        self.assertTrue(all(r["event"] == "定點停止未排入回營" and r["cause"] == "定點受阻" for r in rows))
        self.assertIn("ValueError", rows[1]["detail"])
        self.assertNotIn("pokemon_reload", self.cp)

    def test_a_log_failure_never_changes_the_result(self):
        self.e._record_screen = mock.Mock(side_effect=OSError("disk"))
        self.assertIsNone(self.request(return_value=None))
        self.assertNotIn("pokemon_reload", self.cp)

    def test_booking_still_works_and_writes_no_decline(self):
        note = self.request(return_value=copy.deepcopy(FITS))
        self.assertIn("寶可夢頁回營還原預設鏡頭", note)
        self.assertEqual(self.cp["pokemon_reload"]["station_zoom"], True)
        self.assertEqual([r["event"] for r in self.reasons()], ["定點受阻，主技能倍率持續，排入寶可夢頁回營"])


if __name__ == "__main__":
    unittest.main()
