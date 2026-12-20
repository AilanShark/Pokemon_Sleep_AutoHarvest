"""v35e-04 (AGENTS F.70 item 2, 2026-12-19) offline tests. No ADB, no live state.

1. The page-return measurement uses the same verified 萌綠之島 layouts as the
   engine's camera gate: the hash-checked alternate layout first, then the base.
   12-19 01:20-01:37: only the base (12-14 00:46) was measured and no live pair
   ever fitted, so four station stops under a 1.059x local view booked nothing.
2. Both frames are always measured against one reference of one layout.
3. The sixth "尚無可靠地形與水平中心" re-check, which stops the route anyway,
   first tries the same page-return booking.
"""
from __future__ import annotations

import copy
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import patrol_guard as guard  # noqa: E402
import sleep_island as island  # noqa: E402
import sleep_station_route as stations  # noqa: E402
import sleep_station_zoom as zoomfix  # noqa: E402
from sleep_loop import EngineBlocked  # noqa: E402

ENV = dict(scene="greengrass_isle", profile="mumu-0-fs", model="SM-A546E", version="3.10.0",
           native=[3840, 2400], virtual=[4666, 2916], work=[1866, 1166], rotation=90)
CENTRE = "c" * 64
FITS = [dict(scale=1.0591, dx=0.0, dy=-960.0, inliers=72), dict(scale=1.0588, dx=1.0, dy=-960.0, inliers=80)]


def _cameras():
    alt = NS(path=NS(name="8786885acf84abc1.json"), reference=object(), target=False,
             data=dict(source="pokemon-return", sha256=CENTRE, checks=dict(pair_sha256=island.PAIR_SHA)))
    base = NS(path=NS(name="1ef23ffecee50e9f.json"), reference=object(), target=False, data={})
    info = dict(environment=dict(ENV, layout="greengrass-" + CENTRE[:16]), key="8786885acf84abc1.json",
                returns=[dict(sha256=CENTRE), dict(sha256="d" * 64)])
    return alt, base, info


class DefaultLayouts(unittest.TestCase):
    def defaults(self, alt, base, info, *, pair=None):
        made = []

        def factory(env):
            made.append(dict(env))
            return alt if "layout" in env else base
        pair = pair or dict(return_value=info)
        with (mock.patch.object(island, "_pair_info", **pair),
              mock.patch.object(zoomfix.camera, "Camera", side_effect=factory)):
            return zoomfix._defaults(NS(), ENV), made

    def test_verified_alternate_first_then_base(self):
        alt, base, info = _cameras()
        found, made = self.defaults(alt, base, info)
        self.assertEqual(found, [alt, base])
        self.assertEqual(made, [info["environment"], ENV])

    def test_unverified_alternate_is_never_used(self):
        for name, change in (("source", lambda a, i: a.data.update(source="live-observed")),
                             ("pair hash", lambda a, i: a.data["checks"].update(pair_sha256="0" * 64)),
                             ("centre hash", lambda a, i: a.data.update(sha256="e" * 64)),
                             ("key", lambda a, i: i.update(key="other.json")),
                             ("no reference", lambda a, i: setattr(a, "reference", None)),
                             ("target camera", lambda a, i: setattr(a, "target", True))):
            alt, base, info = _cameras()
            change(alt, info)
            self.assertEqual(self.defaults(alt, base, info)[0], [base], name)

    def test_layout_list_problems_fall_back_to_the_base_only(self):
        alt, base, info = _cameras()
        self.assertEqual(self.defaults(alt, base, info, pair=dict(return_value=None))[0], [base])
        self.assertEqual(self.defaults(alt, base, info,
                                       pair=dict(side_effect=guard.GuardError("RULES_CHANGED")))[0], [base])

    def test_base_without_reference_is_skipped_and_result_cached(self):
        alt, base, info = _cameras()
        base.reference = None
        e = NS()
        calls = []

        def factory(env):
            calls.append(env)
            return alt if "layout" in env else base
        with (mock.patch.object(island, "_pair_info", return_value=info),
              mock.patch.object(zoomfix.camera, "Camera", side_effect=factory)):
            self.assertEqual(zoomfix._defaults(e, ENV), [alt])
            self.assertEqual(zoomfix._defaults(e, dict(ENV)), [alt])
        self.assertEqual(len(calls), 2)   # one alternate + one base, then cached


class MeasureLayouts(unittest.TestCase):
    def setUp(self):
        frame_a, frame_b = object(), object()
        self.first = NS(scene_key="greengrass_isle", image="A", _source_frame=lambda: frame_a)
        self.view = NS(scene_key="greengrass_isle", image="B", _source_frame=lambda: frame_b)
        self.frame = frame_b
        self.e = NS(camera=NS(base_environment=ENV), io=NS(profile={}, native_for=lambda f: "NB"),
                    _collect_stationary=lambda a, b: True)

    def measure(self, alt_fits, base_fits):
        alt, base, _ = _cameras()
        alt.measure = mock.Mock(side_effect=list(alt_fits))
        base.measure = mock.Mock(side_effect=list(base_fits))
        with (mock.patch.object(zoomfix.field, "binding", return_value={"key": "local"}),
              mock.patch.object(zoomfix.field, "usable", return_value=True),
              mock.patch.object(zoomfix.camera, "environment", return_value=ENV),
              mock.patch.object(zoomfix, "_defaults", return_value=[alt, base]),
              mock.patch.object(zoomfix, "_end_reference", return_value=None)):
            return zoomfix.measure(self.e, self.first, self.frame, self.view), alt, base

    def test_live_case_alternate_fits_where_the_base_never_does(self):
        fits, alt, base = self.measure(copy.deepcopy(FITS), [])
        self.assertEqual([(f["scale"], f["layout"]) for f in fits],
                         [(1.0591, "8786885acf84abc1.json"), (1.0588, "8786885acf84abc1.json")])
        self.assertEqual([c.args[0] for c in alt.measure.call_args_list], ["A", "NB"])
        base.measure.assert_not_called()

    def test_base_layout_still_measured_when_the_alternate_misses(self):
        fits, alt, base = self.measure([None, None], copy.deepcopy(FITS))
        self.assertEqual({f["layout"] for f in fits}, {"1ef23ffecee50e9f.json"})

    def test_two_frames_never_mix_layouts(self):
        self.assertIsNone(self.measure([FITS[0], None], [None, FITS[1]])[0])
        self.assertIsNone(self.measure([None, None], [None, None])[0])
        aligned = [dict(f, scale=1.004) for f in FITS]
        self.assertIsNone(self.measure(aligned, copy.deepcopy(aligned))[0])   # default pose, no zoom


class RecheckStopHook(unittest.TestCase):
    def setUp(self):
        self.run = dict(run_id="run1", status="ACTIVE", completed_laps=2, trigger_count=607, attempts={})
        route = dict(next=12, blocked=0, adjustments=0, recheck=5, camera="local.json", corrections=0, visits=[])
        self.cp = dict(scene_key="greengrass_isle", camera_key="local.json", station_route=route)
        frame = object()
        self.view = NS(scene_key="greengrass_isle", _source_frame=lambda: frame)
        self.frame = frame

        @contextmanager
        def update():
            yield self.run, self.cp, None, None
        self.e = NS(io=NS(manual_wait=False, owns_input=True), pending_sweep=None, recent_view=object(),
                    zoom_pending=False, _update=update, _halt=mock.Mock(side_effect=EngineBlocked("halt")))
        self.patches = [mock.patch.object(stations, "_activate", side_effect=lambda e, r, c: (r, c)),
                        mock.patch.object(stations.field, "usable", return_value=True),
                        mock.patch.object(stations, "_binding", return_value=True),
                        mock.patch.object(stations, "reference", return_value=dict(camera="local.json", y={})),
                        mock.patch.object(stations, "_location", return_value=None),
                        mock.patch.object(stations.recovery, "due", return_value=False)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def patrol(self):
        return stations.patrol(self.e, "first", self.frame, self.view, self.run, self.cp)

    def test_sixth_recheck_books_the_return_instead_of_stopping(self):
        with mock.patch.object(stations, "_zoom_return", return_value="booked") as hook:
            self.assertEqual(self.patrol(), "booked")
        self.assertEqual(hook.call_args.args[-1], "定點複核不足，尚無可靠地形與水平中心")
        self.e._halt.assert_not_called()
        self.assertEqual(self.cp["station_route"]["recheck"], 5)

    def test_sixth_recheck_still_stops_when_not_eligible(self):
        with mock.patch.object(stations, "_zoom_return", return_value=None):
            with self.assertRaises(EngineBlocked):
                self.patrol()
        self.assertEqual(self.e._halt.call_args.args[1:], ("BOUNDARY_UNCONFIRMED：定點複核不足 尚無可靠地形與水平中心", "resume"))

    def test_earlier_rechecks_never_book(self):
        # v35e-06: the hook starts at the third re-check (recheck 2).
        self.cp["station_route"]["recheck"] = 1
        with mock.patch.object(stations, "_zoom_return", return_value="booked") as hook:
            note = self.patrol()
        hook.assert_not_called()
        self.assertIn("第 2 次重新取得營地雙幀", note)
        self.e._halt.assert_not_called()


if __name__ == "__main__":
    unittest.main()
