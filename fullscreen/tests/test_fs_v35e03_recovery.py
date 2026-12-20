"""v35e-03 (AGENTS F.70) offline tests. No ADB, no live session, no real state file.

1. A station stop under a skill-zoomed local view books only the existing
   verified 寶可夢 page return, never a coordinate, stop, lap or counter reset.
2. A station stage that used all 24 drags takes the existing bounded stage
   renewal instead of a same-cycle resume that must stop again.
3. Program-error waits are a fixed 30 s, manual-related ones stay 120 s, and the
   supervisor never stacks its wait on the child's own no-touch window.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import sleep_cmd  # noqa: E402
import sleep_loop  # noqa: E402
import sleep_rebound as rebound  # noqa: E402
import sleep_station_route as stations  # noqa: E402
import sleep_station_zoom as zoomfix  # noqa: E402
import sleep_supervisor as sup  # noqa: E402
from sleep_loop import EngineBlocked, blocked  # noqa: E402

NOW = "2026-12-18T18:00:00.000+08:00"
FITS = [dict(scale=1.0588, dx=-61.0, dy=-300.0, inliers=120),
        dict(scale=1.0591, dx=-60.0, dy=-301.0, inliers=118)]


def _route():
    return dict(next=4, blocked=6, adjustments=2, recheck=1, camera="local.json", corrections=0,
                visits=[], probe={"x": 1})


class StationZoomReturn(unittest.TestCase):
    def setUp(self):
        self.run = dict(run_id="run1", status="ACTIVE", completed_laps=1, trigger_count=600,
                        attempts={"patrol:seek-down": 23, "patrol:stop-2-up": 4})
        self.cp = dict(scene_key="greengrass_isle", camera_key="local.json", station_route=_route(),
                       unknown=2, still=1, last_start=[1, 2])
        self.run["cmd_checkpoint"] = self.cp   # the real journal shape
        self.owner = dict(bag_events={})
        self.session = dict()
        e = NS()
        e.cycle_id, e.session_id, e.token = "run1", "s1", "worker"
        e.io = NS(pokemon_reload_enabled=True, adapter=NS(landscape=True), manual_wait=False, owns_input=True,
                  profile={}, evidence=lambda frame, label: "D:/runs/" + "a" * 64 + ".png", native_for=lambda f: None)
        e.camera = NS(path=NS(name="local.json"))
        e._state = lambda: (self.run, self.cp, self.owner)

        @contextmanager
        def update():
            yield self.run, self.cp, self.owner, self.session
        e._update = update
        e.read = lambda: {"sessions": {"s1": self.session}, "runs": {"run1": self.run}}
        e._record_screen = mock.Mock()
        e.zoom_pending = True
        e.recent_view = object()
        self.e = e
        self.patches = [mock.patch.object(zoomfix.field, "safe_context", return_value=True),
                        mock.patch.object(zoomfix.guard, "now", return_value=NOW)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def book(self):
        with mock.patch.object(zoomfix, "measure", return_value=copy.deepcopy(FITS)):
            return zoomfix.request(self.e, self.run, self.cp, "first", "frame", "view", "定點受阻")

    def test_books_only_the_existing_page_return_and_keeps_counters(self):
        attempts, laps = dict(self.run["attempts"]), self.run["completed_laps"]
        note = self.book()
        self.assertIn("寶可夢頁回營還原預設鏡頭", note)
        reload_ = self.cp["pokemon_reload"]
        self.assertEqual((reload_["phase"], reload_["camera"], reload_["station_zoom"]), ("OPEN", True, True))
        self.assertTrue(self.cp["zoom_required"])
        self.assertEqual(self.cp["camera_attempts"], 1)
        # F.28: a camp return never renews a stage budget or the lap count.
        self.assertEqual(self.run["attempts"], attempts)
        self.assertEqual(self.run["completed_laps"], laps)
        # As the protected resume: a fresh observation, old counters recorded.
        self.assertEqual((self.cp["station_route"]["blocked"], self.cp["station_route"]["adjustments"]), (0, 0))
        row = self.session["station_zoom_return"][-1]
        self.assertEqual(row["station"]["blocked"], 6)
        self.assertEqual(row["scale"], [1.0588, 1.0591])
        self.assertFalse(self.e.zoom_pending)
        self.assertIsNone(self.e.recent_view)

    def test_cooldown_also_counts_an_earlier_cycle_of_this_session(self):
        older = dict(run_id="run0", session_id="s1",
                     cmd_checkpoint=dict(pokemon_reload_log=[{"camp_at": "2026-12-18T17:50:00.000+08:00"}]))
        other = dict(run_id="runX", session_id="other",
                     cmd_checkpoint=dict(pokemon_reload_log=[{"camp_at": "2026-12-18T17:59:00.000+08:00"}]))
        self.run["session_id"] = "s1"
        self.e.read = lambda: {"sessions": {"s1": self.session},
                               "runs": {"run0": older, "runX": other, "run1": self.run}}
        self.assertIsNone(self.book())
        older["cmd_checkpoint"]["pokemon_reload_log"][0]["camp_at"] = "2026-12-18T17:00:00.000+08:00"
        self.assertIsNotNone(self.book())

    def test_open_lower_obstruction_episode_is_protected_not_dropped(self):
        self.cp["seek"] = "down"
        self.cp[rebound.EVENT] = dict(run="run1", stage=rebound.KEY, laps=1, required=True, history=[1],
                                      recoveries=2, failures=4, reversals=0, binds=1)
        self.assertTrue(rebound.due(self.run, self.cp))
        self.book()
        k = self.cp[rebound.EVENT]
        self.assertEqual((k["protected"], k["block"], k["history"]), (True, "station_zoom_return", [1]))
        self.assertFalse(rebound.due(self.run, self.cp))

    def test_existing_interlocks_refuse(self):
        cases = [
            (self.cp, "pokemon_reload", {"phase": "OPEN"}), (self.cp, "camera_attempts", 3),
            (self.cp, "pending_sweep", {"track": 1}), (self.cp, "zoom_required", True),
            (self.cp, "skill_zoom", {"state": "WAIT_PROTECTION"}), (self.cp, "seek_zoom", {"state": "RETURNED"}),
            (self.cp, "scene_key", "taupe_hollow"), (self.owner, "active_bag_event_id", "B-1"),
            (self.run, "status", "ABORTED"),
        ]
        for obj, key, value in cases:
            before = copy.deepcopy((self.run, self.cp, self.owner, self.session))
            old = obj.get(key)
            obj[key] = value
            self.assertIsNone(self.book(), key)
            obj.pop(key) if old is None else obj.__setitem__(key, old)
            self.assertEqual((self.run, self.cp, self.owner, self.session), before, key)
        self.e.io.manual_wait = True
        self.assertIsNone(self.book())
        self.e.io.manual_wait, self.e.io.pokemon_reload_enabled = False, False
        self.assertIsNone(self.book())

    def test_social_pause_stop_and_trades_win_through_safe_context(self):
        with mock.patch.object(zoomfix.field, "safe_context", return_value=False) as gate:
            self.assertIsNone(self.book())
        # The route's own unknown-motion counter is the only relaxed field.
        self.assertEqual(gate.call_args.args[2]["unknown"], 0)
        self.assertEqual(self.cp["unknown"], 2)

    def test_shared_30_minute_cooldown(self):
        recent = {"started_at": "2026-12-18T17:40:00.000+08:00", "camp_at": "2026-12-18T17:40:10.000+08:00"}
        self.cp["pokemon_reload_log"] = [recent]
        self.assertIsNone(self.book())
        recent["camp_at"] = "2026-12-18T17:29:59.000+08:00"
        self.assertIsNotNone(self.book())
        self.cp.pop("pokemon_reload")
        self.cp.pop("zoom_required")
        self.cp["camera_attempts"] = 0
        self.assertIsNone(self.book(), "own visit 0 s ago")
        self.session["station_zoom_return"] = [dict(at="2026-12-18T17:20:00.000+08:00")]
        self.session["skill_zoom_visit"] = dict(state="RESERVED", at="2026-12-18T15:00:00.000+08:00")
        self.assertIsNone(self.book(), "unsettled skill visit")
        self.session["skill_zoom_visit"] = dict(state="VERIFIED", at="2026-12-18T17:45:00.000+08:00")
        self.assertIsNone(self.book(), "skill visit 15 min ago")
        self.session["skill_zoom_visit"]["at"] = "2026-12-18T17:00:00.000+08:00"
        self.assertIsNotNone(self.book())

    def test_no_measurement_keeps_the_original_stop(self):
        with mock.patch.object(zoomfix, "measure", return_value=None):
            self.assertIsNone(zoomfix.request(self.e, self.run, self.cp, "a", "f", "v", "定點受阻"))
        self.assertNotIn("pokemon_reload", self.cp)


class Measure(unittest.TestCase):
    def setUp(self):
        self.env = dict(scene="greengrass_isle", profile="mumu", version="3.10.0")
        frame_a, frame_b = object(), object()
        self.first = NS(scene_key="greengrass_isle", image="A", _source_frame=lambda: frame_a)
        self.view = NS(scene_key="greengrass_isle", image="B", _source_frame=lambda: frame_b)
        self.frame = frame_b
        self.e = NS(camera=NS(base_environment=self.env), io=NS(profile={}, native_for=lambda f: "NB"),
                    _collect_stationary=lambda a, b: True)

    def run_measure(self, fits, *, binding=True, stationary=True):
        default = mock.Mock(env=self.env, reference=object(), target=False)
        default.measure.side_effect = list(fits)
        self.e._collect_stationary = lambda a, b: stationary
        with (mock.patch.object(zoomfix.field, "binding", return_value={"key": "local"} if binding else None),
              mock.patch.object(zoomfix.field, "usable", return_value=True),
              mock.patch.object(zoomfix.camera, "environment", return_value=self.env),
              mock.patch.object(zoomfix.camera, "Camera", return_value=default)):
            vars(self.e).pop("_station_zoom_defaults", None)   # v35e-04: per-environment layout cache
            return zoomfix.measure(self.e, self.first, self.frame, self.view), default

    def test_consistent_skill_zoom_on_two_frames(self):
        fits, default = self.run_measure(copy.deepcopy(FITS))
        self.assertEqual([f["scale"] for f in fits], [1.0588, 1.0591])
        self.assertEqual([c.args[0] for c in default.measure.call_args_list], ["A", "NB"])

    def test_rejections(self):
        aligned = [dict(FITS[0], scale=1.01), dict(FITS[1], scale=1.01)]
        self.assertIsNone(self.run_measure(aligned)[0])
        self.assertIsNone(self.run_measure([FITS[0], dict(FITS[1], scale=1.08)])[0])   # inconsistent pair
        self.assertIsNone(self.run_measure([FITS[0], dict(FITS[1], inliers=12)])[0])
        self.assertIsNone(self.run_measure([dict(FITS[0], scale=0.94), dict(FITS[1], scale=0.94)])[0])
        self.assertIsNone(self.run_measure([FITS[0], None])[0])
        self.assertIsNone(self.run_measure(copy.deepcopy(FITS), binding=False)[0])      # default camera
        self.assertIsNone(self.run_measure(copy.deepcopy(FITS), stationary=False)[0])
        self.first._source_frame = lambda: None
        self.assertIsNone(self.run_measure(copy.deepcopy(FITS))[0])

    def end_pair(self, centre, ends):
        """centre: two default.measure results; ends: side -> two register results."""
        calls = []

        def register(ref, cur, **kw):
            calls.append((ref, cur, kw))
            return copy.deepcopy(ends[ref].pop(0))
        with (mock.patch.object(zoomfix, "_end_reference", side_effect=lambda e, d, side: side if side in ends else None),
              mock.patch.object(zoomfix.camera, "features", side_effect=lambda im, wide=False: ("F", im, wide)),
              mock.patch.object(zoomfix.camera, "register", side_effect=register)):
            return self.run_measure(centre)[0], calls

    def test_lower_end_reference_when_the_centre_shares_no_scenery(self):
        # 12-18 05:33: 1.125x at the lower edge, no fit against the centre image.
        far = [dict(scale=1.1248, dx=-120.0, dy=-300.0, inliers=381), dict(scale=1.125, dx=-120.0, dy=-299.0, inliers=413)]
        fits, calls = self.end_pair([None, None], {"down": far})
        self.assertEqual([(f["scale"], f["method"]) for f in fits], [(1.1248, "end-down"), (1.125, "end-down")])
        self.assertEqual([c[1] for c in calls], [("F", "A", True), ("F", "NB", True)])
        self.assertTrue(all(c[2] == dict(wide=True, green_camera=True) for c in calls))

    def test_never_mixes_two_references_or_accepts_the_default_pose(self):
        good = dict(scale=1.125, dx=-120.0, dy=-300.0, inliers=381)
        fits, _ = self.end_pair([good, None], {"down": [None, good]})
        self.assertIsNone(fits)
        fits, _ = self.end_pair([None, None], {"down": [dict(good, scale=1.004), dict(good, scale=1.003)]})
        self.assertIsNone(fits)
        fits, _ = self.end_pair([None, None], {"down": [good, dict(good, dy=-240.0)]})   # two positions
        self.assertIsNone(fits)
        fits, _ = self.end_pair([None, None], {"down": [None, None], "up": [good, dict(good, inliers=388)]})
        self.assertEqual([f["method"] for f in fits], ["end-up", "end-up"])

    def test_end_reference_is_hash_checked_and_bound_to_the_default_camera(self):
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            image = np.zeros((2400, 3840, 3), np.uint8)
            raw = cv2.imencode(".png", image)[1].tobytes()
            good = Path(tmp) / (hashlib.sha256(raw).hexdigest() + ".png")
            good.write_bytes(raw)
            bad = Path(tmp) / ("0" * 64 + ".png")
            bad.write_bytes(raw)
            default = NS(path=NS(name="default.json"),
                         data=dict(vertical=dict(down=dict(evidence=str(good), camera_key="default.json"),
                                                 up=dict(evidence=str(bad), camera_key="default.json"))))
            e = NS()
            with (mock.patch.object(zoomfix.guard, "run_image", side_effect=lambda v: Path(v)),
                  mock.patch.object(zoomfix.camera, "features", return_value="FEATURES") as features):
                self.assertEqual(zoomfix._end_reference(e, default, "down"), "FEATURES")
                self.assertEqual(zoomfix._end_reference(e, default, "down"), "FEATURES")
                self.assertEqual(features.call_count, 1)                       # cached
                self.assertIsNone(zoomfix._end_reference(e, default, "up"))     # name is not the digest
                default.data["vertical"]["down"]["camera_key"] = "local.json"
                self.assertIsNone(zoomfix._end_reference(e, default, "down"))   # another camera's end
            with mock.patch.object(zoomfix.guard, "run_image", return_value=None):
                default.data["vertical"]["down"]["camera_key"] = "default.json"
                self.assertIsNone(zoomfix._end_reference(NS(), default, "down"))


class StationRouteHooks(unittest.TestCase):
    def setUp(self):
        self.run = dict(run_id="run1", status="ACTIVE", completed_laps=1, trigger_count=600, attempts={})
        self.cp = dict(scene_key="greengrass_isle", camera_key="local.json", station_route=_route())
        frame = object()
        self.view = NS(scene_key="greengrass_isle", _source_frame=lambda: frame)
        self.frame = frame
        self.e = NS(io=NS(manual_wait=False, owns_input=True), pending_sweep=None,
                    _halt=mock.Mock(side_effect=EngineBlocked("halt")))
        self.patches = [mock.patch.object(stations, "_activate", side_effect=lambda e, r, c: (r, c)),
                        mock.patch.object(stations.field, "usable", return_value=True),
                        mock.patch.object(stations, "_binding", return_value=True),
                        mock.patch.object(stations, "reference", return_value=dict(camera="local.json", y={})),
                        mock.patch.object(stations, "_location", return_value=(0.0, [None, None, None]))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_blocked_station_books_the_return_instead_of_stopping(self):
        with mock.patch.object(stations, "_zoom_return", return_value="booked") as hook:
            self.assertEqual(stations.patrol(self.e, "first", self.frame, self.view, self.run, self.cp), "booked")
        self.assertEqual(hook.call_args.args[-1], "定點受阻")
        self.e._halt.assert_not_called()

    def test_blocked_station_still_stops_when_not_eligible(self):
        with mock.patch.object(stations, "_zoom_return", return_value=None):
            with self.assertRaises(EngineBlocked):
                stations.patrol(self.e, "first", self.frame, self.view, self.run, self.cp)
        self.assertIn("定點受阻", self.e._halt.call_args.args[1])
        self.assertEqual(self.e._halt.call_args.args[2], "resume")


class StationAttemptLimit(unittest.TestCase):
    def engine(self, note):
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e.io = NS(adapter=NS(landscape=True), native_for=lambda f: None)
        e.camera = NS(path=NS(name="local.json"))
        e._halt = mock.Mock(side_effect=lambda frame, reason, recovery=None: (_ for _ in ()).throw(
            blocked(reason, recovery)))
        e._state = lambda: (dict(home_searches=[]), {}, {})
        return e

    def move(self, e, key):
        run = dict(attempts={key: 24}, completed_laps=1)
        station = dict(plan=dict(direction="down"), camera="local.json", match={})
        return e._move("first", "frame", "view", run, {}, key, "down", station=station)

    def test_24_limit_takes_bounded_stage_renewal_not_resume(self):
        for key in ("patrol:stop-3-down", "patrol:probe-5-down"):
            e = self.engine(None)
            with mock.patch("sleep_station_zoom.request", return_value=None):
                with self.assertRaises(EngineBlocked) as caught:
                    self.move(e, key)
            self.assertEqual(caught.exception.recovery, "reset_cycle", key)
            self.assertTrue(str(caught.exception).startswith("BOUNDARY_UNCONFIRMED"))
            self.assertTrue(sleep_cmd.recovery_plan(
                caught.exception, sleep_cmd.AutoResume(), sleep_cmd.AutoResume(
                    limit=sleep_cmd.CYCLE_RESET_LIMIT, window=sleep_cmd.CYCLE_RESET_WINDOW_SECONDS,
                    codes=sleep_cmd.CYCLE_RESET_CODES)) == "reset_cycle")

    def test_24_limit_under_skill_zoom_books_the_page_return_first(self):
        e = self.engine(None)
        with mock.patch("sleep_station_zoom.request", return_value="booked"):
            self.assertEqual(self.move(e, "patrol:stop-3-down"), "booked")
        e._halt.assert_not_called()


class HostWaits(unittest.TestCase):
    """The CMD host picks 30 s for program errors and 120 s for manual-related stops."""

    def run_cmd(self, *steps):
        from contextlib import nullcontext
        import patrol_guard as guard
        engine = mock.Mock()
        engine.start.return_value = "循環 1，已完成 0/4 圈"
        engine.reset_pending_cycle.return_value = None
        engine.read.return_value = {"sessions": {}, "runs": {}}
        engine.step.side_effect = [*steps, sleep_cmd.Stopped()]
        phone = mock.Mock(metrics={})
        phone.exclusive.side_effect = lambda: nullcontext()
        controls = mock.Mock()
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        with (mock.patch.object(sleep_cmd, "Controls", return_value=controls),
              mock.patch.object(sleep_cmd, "Phone", return_value=phone),
              mock.patch.object(sleep_cmd, "verify_binding", return_value=(
                  {"game_version": {"name": "offline"}}, {"foreground": guard.PACKAGE},
                  {"spec_version": "offline", "sha256": "hash"})),
              mock.patch("sleep_vision.Vision"), mock.patch.object(sleep_loop, "Engine", return_value=engine),
              mock.patch("sleep_reconnect.ConnectionRecovery") as connection, mock.patch("sleep_manual.ManualRecovery"),
              mock.patch.object(sleep_cmd.sys, "stdin", stdin), mock.patch("builtins.print")):
            connection.return_value.recover.return_value = None
            with self.assertRaises(sleep_cmd.Stopped):
                sleep_cmd.run(NS(diagnose=False, cycles=None))
        return phone, controls

    def test_program_error_waits_are_fixed_30_and_never_escalate(self):
        phone, controls = self.run_cmd(
            blocked("LOAD_STAGE_TIMEOUT：x"), IndexError("odd frame"),
            blocked("BOUNDARY_UNCONFIRMED：定點 patrol:seek-down 已達 24 次，保留進度", "reset_cycle"))
        self.assertEqual([c.args[0] for c in controls.wait.call_args_list], [30.0] * 3)
        records = " ".join(c.args[0] for c in phone.record.call_args_list)
        self.assertEqual(records.count("停止觸控 30 秒"), 2)
        self.assertIn("已停止觸控；30 秒後重新核對", records)
        self.assertIn("60 分鐘內第 1/3 次", records)   # counts and windows unchanged
        self.assertIn("60 分鐘內第 2/3 次", records)

    def test_manual_related_auto_resume_keeps_fixed_120(self):
        phone, controls = self.run_cmd(blocked("MANUAL_RECOVERY_UNKNOWN：等待後仍無法辨識穩定畫面"))
        controls.wait.assert_called_once_with(120.0)
        self.assertEqual(sleep_cmd.recovery_wait("HUMAN_ACTIVE：x"), 120.0)
        self.assertEqual(sleep_cmd.recovery_wait("MANUAL_RECOVERY_LIMIT：x"), 120.0)
        for reason in ("STALE_FRAME：x", "LOAD_STAGE_TIMEOUT：x", "BOUNDARY_UNCONFIRMED：x", "UNKNOWN_SCREEN：x"):
            self.assertEqual(sleep_cmd.recovery_wait(reason), 30.0, reason)

    def test_constants(self):
        import sleep_manual
        self.assertEqual((sleep_manual.MANUAL_WAIT_SECONDS, sleep_manual.MAX_WAIT_WINDOWS), (120.0, 3))
        self.assertEqual((sleep_cmd.AUTO_RESUME_WAIT_SECONDS, sleep_cmd.PROGRAM_ERROR_WAIT_SECONDS), (120.0, 30.0))
        self.assertEqual((sleep_cmd.AUTO_RESUME_LIMIT, sleep_cmd.AUTO_RESUME_WINDOW_SECONDS), (3, 3600.0))
        self.assertEqual((sleep_cmd.CYCLE_RESET_LIMIT, sleep_cmd.CYCLE_RESET_WINDOW_SECONDS), (2, 3 * 3600.0))

    def test_durable_protection_spans(self):
        span = sleep_cmd.protection_span
        self.assertEqual(span(dict(kind="manual_wait", started=5., until=125.)), 120.0)
        self.assertIsNone(span(dict(kind="manual_wait", started=5., until=35.)))
        self.assertEqual(span(dict(kind="auto_wait", started=5., until=35.)), 30.0)
        self.assertEqual(span(dict(kind="auto_wait", started=5., until=125.)), 120.0)
        for bad in (dict(kind="auto_wait", started=5., until=34.9), dict(kind="auto_wait", started=5., until=65.),
                    dict(kind="other", started=5., until=35.), dict(kind="auto_wait", started="5", until=35.)):
            self.assertIsNone(span(bad), bad)

    def test_controls_wait_writes_a_30_s_auto_window_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "protected_wait.json"
            controls = sleep_cmd.Controls.__new__(sleep_cmd.Controls)
            controls.wait_path = path
            seen = []
            controls._wait_until = lambda until: seen.append(json.loads(path.read_text(encoding="utf-8")))
            with (mock.patch.object(sleep_cmd, "supervised", return_value=True),
                  mock.patch.dict(sleep_cmd.os.environ, {sleep_cmd.SUPERVISOR_ENV: "job"}),
                  mock.patch.object(sleep_cmd.HEARTBEAT, "set")):
                sleep_cmd.HEARTBEAT.state = "starting"
                controls.wait(30.0)
                controls.wait(120.0)
            self.assertEqual([(s["kind"], round(s["until"] - s["started"], 3)) for s in seen],
                             [("auto_wait", 30.0), ("manual_wait", 120.0)])
            self.assertFalse(path.exists())


USER_STOP = ({"state": "stopped", "reason": "USER_Q"}, 0)


class FakeChild:
    pids = iter(range(5000, 6000))

    def __init__(self, script, hb_path, job):
        self.pid = next(self.pids)
        self.script, self.hb_path, self.job = list(script), hb_path, job

    def poll(self):
        if not self.script:
            return 0
        hb, code = self.script.pop(0)
        if hb is not None:
            data = dict(hb, pid=self.pid, job=self.job, updated=hb.get("updated", sup.time.time()), code="testcode")
            Path(self.hb_path).write_text(json.dumps(data), encoding="utf-8")
        return code

    def wait(self, timeout=None):
        return self.poll()

    def kill(self):
        self.script = []


class SupervisorWaits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        (self.base / "state").mkdir()
        self.patches = [mock.patch.object(sup.guard, "DATA", self.base),
                        mock.patch.object(sup, "verify_snapshot"),
                        mock.patch.object(sup, "STATE_PATH", self.base / "supervisor.json"),
                        mock.patch.object(sup, "HEARTBEAT_PATH", self.base / "hb.json"),
                        mock.patch.object(sup, "POLL_SECONDS", 0.0)]
        for p in self.patches:
            p.start()
        self.t = [0.]
        self.launch_times = []

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def make(self, scripts):
        scripts = list(scripts)

        def popen(cmd, env):
            self.launch_times.append(self.t[0])
            return FakeChild(scripts.pop(0), sup.HEARTBEAT_PATH, env["PMS_SUPERVISOR_JOB"])

        log = mock.Mock()
        log.directory = self.base
        s = sup.Supervisor([], popen=popen, sleep=lambda _: self.t.__setitem__(0, self.t[0] + 1.),
                           processes=lambda exclude=(): [], killer=lambda pid: None, log=log, interactive=False,
                           snapshot=lambda job: (sup.CHILD, "testcode"), clock=lambda: self.t[0])
        s.wall = lambda: self.t[0]
        return s

    @staticmethod
    def request(reason):
        return [({"state": "reset_requested", "reason": reason}, None), (None, sleep_cmd.EXIT_RESET_REQUESTED)]

    def test_program_error_relaunch_waits_fixed_30_without_escalation(self):
        s = self.make([self.request("LOAD_STAGE_TIMEOUT：x"), self.request("UNEXPECTED_ERROR：y"),
                       [({"state": "running"}, None), (None, 1)], self.request("STALE_FRAME：z"), [USER_STOP]])
        self.assertEqual(s.run(), 0)
        self.assertEqual([r["wait_seconds"] for r in s.state["resets"]], [30.0] * 4)
        self.assertEqual([r["count"] for r in s.state["resets"]], [1, 2, 3, 4])     # counts kept
        self.assertEqual([r["kind"] for r in s.state["resets"]][2], "CRASH")

    def test_manual_related_request_keeps_120(self):
        s = self.make([self.request("MANUAL_RECOVERY_UNKNOWN：x"), [USER_STOP]])
        self.assertEqual(s.run(), 0)
        self.assertEqual(s.state["resets"][0]["wait_seconds"], 120.0)
        self.assertGreaterEqual(self.launch_times[1] - self.launch_times[0], 120.0)

    def test_safety_recheck_keeps_the_previous_backoff(self):
        safety = [({"state": "safety_stop", "reason": "OTHER_APP_FOREGROUND"}, None), (None, 2)]
        s = self.make([safety, safety, [USER_STOP]])
        self.assertEqual(s.run(), 0)
        self.assertEqual([r["wait_seconds"] for r in s.state["resets"]], [60.0, 120.0])

    def test_child_no_touch_window_is_not_stacked(self):
        protection = self.base / "state" / "protected_wait.json"
        protection.write_text(json.dumps(dict(kind="auto_wait", started=0., until=30., job="j", at=NOW)),
                              encoding="utf-8")
        script = [({"state": "auto_wait", "reason": "LOAD_STAGE_TIMEOUT：x"}, None),
                  (None, sleep_cmd.EXIT_RESET_REQUESTED)]
        s = self.make([[USER_STOP]])
        s.popen = None
        children = [script, [USER_STOP]]

        def popen(cmd, env):
            self.launch_times.append(self.t[0])
            return FakeChild(children.pop(0), sup.HEARTBEAT_PATH, env["PMS_SUPERVISOR_JOB"])
        s.popen = popen
        protection.unlink()
        # The first launch must not be refused by the window: write it after launch.
        original = s.watch

        def watch(child):
            protection.write_text(json.dumps(dict(kind="auto_wait", started=self.t[0], until=self.t[0] + 30.,
                                                  job="j", at=NOW)), encoding="utf-8")
            return original(child)
        s.watch = watch
        self.assertEqual(s.run(), 0)
        gap = self.launch_times[1] - self.launch_times[0]
        self.assertLess(gap, 45.0)               # one 30 s window, not 30 + 30
        self.assertGreaterEqual(gap, 30.0)

    def test_protection_span(self):
        span = sup.protection_span
        self.assertEqual(span(dict(kind="manual_wait", started=1., until=121.)), 120.0)
        self.assertIsNone(span(dict(kind="manual_wait", started=1., until=31.)))
        self.assertEqual(span(dict(kind="auto_wait", started=1., until=31.)), 30.0)
        self.assertIsNone(span(dict(kind="auto_wait", started=1., until=61.)))
        self.assertTrue(sup.manual_related("manual_wait", ""))
        self.assertTrue(sup.manual_related("reset_requested", "HUMAN_ACTIVE：x"))
        self.assertFalse(sup.manual_related("auto_wait", "BOUNDARY_UNCONFIRMED：x"))


if __name__ == "__main__":
    unittest.main()
