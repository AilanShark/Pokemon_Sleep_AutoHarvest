"""v23b (user rule 2026-12-04, 07:05:34 live): a help tap that starts a main
skill must not end with a partial sweep. A sweep cut short by the skill
animation (8 of 16 points) is redone in full once the camp is stable; a skill
whose animation shows only after the sweep finished also owes one full redo;
an ordinary help balloon keeps the immediate two-row sweep."""
import sys
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools")]
import sleep_geometry as geo
import sleep_loop
from sleep_loop import Engine, FrameChanged, SKILL_RESWEEP_LIMIT
from sleep_events import EventStep


def grid():
    # Two rows of 8 points below a model whose bottom is native y 1486.
    rows = [geo.to_virtual((0, 1526))[1], geo.to_virtual((0, 1596))[1]]
    xs = [geo.to_virtual((2400 + 60 * i, 0))[0] for i in range(8)]
    return [(x, y) for y in rows for x in xs]


class FakeIO:
    def __init__(self, sent=16, interrupted=None):
        self._sent, self._interrupted = sent, interrupted
        self.adapter = NS(landscape=True)
        self.calls = []
        self.sweep_first_at = time.monotonic()
        self.last_input_at = time.monotonic()

    def sweep(self, frame, points, interval):
        self.calls.append(list(points))
        self.sweep_sent = points[:self._sent]
        self.sweep_interrupted = self._interrupted
        return min(self._sent, len(points))

    def wait(self, seconds):
        pass

    def evidence(self, frame, label):
        return "proof-" + label


def engine(io):
    e = Engine.__new__(Engine)
    state = {"run": {}, "cp": {}, "account": {}}

    @contextmanager
    def update():
        yield state["run"], state["cp"], state["account"], {}

    e._update = update
    e._state = lambda: (state["run"], state["cp"], state["account"])
    e.state = state
    e.io = io
    e.pending_sweep = None
    e.last_help_sweep = None
    e.skill_return = False
    e.skill_started = None
    e.recent_view = None
    e._model_grid = lambda view, label, body, pending, extra: (grid(), 32, (2300, 1000, 2900, geo.to_virtual((0, 1486))[1]))
    e._safe_sweep_points = staticmethod(lambda view, points: list(points))
    e._sweep_drops = staticmethod(lambda view, body: [])
    return e


def tap_pending(e, label="heracross"):
    e.pending_sweep = {"label": label, "point": [2600, 1500], "view": NS(camp=True, name="pre-tap"),
                       "at": time.monotonic(), "skill": False, "track": "t1", "owner_box": None}


VIEW = NS(camp=True, helpers=(), targets=(), observed_drops=())


class InterruptedSweep(unittest.TestCase):
    def test_skill_during_first_row_owes_a_full_redo(self):
        io = FakeIO(sent=8, interrupted="連點前營地或鏡頭已改變")
        e = engine(io)
        tap_pending(e)
        message = Engine._sweep(e, "f1", VIEW, "heracross", (2600, 1500), immediate=True)
        self.assertIn("8/16", message)
        self.assertIn("重新完整補發", message)
        self.assertIsNotNone(e.pending_sweep)                    # the obligation is kept
        self.assertTrue(e.pending_sweep["redo"])
        self.assertEqual(e.pending_sweep["partial_sent"], 8)
        self.assertEqual(e.pending_sweep["view"].name, "pre-tap")  # never the skill frame
        self.assertTrue(e.skill_return)                           # the camera move is the game's
        self.assertEqual(e.state["cp"]["sweeps"][-1]["result"], "INTERRUPTED")

    def test_redo_after_the_skill_sends_both_rows(self):
        io = FakeIO(sent=8, interrupted="畫面已變動")
        e = engine(io)
        tap_pending(e)
        Engine._sweep(e, "f1", VIEW, "heracross", (2600, 1500), immediate=True)
        # Skill over, camp stable: the redo plans the complete two rows again.
        io._sent, io._interrupted = 16, None
        e.skill_return = False
        e._collect_stationary = lambda a, b: True
        e._background_change = lambda a, b: {"kind": "TRANSLATED", "shift": (0, -30)}
        e._wait_for_sweep = lambda frame, reason: "wait:" + reason
        message = Engine._pending_sweep(e, VIEW, "f2", VIEW)
        self.assertIn("重新完整補發", message)
        self.assertEqual(len(io.calls[-1]), 16)
        self.assertIsNone(e.pending_sweep)
        self.assertEqual(e.state["cp"]["sweeps"][-1]["result"], "SENT")

    def test_real_scaled_camp_after_generic_help(self):
        from sleep_vision import Vision, read_image
        root = Path(__file__).resolve().parents[1]
        directory = root / "patrol_data/datasets/fullscreen_20261203/sweep_scale_0907"
        e = engine(FakeIO(sent=16))
        e.io.adapter = NS(landscape=True)
        e.vision = Vision(root)
        e.registrations = {}
        del e._model_grid, e._safe_sweep_points, e._sweep_drops
        a,b,c = [e.vision.inspect(read_image(directory / (name+".png"))) for name in ("before","after","settled")]
        tap_pending(e,"helper")
        target = next(t for t in a.targets if t.point == (3913,975))
        e.pending_sweep.update(view=a,point=target.point,owner_box=target.owner_box,skill=True)
        self.assertTrue(e._collect_stationary(b,c))
        body,box = e._scaled_sweep_projection(e.pending_sweep,b,c)
        self.assertTrue(3960 < body[0] < 4000 and 1190 < box[3] < 1240)
        self.assertIsNone(e._scaled_sweep_projection(e.pending_sweep,a,c))
        e._pending_sweep(b,"f2",c)
        self.assertGreaterEqual(len(e.io.calls[-1]),4)
        self.assertEqual(len({y for _,y in e.io.calls[-1]}),2)
        self.assertTrue(all(y > box[3] for _,y in e.io.calls[-1]))
        self.assertIsNone(e.pending_sweep)

    def test_uncertain_scale_does_not_authorize_taps(self):
        e = engine(FakeIO())
        tap_pending(e,"helper")
        e.io.adapter = NS(landscape=True)
        e.pending_sweep["owner_box"] = (2300,1050,2900,1780)
        e._collect_stationary = lambda a,b: True
        e._background_change = lambda a,b: dict(kind="SCALE_CHANGED",scale=1.04,inliers=8,patches=2)
        self.assertIn("待補發",e._pending_sweep(VIEW,"f",VIEW))
        self.assertFalse(e.io.calls)

    def test_redo_is_bounded(self):
        e = engine(FakeIO())
        tap_pending(e)
        source = dict(e.pending_sweep, redo_count=SKILL_RESWEEP_LIMIT)
        self.assertFalse(Engine._owe_skill_resweep(e, source, "again"))
        self.assertIsNone(e.pending_sweep)


class OrdinaryHelp(unittest.TestCase):
    def test_complete_sweep_without_a_skill_stays_immediate(self):
        io = FakeIO(sent=16)
        e = engine(io)
        tap_pending(e, label="helper")
        message = Engine._sweep(e, "f1", VIEW, "helper", (2600, 1500), immediate=True)
        self.assertIn("水平連點 16 點", message)
        self.assertIsNone(e.pending_sweep)
        self.assertFalse(e.skill_return)
        self.assertIsNotNone(e.last_help_sweep)                    # kept briefly for a late skill


class LateSkillAnimation(unittest.TestCase):
    def popup_engine(self, step):
        e = engine(FakeIO(sent=16))
        tap_pending(e)
        Engine._sweep(e, "f1", VIEW, "heracross", (2600, 1500), immediate=True)
        e.own_trigger = "BODY"
        e.events = NS(popup=lambda frame, trigger: step)
        e._verify_skill = lambda *a: None
        e._bounded_wait = lambda frame, key, reason: reason
        return e

    def test_skill_shown_after_the_sweep_owes_one_full_redo(self):
        e = self.popup_engine(EventStep("WAIT", reason="等待幫手技能過場結束並重認營地"))
        Engine._popup(e, "f1", "f2")
        self.assertTrue(e.skill_return)
        self.assertTrue(e.pending_sweep and e.pending_sweep["redo"])

    def test_other_waits_owe_nothing(self):
        e = self.popup_engine(EventStep("WAIT", reason="OCR 暫不可用"))
        Engine._popup(e, "f1", "f2")
        self.assertIsNone(e.pending_sweep)

    def test_old_sweep_is_not_redone(self):
        e = self.popup_engine(EventStep("WAIT", reason="等待幫手技能過場結束並重認營地"))
        e.last_help_sweep["at"] = time.monotonic() - 60
        Engine._popup(e, "f1", "f2")
        self.assertIsNone(e.pending_sweep)


class PhoneReportsInterruption(unittest.TestCase):
    def test_second_row_refused_after_first_row_sent(self):
        import sleep_cmd
        phone = sleep_cmd.Phone.__new__(sleep_cmd.Phone)
        frame = object()
        phone.frames = [(frame, None)]
        phone.owns_input = True
        phone.manual_wait = False
        phone.metrics = {"inputs": 0}
        phone.input_serial = 0
        phone.last_capture_at = time.monotonic()
        phone.rule_hash = "h"
        phone.sweep_ready_frame = frame
        phone.adapter = NS(to_native=geo.to_native, input_args=lambda: ["-d", "4"])
        phone.controls = NS(poll=lambda: None, wait=lambda s: None)
        phone.status = lambda *a, **k: None
        phone.check_safe_zone = lambda points: None
        phone.capture = lambda: object()
        calls = []

        def before_sweep(current, planned):
            calls.append(planned)
            if len(calls) == 2:
                raise FrameChanged("連點前營地或鏡頭已改變")
            return planned
        phone.before_sweep = before_sweep
        points = grid()
        with mock.patch.object(sleep_cmd, "validate_fresh", lambda *a: None), \
                mock.patch.object(sleep_cmd.guard, "adb", lambda *a, **k: ""), \
                mock.patch.object(sleep_cmd.guard, "owner_paths", lambda: []), \
                mock.patch.object(sleep_cmd.guard, "rules", lambda: {"sha256": "h"}):
            sent = sleep_cmd.Phone.sweep(phone, frame, points, 0.0)
        self.assertEqual(sent, 8)
        self.assertIn("改變", phone.sweep_interrupted)


if __name__ == "__main__":
    unittest.main()
