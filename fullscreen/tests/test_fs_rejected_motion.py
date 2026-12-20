from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from test_sleep_manual import FakeClock, FakeEngine
from sleep_manual import ManualRecovery
from sleep_loop import Engine, FrameChanged, HumanIntervention


class DriftAfterRejectedInput(TestCase):
    def setUp(self):
        e = self.e = Engine.__new__(Engine)
        self.cp = {}
        @contextmanager
        def update():
            yield {}, self.cp, {}, {}
        e._update = update
        e.io = NS(adapter=NS(landscape=True), input_serial=7, wait=lambda _: None)
        e.observation_baseline = ("baseline", NS(camp=True, y=0))
        e.baseline_input_serial = 7
        e.last_help_sweep = None
        e._background_change = lambda a,b: dict(kind="TRANSLATED" if abs(b.y-a.y)>5 else "STABLE",
                                              shift=(0,b.y-a.y),scale=1.0)

    def reject(self, y, *, sent=False, preflight=True):
        e = self.e
        def one():
            e._guard_patrol_pair("first", NS(camp=True,y=y-1), "second", NS(camp=True,y=y))
            if sent:
                e.io.input_serial += 1
            exc = FrameChanged("STALE_FRAME：最後畫面核對逾時")
            exc.camp_preflight = preflight
            raise exc
        e._step_once = one
        return e.step()

    def test_repeated_timeouts_keep_only_the_last_checked_camp(self):
        for y in (5,9,13,17,22,27,32):
            self.assertIn("未送出",self.reject(y))
            self.assertEqual(self.e.observation_baseline[1].y, y)
        self.assertEqual(self.cp["frame_changes"],7)
        self.assertEqual(self.e.io.input_serial,7)

    def test_manual_pan_after_drift_waits_120_seconds(self):
        self.reject(6)
        with self.assertRaises(HumanIntervention) as caught:
            self.reject(80)
        clock = FakeClock()
        host = FakeEngine(clock)
        with patch("builtins.print"):
            ManualRecovery(host,clock=clock).run(caught.exception)
        self.assertEqual(host.observations[0],(120.0,True))
        self.assertTrue(host.finished)

    def test_unknown_does_not_replace_reference(self):
        self.e._background_change = lambda a,b: dict(kind="UNKNOWN",shift=None,scale=None)
        self.reject(6)
        self.assertEqual(self.e.observation_baseline[0],"baseline")

    def test_unrelated_rejection_and_changed_input_do_not_rebase(self):
        self.reject(6,preflight=False)
        self.assertEqual(self.e.observation_baseline[0],"baseline")
        self.reject(7,sent=True)
        self.assertEqual(self.e.observation_baseline[0],"baseline")

    def test_sideways_pan_and_zoom_still_block(self):
        for kind,shift,scale in (("TRANSLATED",(18,1),1.),("SCALE_CHANGED",(0,1),1.09)):
            self.e._background_change=lambda a,b:dict(kind=kind,shift=shift,scale=scale)
            with self.assertRaises(HumanIntervention):
                self.reject(6)
