"""The supervisor display must agree with an actual completed manual recovery."""
from pathlib import Path
import sys, unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import sleep_cmd as cmd


class RecoveryDisplay(unittest.TestCase):
    def setUp(self):
        self.h=NS(state="manual_wait", set=Mock(), step=Mock())
        self.ctrl=NS(wait_path=NS(exists=Mock(return_value=False)),poll=Mock())
        self.phone=NS(controls=self.ctrl,manual_wait=False)
        self.e=NS(zoom_pending=False,own_transition_pending=False)
        self.enterContext(patch.object(cmd,"HEARTBEAT",self.h))

    def test_recovered_before_next_step_no_fake_progress(self):
        cmd._manual_recovered(self.e,self.phone)
        self.h.set.assert_called_once_with("running")
        self.h.step.assert_not_called()
        self.ctrl.poll.assert_called_once_with()

    def test_reentry_does_not_publish_ready(self):
        for name in ("own_transition_pending","zoom_pending"):
            with patch.object(self.e,name,True):
                self.h.set.reset_mock()
                cmd._manual_recovered(self.e,self.phone)
                self.assertEqual(self.h.set.call_args.args[0],"starting")

    def test_no_transition_while_protected_or_stopped(self):
        for state in ("user_paused","stopped","auto_wait","external_wait"):
            with patch.object(self.h,"state",state):
                cmd._manual_recovered(self.e,self.phone)
        with patch.object(self.phone,"manual_wait",True):
            cmd._manual_recovered(self.e,self.phone)
            self.assertTrue(self.phone.manual_wait)
        self.ctrl.wait_path.exists.return_value=True
        cmd._manual_recovered(self.e,self.phone)
        self.h.set.assert_not_called()
        self.ctrl.poll.assert_not_called()

    def test_user_pause_at_exact_resume_boundary_wins(self):
        for exc in (cmd.Paused,cmd.Stopped):
            self.ctrl.poll.side_effect=exc
            with self.assertRaises(exc):
                cmd._manual_recovered(self.e,self.phone)
        self.h.set.assert_not_called()
