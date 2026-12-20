"""State-only supervisor replay. No process launch, ADB, real markers or real clocks."""
from pathlib import Path
import sys,json,unittest,tempfile
from unittest.mock import Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import sleep_supervisor as sv


class CooldownCheckpoints(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/'supervisor.json'
        self.path.write_text('{"status":"exited","launches":2}',encoding="utf8")
        patcher=patch.object(sv,"STATE_PATH",self.path)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tick=0.
        self.states=[]
        self.tried=[]
        c=self.c=sv.Supervisor.__new__(sv.Supervisor)
        c.clock=lambda:self.tick
        c.initialized=True
        c.dirty=False
        c.pin=None
        c.last_save=0
        c.state={"status":"exited","launches":2}
        c.stop_requested=lambda:False
        c.held=lambda:False
        c.protection_left=lambda:0
        c.event=Mock()
        c.diagnostic=Mock()
        c.sleep=self.advance
        self.fail_count=1

    def advance(self,seconds):
        self.states.append((self.tick,json.loads(self.path.read_bytes())['status']))
        self.tick+=seconds
        if self.tick>125:
            raise AssertionError("Test clock overrun")

    def run_wait(self,seconds=15):
        replace=sv.os.replace
        def simulate(src,dst):
            self.assertEqual(dst,self.path)
            self.tried.append((self.tick,json.loads(src.read_bytes())["status"]))
            if len(self.tried)<=self.fail_count:
                raise PermissionError("injected state replacement failure")
            return replace(src,dst)
        with patch.object(sv.os,"replace",side_effect=simulate):
            return self.c.wait_before_reset(seconds)

    def test_second_cooldown_is_repersisted_within_original_delay(self):
        self.assertTrue(self.run_wait())
        self.assertEqual(self.tick,15)
        self.assertEqual(self.states[0],(0,"exited"))
        self.assertEqual(self.states[1],(1,"cooldown"))
        self.assertEqual(self.tried,[(0,"cooldown"),(1,"cooldown")])
        self.assertFalse(self.c.dirty)
        self.c.event.assert_called_once()
        self.c.diagnostic.assert_called_once()

    def test_stop_beats_any_retry(self):
        self.c.stop_requested=lambda:self.tick>=1
        self.assertFalse(self.run_wait())
        self.assertEqual(self.tick,1)
        self.assertEqual(self.tried,[(0,"cooldown")])

    def test_new_pause_takes_precedence_and_remains_held_beyond_deadline(self):
        self.c.held=lambda:self.tick>=1
        self.c.stop_requested=lambda:self.tick>=18
        self.fail_count=2
        self.assertFalse(self.run_wait())
        self.assertEqual(self.tried,[(0,"cooldown"),(1,"user_paused"),(2,"user_paused")])
        self.assertEqual(self.states[-1],(17,"user_paused"))
        self.assertEqual(self.c.event.call_count,2)

    def test_transient_failure_never_shortens_protection(self):
        self.c.protection_left=lambda:max(0,120-self.tick)
        self.assertTrue(self.run_wait())
        self.assertEqual(self.tick,120)
        self.assertEqual(self.states[-1],(119,"protected_wait"))
        self.assertEqual(self.tried,[(0,"protected_wait"),(1,"protected_wait")])

    def test_persistent_failure_does_not_spin_or_hide_stop(self):
        self.fail_count=100
        self.c.stop_requested=lambda:self.tick>=6
        self.assertFalse(self.run_wait())
        self.assertEqual([t for t,_ in self.tried],list(range(6)))
        self.assertTrue(self.c.dirty)
        self.c.event.assert_called_once()

    def test_no_extra_writes_on_clean_wait(self):
        self.fail_count=0
        self.assertTrue(self.run_wait())
        self.assertEqual(self.tried,[(0,"cooldown")])
        self.assertEqual(self.tick,15)
