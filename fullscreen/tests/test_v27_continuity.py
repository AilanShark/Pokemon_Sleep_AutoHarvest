from pathlib import Path
import sys, tempfile, unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import patrol_guard as guard
import sleep_reconnect as rc
import sleep_loop as loop
from sleep_events import EventStep

class Continuity(unittest.TestCase):
    def test_game_limits_survive_process_replacement(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(guard,'DATA',Path(tmp)), patch.object(guard,'owner_paths',return_value=[]), patch.object(rc.time,'time',return_value=10000) as wall:
            phone=Mock(owns_input=True,profile={'profile_id':'mumu-0-fs'})
            def reserve(kind):
                return rc.ConnectionRecovery(phone,Mock())._reserve(kind,2 if kind=='force' else 3)
            self.assertEqual([reserve('force') for _ in range(4)],[True,True,False,False])
            self.assertEqual([reserve('launch') for _ in range(4)],[True,True,True,False])
            wall.return_value+=3601
            self.assertTrue(reserve('launch'))
            with patch.object(guard,'atomic_json',side_effect=OSError('disk')):
                with self.assertRaisesRegex(guard.GuardError,'BUDGET_UNVERIFIED'):reserve('force')
            phone.owns_input=False
            with self.assertRaisesRegex(guard.GuardError,'LOCK_HELD'):reserve('launch')
    def test_google_page_waits_with_no_input(self):
        e=guard.GuardError("OTHER_APP_FOREGROUND: (focus=com.google.android.gms/.Account)")
        p=Mock(owns_input=True,frames=[])
        rec=rc.ConnectionRecovery(p,Mock(side_effect=e))
        rec._await_foreground_return=Mock(return_value=None)
        with patch.object(guard,'adb') as adb:
            self.assertIsNone(rec.recover(e))
            rec._await_foreground_return.assert_called_once()
            adb.assert_not_called()
    def test_unstable_menu_never_taps_or_changes_visit(self):
        for a in (EventStep('TAP',(1920,2061),'MENU',result='MENU_NOTICE'),
                  EventStep('TAP',(2216,2101),'RESULT'),EventStep('WAIT')):
            eng=loop.Engine.__new__(loop.Engine)
            eng.events=Mock()
            eng.io=Mock()
            eng.events.social.side_effect=[a,EventStep('TAP',(2216,2150),'RESULT','主選單的社群研究')]
            eng._bounded_wait=Mock(return_value='waiting')
            eng._update=Mock(side_effect=AssertionError('no state change'))
            view=SimpleNamespace(camp=False)
            cp={'social_phase':'MENU'}
            self.assertEqual(eng._social(1,view,2,view,{},cp),'waiting')
            self.assertEqual(cp,{'social_phase':'MENU'})
            eng.io.tap.assert_not_called()
            eng.io.exit_page.assert_not_called()
            self.assertIn('未送出',eng._bounded_wait.call_args.args[-1])
    def test_reentry_deadline_logs_both_frames(self):
        e=loop.Engine.__new__(loop.Engine)
        e.io=Mock(input_serial=0)
        e.start_recovery={'game_reentry':{'phase':'LOADING'}}
        e._capture=Mock(return_value=('last',SimpleNamespace(camp=True)))
        e._notice=Mock(return_value=None)
        e._interruptions=Mock(return_value='wait')
        with patch.object(loop.time,'monotonic',side_effect=[0,61]):
            with self.assertRaisesRegex(loop.EngineBlocked,'UNKNOWN_SCREEN'):
                e._recover_before_cycle('first',SimpleNamespace(camp=False))
        self.assertEqual([c.args[0] for c in e.io.evidence.call_args_list],['first','last'])
        self.assertIn('camp=False/True',str(e.io.record.call_args_list))
        self.assertIn('0.00s',str(e.io.record.call_args_list))

    def test_stage_recovery_archives_only_the_exhausted_budget(self):
        from contextlib import nullcontext
        e=loop.Engine.__new__(loop.Engine)
        e.io=Mock()
        run=dict(completed_laps=2,direction_stages=[{"lap":3,"direction":"up"}],
                 attempts={"patrol:lap-3-down":24,"patrol:lap-3-up":7})
        cp=dict(seek=None,stage_origin={"direction":"up"},zoom_realignments=6,edge_realignments=1)
        e._update=lambda:nullcontext((run,cp,{},{}))
        e.renew_blocked_stage("BOUNDARY_UNCONFIRMED：patrol:lap-3-down 已達 24 次拖曳")
        self.assertEqual(run["attempts"],{"patrol:lap-3-up":7})
        self.assertEqual(run["stage_recovery_history"][0]["attempts"],{"patrol:lap-3-down":24})
        self.assertEqual((run["completed_laps"],len(run["direction_stages"])),(2,1))
        self.assertEqual(cp["zoom_realignments"],6)
        e.renew_blocked_stage("BOUNDARY_UNCONFIRMED：同一方向技能縮放回營已達 6 次")
        self.assertNotIn("zoom_realignments",cp)
        self.assertEqual((cp["stage_origin"],cp["edge_realignments"]),({"direction":"up"},1))
