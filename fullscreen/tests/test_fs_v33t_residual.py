"""Coverage for DEC-39, F.60 and the final residual accounting (ISS-74)."""
import contextlib, unittest,time,sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import sleep_loop as sl

def deny(*a,**k):
    raise AssertionError("no input or live state expected")

class Residual(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sl.guard,"adb",deny))
        self.clock=self.enterContext(patch.object(time,"monotonic",return_value=120.))
        self.p=dict(track="a4095bab",tap_ack="time",source="original",redo_count=1,partial_sent=15,
                    label="helper",view=object(),at=61.,needs_new_owner=True,skill=False,
                    completed_native=((14,11),(12,15)))
        self.owed=sl.Engine._sweep_record(self.p)
        self.cp={"pending_sweep":self.owed,"tracks":[],"pending_drops":[]}
        self.account={}
        self.io=NS(adapter=NS(landscape=True),manual_wait=False,sweep=deny)
        self.e=sl.Engine(NS(),self.io,state_edit=deny,state_read=deny,events=NS(),auto_zoom=False)
        self.e._update=self.update
        self.e.pending_sweep=self.p
        self.e._collect_stationary=Mock(return_value=True)
        self.e._rebind_sweep=Mock(return_value=None)
        self.e._sweep=Mock(side_effect=deny)
        self.e._halt=Mock(side_effect=RuntimeError("protected"))
        self.a,self.b=NS(camp=True),NS(camp=True)

    @contextlib.contextmanager
    def update(self):
        yield {},self.cp,self.account,{}

    def decision(self):
        return self.e._pending_sweep(self.a,"frame",self.b)

    def test_ordinary_missing_actor_yields_once_without_replay(self):
        self.assertIn("逐一檢查殘留",self.decision())
        self.e._rebind_sweep.assert_called_once()
        self.e._sweep.assert_not_called()
        self.assertIsNone(self.e.pending_sweep)
        self.assertNotIn("pending_sweep",self.cp)
        t,=self.cp["deferred_collection"]
        self.assertEqual(t["kind"],"sweep_residual")
        self.assertEqual(t["partial_sent"],15)
        self.assertFalse(any(k in t for k in ("view","point","completed_native","model_box")))
        self.assertFalse(self.e.skill_return)
        self.e._defer_sweep(self.cp,"duplicate")
        self.assertEqual(len(self.cp["deferred_collection"]),1)

    def test_confirmed_skill_keeps_the_original_protection(self):
        self.p["skill"]=True
        self.assertIn("待補發",self.decision())
        self.assertIs(self.e.pending_sweep,self.p)
        self.assertNotIn("deferred_collection",self.cp)
        self.clock.return_value=151.1
        with self.assertRaisesRegex(RuntimeError,"protected"): self.decision()

    def test_still_unstable_does_not_yield_or_spend_retry(self):
        self.e._collect_stationary.return_value=False
        self.assertIn("尚未穩定",self.decision())
        self.e._rebind_sweep.assert_not_called()
        self.assertIs(self.e.pending_sweep,self.p)
        self.assertEqual(self.p["at"],61.)

    def test_deadline_cannot_be_extended(self):
        self.clock.return_value=151.001
        with self.assertRaisesRegex(RuntimeError,"protected"): self.decision()
        self.e._rebind_sweep.assert_not_called()
        self.assertNotIn("deferred_collection",self.cp)

    def test_other_tap_or_account_is_never_deferred(self):
        for change in (dict(tap_ack="different"),dict(track="other"),
                       dict(redo_count=0),dict(source="other")):
            with patch.dict(self.owed,change):
                self.decision()
                self.assertIs(self.cp["pending_sweep"],self.owed)
        self.account["active_bag_event_id"]="A-example"
        self.decision()
        self.assertIs(self.cp["pending_sweep"],self.owed)
        self.assertNotIn("deferred_collection",self.cp)

    def test_manual_unknown_delivery_and_full_bag_keep_obligation(self):
        for key in ("unverified_delivery","full_bag_failure"):
            with patch.dict(self.p,{key:True}):
                self.assertIn("待補發",self.decision())
        self.io.manual_wait=True
        self.decision()
        self.assertIs(self.e.pending_sweep,self.p)
        self.assertNotIn("deferred_collection",self.cp)

    def test_limit_records_latest_confirmed_delivery_not_penultimate(self):
        self.p.update(redo_count=2,partial_sent=7,skill=True)
        self.cp["pending_sweep"]=sl.Engine._sweep_record(self.p)
        self.cp["sweeps"]=[dict(track=self.p["track"],tap_ack="time",sent=n,planned=20,
              sent_per_row=[n,0],redo_count=i,result="INTERRUPTED",reason="row"+str(i))
              for i,n in enumerate([7,7,10])]
        self.assertFalse(self.e._owe_skill_resweep(self.p,"row2",sent=10))
        t,=self.cp["deferred_collection"]
        self.assertEqual(t["last_attempt"]["sent"],10)
        self.assertEqual(t["last_attempt"]["sent_per_row"],[10,0])
        self.assertEqual(t["partial_sent"],10)
        self.assertEqual(t["prior_partial_sent"],7)
        self.assertEqual(t["redo_reason"],"row2")
        self.assertNotIn("pending_sweep",self.cp)

    def test_previous_attempt_cannot_supply_last_attempt(self):
        self.cp["sweeps"]=[dict(track=self.p["track"],tap_ack="time",sent=7,planned=20,
                                  redo_count=0,result="INTERRUPTED")]
        self.decision()
        t,=self.cp["deferred_collection"]
        self.assertNotIn("last_attempt",t)
        self.assertEqual(t["partial_sent"],15)
