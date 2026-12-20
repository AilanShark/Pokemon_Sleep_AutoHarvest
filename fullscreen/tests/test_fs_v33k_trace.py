"""The visit trace records actual capture IDs. It cannot approve an input."""
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import nullcontext
import json, sys, unittest
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from sleep_loop import Engine
from sleep_events import EventStep

class DecisionTrace(unittest.TestCase):
    def setUp(self):
        self.e = Engine.__new__(Engine)
        self.e.social_watch = "visit"
        self.e.token = "controller"
        self.e.capture_number = 12
        self.left, self.right = object(),object()
        self.e.social_images = [("visit",11,self.left),("visit",12,self.right)]
        self.e.io = Mock()
        self.e.io.evidence.return_value = "same.png"

    def record(self):
        self.e._record_social_decision("visit",self.left,self.right,"same.png","REWARD_CONFIRMED")

    def test_same_pixels_are_linked_by_two_distinct_real_capture_ids(self):
        self.record()
        self.e.io.evidence.assert_called_once_with(self.left, "social-first-confirmed")
        text = self.e.io.record.call_args.args[0]
        data = json.loads(text.removeprefix("社群決策雙幀 "))
        self.assertEqual(data["observations"],[
            {"id":"controller-11","evidence":"same.png"},
            {"id":"controller-12","evidence":"same.png"}])
        self.e.io.tap.assert_not_called()

    def test_no_reconstructed_ids_when_ambiguous_reversed_missing_or_wrong_visit(self):
        a,b = self.e.social_images
        for pair in ([a], [b,a], [a,b,b], [("old",11,self.left),b],
                     [a,("visit",11,self.right)], [a,("visit",13,self.right)]):
            self.e.social_images=pair
            self.record()
        self.e.social_images = [a,b]
        self.e._record_social_decision("visit",self.left,self.left,"x","REWARD_CONFIRMED")
        self.e.io.evidence.assert_not_called()
        self.e.io.record.assert_not_called()

    def test_extra_observation_failure_cannot_undo_receipt_or_trigger_retry(self):
        e=self.e
        state={"social_slot":"slot"}
        cp={"social_phase":"RESULT","social_opened_at":"visit"}
        account={"social_schedule":{"attempts":1}}
        e._update=lambda:nullcontext((state,cp,account,None))
        e.events=NS(social=Mock(return_value=EventStep("CONFIRMED",next_phase="ACK", result="REWARD_CONFIRMED")))
        e.io.evidence.side_effect=["last.png", OSError("blocked")]
        v=NS(camp=False)
        e._social(self.left,v,self.right,v,state,cp)
        self.assertEqual(cp["social_phase"],"ACK")
        self.assertEqual(account["social_schedule"]["receipt"]["evidence"],"last.png")
        self.assertEqual(account["social_schedule"]["result"],"RETURN_PENDING")
        self.assertEqual(account["social_schedule"]["attempts"],1)
        self.assertFalse(cp.get("social_receipts"))
        self.assertIn("取證未完整",e.io.record.call_args.args[0])
        e.io.tap.assert_not_called()
        e.io.exit_page.assert_not_called()
