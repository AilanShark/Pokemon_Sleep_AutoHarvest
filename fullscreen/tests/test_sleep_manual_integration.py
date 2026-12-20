"""Manual controller/engine regressions using memory state and zero device I/O."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from sleep_loop import Engine, EngineBlocked, HumanIntervention
from sleep_manual import ManualRecovery
from test_sleep_loop import FakePhone, FakeVision, scene
from test_sleep_manual import FakeClock


class ManualEngineIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.clock.now = 100.0
        self.data = {"sessions": {}, "runs": {},
                     "devices": {"poco-f6-usb": {"binding_status": "VERIFIED"}},
                     "accounts": {"test-account": {"identity_status": "VERIFIED"}}}
        self.phone, self.vision = FakePhone(), FakeVision()
        self.phone.controls = SimpleNamespace(poll=Mock())
        self.phone.wait = self.clock.wait
        self.phone.status = Mock()
        self.phone.record = Mock()
        self.phone.manual_wait = False
        self.phone.input_serial = 0
        self.phone.last_input_at = None
        self.vision.background_change = Mock(return_value={"kind": "STABLE"})
        self.events = SimpleNamespace(popup=lambda *args: None)
        self.engine = Engine(self.vision, self.phone, profile="poco-f6-usb", account="test-account", state_edit=self.edit,
                             state_read=lambda: deepcopy(self.data), events=self.events, clock=self.clock)
        self.engine.start()

    @contextmanager
    def edit(self):
        draft = deepcopy(self.data)
        yield draft
        self.data = draft

    @property
    def cycle(self):
        return self.data["runs"][self.engine.cycle_id]

    def recover(self):
        with patch("builtins.print"):
            ManualRecovery(self.engine, clock=self.clock).run("manual pan")

    def test_wait_resumes_same_cycle_without_refilling_attempts_or_social_clock(self):
        cycle = self.engine.cycle_id
        self.cycle.update(completed_laps=2, attempts={"patrol:lap-3-up": 5, "old-drop": 2})
        cp = self.cycle["cmd_checkpoint"]
        cp["tracks"] = [{"id": "old-drop", "kind": "berry", "attempts": 2, "state": "PRESENT"}]
        cp["pending_drops"] = [{"id": "pending", "kind": "ingredient", "attempts": 1, "state": "SEEN"}]
        account = self.data["accounts"]["test-account"]
        account.update(active_bag_event_id="sale", bag_events={"sale": {
            "sale_phase": "VERIFY", "sale_budget_reserved": True, "sale_quantity": 11,
            "sale_submission_status": "SUBMITTED"}})
        preserved_account = deepcopy(account)
        self.clock.wait(37)
        self.recover()
        self.assertEqual(self.engine.cycle_id, cycle)
        self.assertEqual(self.cycle["completed_laps"], 2)
        self.assertEqual(self.cycle["attempts"], {"patrol:lap-3-up": 5, "old-drop": 2})
        self.assertEqual(self.data["sessions"][self.engine.session_id]["trigger_count"], 1)
        self.assertEqual(self.data["accounts"]["test-account"], preserved_account)
        cp = self.cycle["cmd_checkpoint"]
        self.assertEqual(cp["tracks"][0]["attempts"], 2)
        self.assertEqual(cp["pending_drops"][0]["attempts"], 1)
        self.assertTrue(cp["tracks"][0]["unlocated"])
        self.assertEqual(self.engine.patrol_elapsed, 37)
        self.assertAlmostEqual(self.engine.patrol_since, 257.8)
        self.assertEqual(cp["manual_recovery"]["phase"], "RESUMED")
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_direct_engine_step_cannot_collect_during_manual_wait(self):
        self.engine.enter_manual_wait("manual")
        with self.assertRaisesRegex(EngineBlocked, "MANUAL_RECOVERY_ACTIVE"):
            self.engine.step()
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_stable_unknown_page_cannot_authorize_any_exit(self):
        self.cycle["attempts"] = {"spent": 2}
        # A stable, edge-rich screen is insufficient without a recognised page.
        yy, xx = np.indices((80, 60))
        self.phone.frame = np.repeat((((xx // 5 + yy // 5) % 2) * 255).astype(np.uint8)[..., None], 3, axis=2)
        self.vision.inspect = lambda frame: scene(camp=False)
        with self.assertRaisesRegex(EngineBlocked, "MANUAL_RECOVERY_UNKNOWN"):
            self.recover()
        self.assertTrue(self.phone.manual_wait)
        self.assertFalse(self.phone.taps or self.phone.swipes)
        self.assertEqual(self.cycle["attempts"], {"spent": 2})
        self.assertEqual(self.cycle["cmd_checkpoint"]["manual_recovery"]["phase"], "BLOCKED")

    def test_stale_sale_social_recovery_flags_do_not_hide_new_manual_pan(self):
        cp = self.cycle["cmd_checkpoint"]
        cp.update(screen_recovery={"page": "COOK"}, social_phase="RESULT")
        self.data["accounts"]["test-account"].update(active_bag_event_id="sale", bag_events={
            "sale": {"sale_phase": "VERIFY", "sale_budget_reserved": True}})
        self.vision.background_change.return_value = {"kind": "TRANSLATED"}
        with self.assertRaises(HumanIntervention):
            self.engine.step()
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_only_recent_unobserved_input_owns_a_transition(self):
        cp = self.cycle["cmd_checkpoint"]
        self.phone.input_serial = 1
        self.phone.last_input_at = time.monotonic()
        self.assertTrue(self.engine._expected_transition(cp, {}))
        self.engine.baseline_input_serial = 1
        self.assertFalse(self.engine._expected_transition(cp, {}))
        self.engine.baseline_input_serial = 0
        self.phone.last_input_at = time.monotonic() - 9
        self.assertFalse(self.engine._expected_transition(cp, {}))


if __name__ == "__main__":
    unittest.main()
