"""v33f. Cross-process optional page refresh, fake phone + memory only."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import test_sleep_loop as base
import sleep_loop as loop

START = "2026-12-14T00:28:43.893+08:00"
LATEST = "2026-12-14T00:31:04.824+08:00"
EARLY = "2026-12-14T01:01:04.823+08:00"
DUE = "2026-12-14T01:01:04.824+08:00"
KEY = "drop_reload_reserved_at"
REASON = "上一循環留下 4 個未確認回收的掉落物／12 處待複查"


class ReloadHistory(unittest.TestCase):
    def old(self, items, pending=None, sid="s"):
        return {"session_id":sid,"cmd_checkpoint":{"pokemon_reload_log":items,"pokemon_reload":pending}}

    def test_real_duplicate_timing_and_camera_recovery(self):
        s = {}
        runs = {"r":self.old([{"reason":REASON, "started_at":LATEST},
                            {"reason":REASON, "started_at":START},
                            {"reason":"預設鏡頭待核對", "started_at":"2026-12-14T00:33:27.034+08:00"}])}
        before = deepcopy(runs)
        self.assertFalse(loop.drop_reload_ready(s,runs,"s",EARLY))
        self.assertEqual(s[KEY],LATEST)
        self.assertTrue(loop.drop_reload_ready(s,{},"s",DUE))
        self.assertEqual(runs,before)

    def test_only_this_session_and_only_optional_refresh(self):
        self.assertTrue(loop.drop_reload_ready({},{
            "a":self.old([],{"reason":REASON,"at":LATEST},"different"),
            "b":self.old([],{"reason":REASON,"camera":True,"at":LATEST})},"s",EARLY))

    def test_legacy_pending_timezone_rollback_and_bad_time(self):
        for stamp in (None,"", "2026-12-14T00:31:04.824","bad", "2026-12-13T16:31:04.824+00:00"):
            with self.subTest(stamp=stamp):
                s = {}
                self.assertFalse(loop.drop_reload_ready(s,{"r":self.old([],{"reason":REASON,"at":stamp})},"s",EARLY))
                self.assertFalse(loop.drop_reload_ready(s,{},"s",START))
        self.assertFalse(loop.drop_reload_ready({KEY:"corrupt"},{},"s",DUE))


    def test_after_rollback_merge_newer_records(self):
        old = {"r":self.old([{"reason":REASON, "started_at":LATEST}])}
        for prior in (None, START):
            s = {KEY:prior}
            self.assertFalse(loop.drop_reload_ready(s,old,"s",EARLY))
            self.assertEqual(s[KEY],LATEST)
            self.assertTrue(loop.drop_reload_ready(s,{},"s",DUE))

    def test_malformed_old_log_does_not_raise_or_authorise(self):
        self.assertFalse(loop.drop_reload_ready({},{"r":self.old(42)},"s",EARLY))
        self.assertFalse(loop.drop_reload_ready({KEY:"9999-12-31T23:59:59-02:00"},{},"s",EARLY))


class ReloadStart(unittest.TestCase):
    def setUp(self):
        # Engine.start archives older fake cycles after three runs. Keep that
        # real archive write inside the isolated test as well.
        data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(loop.guard, "DATA", data))
        self.f = base.EngineTests("test_reject_stale_frame_never_consumes_allowance")
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.data["accounts"][self.f.engine.account] = {"identity_status":"VERIFIED"}
        self.f.data["devices"][self.f.engine.profile] = {"binding_status":"VERIFIED"}
        self.f.phone.pokemon_reload_enabled = True
        self.start(START)
        self.finish()

    def start(self, stamp):
        self.f.engine = self.f.make_engine()
        with patch.object(loop.guard,"now",return_value=stamp):
            self.f.engine.start()
        self.run = self.f.run_state()
        self.s = self.f.data["sessions"][self.run["session_id"]]
        self.cp = self.run["cmd_checkpoint"]
        self.assertEqual(self.f.phone.taps + self.f.phone.swipes,[])

    def finish(self):
        self.run.update(status="COMPLETED", completed_at=START)
        self.cp.pop("pokemon_reload",None)
        self.cp["tracks"] = [dict(id="b",kind="berry",label="lumberry",state="UNKNOWN",attempts=1,world=[0,0])]
        self.s.update(pending_cycle_run=None,last_run=self.run["run_id"])

    def test_just_before_deadline_and_exact_boundary_in_new_process(self):
        self.start(LATEST)
        self.assertEqual(self.cp["pokemon_reload"]["phase"],"OPEN")
        self.assertEqual(self.s[KEY],LATEST)
        self.finish()
        self.start(EARLY)
        self.assertNotIn("pokemon_reload",self.cp)
        self.finish()
        self.start(DUE)
        self.assertEqual(self.cp["pokemon_reload"]["at"], DUE)
        self.assertEqual(self.s[KEY],DUE)

    def test_resume_cannot_enqueue_before_first_direction_even_without_old_record(self):
        self.start(START)
        self.cp.pop("pokemon_reload")
        self.s.pop(KEY)
        cycle = self.run["run_id"]
        self.start(DUE)
        self.assertEqual(self.run["run_id"],cycle)
        self.assertNotIn("pokemon_reload",self.cp)

    def test_legacy_log_import_before_resume(self):
        self.start(START)
        self.cp.pop("pokemon_reload")
        self.s.pop(KEY)
        self.cp["pokemon_reload_log"] = [{"started_at":LATEST,"reason":REASON}]
        self.start(EARLY)
        self.assertNotIn("pokemon_reload",self.cp)
        self.assertEqual(self.s[KEY],LATEST)

    def test_transaction_takes_precedence(self):
        account = self.f.data["accounts"][self.s["target_account"]]
        account.update(active_bag_event_id="t",bag_events={"t":{"sale_phase":"RETURN"}})
        self.start(LATEST)
        self.assertNotIn("pokemon_reload",self.cp)
        self.assertIsNone(self.s[KEY])
        self.assertEqual(self.f.data["accounts"][self.s["target_account"]]["bag_events"],account["bag_events"])

    def test_orphan_transactions_and_visit(self):
        for row in ({"sale_submission_status":"SUBMITTED"},{"sale_submission_status":"SALE_UNCERTAIN"},
                    {"sale_intent_at":START},{"sale_budget_reserved":True}):
            self.assertTrue(loop.drop_reload_blocked({"bag_events":{"x":row}},{}))
            self.assertFalse(loop.drop_reload_blocked({"bag_events":{"x":dict(row,resolved_at=LATEST)}},{}))
        for schedule in ({"receipt":{"at":START}},{"result":"RETURN_PENDING"},{"result":"IN_PROGRESS"}):
            self.assertTrue(loop.drop_reload_blocked({},schedule))
        self.assertFalse(loop.drop_reload_blocked({},{"last_receipt":{"at":START}}))

    def test_disabled_and_empty_carried_drops_do_not_reserve(self):
        self.f.phone.pokemon_reload_enabled = False
        self.start(START)
        self.assertNotIn("pokemon_reload", self.cp)
        self.assertIsNone(self.s[KEY])
        self.finish()
        self.cp["tracks"] = []
        self.f.phone.pokemon_reload_enabled = True
        self.start(DUE)
        self.assertNotIn("pokemon_reload", self.cp)
        self.assertIsNone(self.s[KEY])
