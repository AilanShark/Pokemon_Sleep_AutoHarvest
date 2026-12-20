"""Real file lock and serialization tests on a private state root. No ADB."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import patrol_guard as g
import sleep_active as active


class Journal(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.path=root/"runtime.json"
        stack.enter_context(patch.multiple(g,STATE=self.path,LOCKS=root/"locks"))
        stack.enter_context(patch.object(g,"now",return_value="2026-12-15T23:58:00+08:00"))
        stack.enter_context(patch.object(g,"adb",side_effect=AssertionError("No device")))
        self.j=active.ActiveJournal()
        self.base=dict(schema_version=1,revision=777,devices={"d":{}},
           accounts={"a":dict(bag_events={"b":dict(run_id="old",transactions=[{"journal":"RESERVED"}])},
                              social_schedule=dict(receipt="已領取"))},sessions={"s":dict(active_run="r")},
           runs={"old":dict(status="COMPLETED",history="露營🍇"*34000),"older":dict(status="ABORTED"),
                 "r":dict(status="ACTIVE",cmd_checkpoint={"sweeps":[]})},updated_at="a")
        g.atomic_json(self.path,self.base)
        self.initial=self.path.read_bytes()
        self.assertIsNotNone(active._split(self.initial,self.base,"r"))

    @staticmethod
    def changes(d):
        d["accounts"]["a"]["bag_events"]["b"]["transactions"][0]["journal"]="AUDIT"
        d["sessions"]["s"]["pause_reason"]="USER_P"
        d["runs"]["r"]["cmd_checkpoint"]["sweeps"].append({"x":9,"target_id":"測試"})
        d["accounts"]["a"]["social_schedule"]["receipt"]="已回營"
        d["devices"]["d"]["scope"] = [2304,1440]

    def test_byte_for_byte_against_authoritative_edit(self):
        with g.state_edit() as state:
            self.changes(state)
        expected=self.path.read_bytes()
        self.path.write_bytes(self.initial)
        with self.j.edit("r") as state:
            self.changes(state)
        self.assertEqual(expected,self.path.read_bytes())
        self.assertEqual(self.j.read("r")["revision"],778)
        self.assertEqual(self.j.hits,1)
        self.assertEqual(g.state_read()["runs"]["old"],self.base["runs"]["old"])

    def test_mutating_a_returned_record_never_poisons_next_read(self):
        first=self.j.read("r")
        self.changes(first)
        self.assertEqual(self.j.read("r")["accounts"],self.base["accounts"])
        with self.j.edit("r") as state:
            state["revision"]=6
        self.changes(state)
        self.assertEqual(self.j.read("r")["sessions"],self.base["sessions"])
        self.assertEqual(self.j.read("r")["revision"],778)

    def test_external_same_length_same_revision_change_recognized(self):
        self.j.read("r")
        changed=self.initial.replace(b"RESERVED",b"VERIFIED").replace(b'"ABORTED"',b'"abortED"')
        self.path.write_bytes(changed)
        with self.j.edit("r") as state:
            self.assertEqual(state["accounts"]["a"]["bag_events"]["b"]["transactions"][0]["journal"],"VERIFIED")
        self.assertIn(b'"abortED"',self.path.read_bytes())
        self.assertNotIn(b"RESERVED",self.path.read_bytes())

    def test_external_new_event_and_malformed_future_stop(self):
        self.j.read("r")
        with g.state_edit() as state:
            state["accounts"]["a"]["bag_events"]["new"]=dict(sale_phase="AUDIT",submitted=True)
        self.assertTrue(self.j.read("r")["accounts"]["a"]["bag_events"]["new"]["submitted"])
        for raw in (b'{"schema_version":2}',b'[]',b'{"runs":'):
            self.path.write_bytes(raw)
            with self.assertRaises((g.GuardError,ValueError)):
                with self.j.edit("r"):self.fail("corrupted state cannot yield")
            self.assertEqual(raw,self.path.read_bytes())

    def test_exception_between_reservation_and_commit_leaves_unmodified(self):
        with self.assertRaises(RuntimeError):
            with self.j.edit("r") as d:
                self.changes(d)
                raise RuntimeError()
        self.assertEqual(self.initial,self.path.read_bytes())

    def test_injected_fsync_or_replace_failure(self):
        for which in ("fsync","replace"):
            with patch.object(g.os,which,side_effect=OSError("private failure")),self.assertRaises(OSError):
                with self.j.edit("r") as d:self.changes(d)
            self.assertEqual(self.path.read_bytes(),self.initial)
            self.assertEqual(self.j.read("r")["accounts"],self.base["accounts"])
            self.assertFalse(list(self.path.parent.glob("*.tmp")))

    def test_a_new_cycle_or_pretty_printed_document_forces_full_read(self):
        with self.j.edit("r") as d:
            d["runs"]["r"]["status"]="COMPLETED"
        with g.state_edit() as d:
            d["runs"]["new"]=dict(status="ACTIVE")
        self.assertIn("new",self.j.read("r")["runs"])
        self.assertIsNone(self.j.parts)
        self.j.read("new")
        self.assertEqual(self.j.parts.run,"new")
        self.path.write_text(json.dumps(g.state_read(),indent=2),encoding="utf-8-sig")
        self.assertIn("older",self.j.read("new")["runs"])
        self.assertIsNone(self.j.parts)

    def test_nested_runs_key_after_edit_never_splices_the_wrong_scope(self):
        with self.j.edit("r") as d:
            d["accounts"]["a"]["runs"]={"x":1}
        self.assertEqual(g.state_read()["runs"],self.base["runs"])
        self.assertEqual(g.state_read()["accounts"]["a"]["runs"],{"x":1})
        self.assertIsNone(self.j.parts)

    def test_reject_replacing_run_set_and_retain_original(self):
        with self.assertRaises(g.GuardError):
            with self.j.edit("r") as d:
                d["runs"]["injected"]={}
        self.assertEqual(self.initial,self.path.read_bytes())

    def test_current_run_owner_and_lock_preserved(self):
        self.j.read("r")
        with g.file_lock(g.LOCKS/"state.lock"):
            with self.assertRaises(g.GuardError):
                with g.file_lock(g.LOCKS/"state.lock"):self.fail()
        with patch.object(g,"file_lock",side_effect=g.GuardError("LOCK_HELD")):
            with self.assertRaises(g.GuardError):self.j.read("r")
            with self.assertRaises(g.GuardError):
                with self.j.edit("r"):self.fail()
