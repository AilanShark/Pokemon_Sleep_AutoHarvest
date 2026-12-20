"""v33q rejected-row evidence. Offline screen pairs with a fake input sink."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import hashlib
import json
import sys
import tempfile
import unittest
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'), str(ROOT/'tests')]
import sleep_cmd as cmd
import sleep_loop
import sleep_geometry as geo
import test_fs_skill_sweep_redo as legacy


class RowEvidence(unittest.TestCase):
    def setUp(self):
        self.clock = 100.
        self.first = np.full((2400,3840,3), 45, np.uint8)
        self.next = np.full_like(self.first, 120)
        self.frame = cv2.resize(self.first,geo.VIRTUAL)
        p = self.phone = cmd.Phone.__new__(cmd.Phone)
        p.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        p.frames = deque([(self.frame, None)], maxlen=4)
        p.natives = deque([(id(self.frame), self.first)], maxlen=4)
        p.last_capture_at = self.clock
        p.sweep_ready_frame = self.frame
        p.metrics = {"inputs":0,"captures":1}
        p.profile = json.loads((ROOT/"patrol_data/config/devices.json").read_bytes())["profiles"]["mumu-0-fs"]
        p.input_serial = 22
        p.owns_input = True
        p.manual_wait = False
        p.rule_hash = "fixture"
        p.controls = SimpleNamespace(wait=self.wait, poll=lambda:None)
        p.status = Mock()
        p.before_sweep = lambda f,r:r
        p.adapter = SimpleNamespace(landscape=True,to_native=geo.to_native,input_args=lambda: [])
        p.capture = Mock(side_effect=self.capture)
        self.adb = self.enterContext(patch.object(cmd.guard, "adb", return_value=""))
        self.enterContext(patch.object(cmd.guard,"rules",return_value={"sha256":"fixture"}))
        self.enterContext(patch.object(cmd,"verify_snapshot"))
        self.enterContext(patch.object(cmd.guard,"owner_paths",return_value=[]))
        self.enterContext(patch.object(cmd.time,"monotonic",side_effect=lambda:self.clock))
        self.grid = [geo.to_virtual((x,y)) for y in (1080,1160) for x in (1260,1300,1340)]

    def wait(self,dt):
        self.clock += dt

    def capture(self):
        self.clock += .6
        p = self.phone
        pic = cv2.resize(self.next,geo.VIRTUAL)
        p.frames.append((pic,None))
        p.natives.append((id(pic),self.next))
        p.last_capture_at = self.clock
        p.metrics["captures"] += 1
        return pic

    def check_raw(self,note):
        self.assertTrue(note["complete"])
        self.assertEqual(2,len(note["images"]))
        for f,a in zip(note["images"],(self.first,self.next)):
            raw=(self.phone.directory/"screenshots"/f).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest()+".png",f)
            self.assertTrue(np.array_equal(cv2.imdecode(np.frombuffer(raw,np.uint8),1),a))
        written=(self.phone.directory/"summary.txt").read_text(encoding='utf8')
        self.assertEqual(json.loads(written.split("ROW_CHECK_REFUSED ")[1]),note)

    def test_exact_second_row_keeps_originals_and_sends_nothing_more(self):
        p=self.phone
        self.assertEqual(3,p.sweep(self.frame,self.grid,.15))
        self.assertIn("STALE_FRAME",p.sweep_interrupted)
        self.assertEqual((p.sweep_sent,self.adb.call_count,p.capture.call_count),(self.grid[:3],3,1))
        note=p.sweep_refusal
        self.assertEqual((note["phase"],note["row"],note["sent"],note["serial_before"],note["serial_after"]),
                         ("pre-row",2,3,22,25))
        self.assertEqual(note["fraction"],1.)
        self.assertGreater(note["checked_mono"],note["base_mono"])
        self.check_raw(note)

    def test_capture_png_survives_eviction_without_a_replacement_screenshot(self):
        p=self.phone
        raw=cv2.imencode(".png",self.first,[cv2.IMWRITE_PNG_COMPRESSION,2])[1].tobytes()
        p.frames[-1]=(self.frame,raw)
        origin=cmd._sweep_origin(p,self.frame)
        p.natives.clear()
        p.frames.clear()
        fresh=self.capture()
        cmd._row_refused(p,origin,self.frame,fresh,"pre-row",1,0,"veto")
        self.check_raw(p.sweep_refusal)
        self.assertEqual(hashlib.sha256(raw).hexdigest()+".png",p.sweep_refusal["images"][0])
        p.capture.assert_not_called()
        self.adb.assert_not_called()

    def test_first_precheck_refusal_is_still_an_exception(self):
        p=self.phone
        p.sweep_ready_frame=None
        with self.assertRaises(cmd.FrameChanged):p.sweep(self.frame,self.grid,.15)
        self.adb.assert_not_called()
        self.assertEqual((p.input_serial,p.sweep_refusal["sent"]),(22,0))
        self.check_raw(p.sweep_refusal)

    def test_refresh_mid_row(self):
        p=self.phone
        self.assertEqual(2,p.sweep(self.frame,self.grid,1.8))
        self.assertEqual("refresh",p.sweep_refusal["phase"])
        self.assertEqual((p.capture.call_count,self.adb.call_count),(1,2))
        self.check_raw(p.sweep_refusal)

    def test_missing_native_never_substitutes_enlarged_frame(self):
        p=self.phone
        p.natives.clear()
        self.assertEqual(3,p.sweep(self.frame,self.grid,.15))
        self.assertFalse(p.sweep_refusal["complete"])
        self.assertIn("missing_native",p.sweep_refusal["evidence_error"])
        self.assertEqual(p.sweep_refusal["images"],[])
        self.assertIn("STALE_FRAME",p.sweep_interrupted)

    def test_write_error_retains_veto_and_partial_count(self):
        p=self.phone
        with patch.object(p,"_put_capture",side_effect=PermissionError("fixture")):
            self.assertEqual(3,p.sweep(self.frame,self.grid,.15))
        self.assertEqual(p.sweep_refusal["evidence_error"],"PermissionError")
        self.assertFalse(p.sweep_refusal["complete"])
        self.assertEqual(3,self.adb.call_count)

    def test_deduplicated_equal_images_do_not_override_dynamic_veto(self):
        p=self.phone
        self.next[:]=self.first
        p.before_sweep=lambda fr,r:r if fr is self.frame else []
        self.assertEqual(3,p.sweep(self.frame,self.grid,.15))
        self.assertEqual("safety",p.sweep_refusal["phase"])
        self.assertEqual(len(set(p.sweep_refusal["images"])),1)
        self.assertEqual(p.sweep_refusal["fraction"],0.)
        self.check_raw(p.sweep_refusal)

    def test_no_evidence_io_on_success_or_previous_veto_inheritance(self):
        p=self.phone
        self.next[:]=self.first
        p.sweep_refusal={"old":True}
        self.assertEqual(6,p.sweep(self.frame,self.grid,.15))
        self.assertEqual((self.adb.call_count,p.capture.call_count),(6,1))
        self.assertIsNone(p.sweep_refusal)
        self.assertEqual(list(p.directory.iterdir()),[])

    def test_status_failure_preserves_exact_error_and_no_extra_request(self):
        p=self.phone
        err=cmd.guard.GuardError("PHONE_STATUS_FAILED: personal-token-sentinel")
        with patch.object(cmd.guard,"phone_status",side_effect=err) as query:
            with self.assertRaises(cmd.guard.GuardError) as e:cmd.Phone.status(p,require_hold=False)
        self.assertIs(e.exception,err)
        query.assert_called_once_with(require_hold=False)
        self.adb.assert_not_called()
        log=(p.directory/"summary.txt").read_text("utf8")
        self.assertNotIn("personal-token-sentinel",log)
        data=json.loads(log.split("STATUS_CHECK_REFUSED ")[1])
        self.assertEqual(data['failure'],"PHONE_STATUS_FAILED")
        self.assertGreaterEqual(data['end_counter_ns'],data['start_counter_ns'])

class Report(unittest.TestCase):
    def test_non_skill_rejection_uses_neutral_message_and_same_debt(self):
        io=legacy.FakeIO(sent=8, interrupted="STALE_FRAME")
        io.sweep_refusal={"sent":8,"serial_after":101,"images":["before","fresh"]}
        io.input_serial=101
        e=legacy.engine(io)
        legacy.tap_pending(e)
        e._sweep('initial',legacy.VIEW,'heracross',(2600,1500),immediate=True)
        self.assertEqual(io.sweep_refusal,e.state["cp"]["sweeps"][-1]["frame_check"])
        self.assertEqual(e.pending_sweep["redo_count"],1)
        e.skill_return=False
        e._collect_stationary=lambda a,b:True
        e._background_change=lambda a,b:{"kind":"STABLE"}
        io._sent,io._interrupted=16,None
        out=e._pending_sweep(legacy.VIEW,"fresh",legacy.VIEW)
        self.assertNotIn("主技能結束",out)
        self.assertIn("重新完整補發",out)
        self.assertIsNone(e.pending_sweep)
        self.assertNotIn("frame_check",e.state["cp"]["sweeps"][-1])

if __name__=="__main__":
    unittest.main()
