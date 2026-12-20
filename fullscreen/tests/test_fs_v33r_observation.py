"""No ADB. Reject before acting, save native images and timings without changing the verdict."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import hashlib,json,sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'tests')]
import test_fs_v33q_evidence as fixture
import test_fs_v33b_relocate as reloc
import sleep_loop as sl


class Evidence(unittest.TestCase):
    def setUp(self):
        self.case=fixture.RowEvidence("test_refresh_mid_row")
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.p=self.case.phone

    def test_elapsed_for_veto_and_success_never_grants_a_point(self):
        t=self.case
        self.assertEqual(self.p.sweep(t.frame,t.grid,.15),3)
        note=self.p.sweep_refusal
        self.assertEqual(note["phase"],"pre-row")
        self.assertEqual([v["sent"] for v in note["row_seconds"]],[3,0])
        self.assertEqual(note["row_seconds"],self.p.sweep_timing)
        self.assertNotIn("check_s",note["row_seconds"][1])
        self.assertTrue(all(value>=0 for row in note["row_seconds"] for value in row.values()))
        self.assertEqual(t.adb.call_count,3)
        self.assertEqual(self.p.capture.call_count,1)

    def test_elapsed_for_rejected_refresh(self):
        t=self.case
        self.assertEqual(self.p.sweep(t.frame,t.grid,1.8),2)
        row,=self.p.sweep_refusal["row_seconds"]
        self.assertEqual((row["sent"],row["refreshed"],t.adb.call_count),(2,1,2))
        self.assertGreaterEqual(row["before_refresh_s"],0.)
        self.assertNotIn("to_last_wait_s",row)

    def test_success_has_per_row_counts_without_extra_reads(self):
        t=self.case
        t.next=t.first.copy()
        self.assertEqual(self.p.sweep(t.frame,t.grid,.15),6)
        self.assertEqual([v["sent"] for v in self.p.sweep_timing],[3,3])
        self.assertIsNone(self.p.sweep_refusal)
        self.assertEqual((t.adb.call_count,self.p.capture.call_count),(6,1))

    def test_origin_failure_stays_rejected_and_both_raw_images_survive(self):
        r=reloc.Relocate("test_reversed_direction_and_uncertain_registration")
        r.setUp()
        self.addCleanup(r.doCleanups)
        r.offset.return_value=None
        p=self.p
        r.e.io=p
        del r.e._record_screen  # upstream fixture stubs out the method under test
        p.native_for=Mock(side_effect=lambda v:{"a":self.case.first,"b":self.case.next}.get(v)\
                          if isinstance(v,str) else None)
        p.record=Mock()
        self.assertEqual(r.step(),"recover")
        self.assertFalse(r.cp["edges"])
        self.assertNotIn("green_origin_proof",r.cp)
        msg=next(c.args[0] for c in p.record.call_args_list if c.args[0].startswith("ORIGIN_UNVERIFIED "))
        saved=json.loads(msg.split(" ",1)[1])
        self.assertTrue(saved["complete"])
        self.assertEqual(saved["side"],"down")
        for file,image in zip(saved["images"],[self.case.first,self.case.next],strict=True):
            raw=Path(file).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),Path(file).stem)
            import cv2
            self.assertTrue(np.array_equal(cv2.imdecode(np.frombuffer(raw,np.uint8),1),image))
        self.case.adb.assert_not_called()
        p.capture.assert_not_called()
        r.e._move.assert_not_called()

    def test_missing_original_is_not_substituted(self):
        e=sl.Engine.__new__(sl.Engine)
        e.io=self.p
        self.p.record=Mock()
        e._archive_pan_check("SHORT_VERTICAL_STEP",(self.case.frame,),stage="patrol:lap-1-down")
        data=json.loads(self.p.record.call_args.args[0].split(" ",1)[1])
        self.assertEqual(data["images"],[])
        self.assertFalse(data["complete"])
        self.assertTrue(data["error"])
        self.p.capture.assert_not_called()
        self.case.adb.assert_not_called()


if __name__=="__main__":
    unittest.main()
