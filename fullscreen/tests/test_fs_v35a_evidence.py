"""Lossless screenshot pairs, stage continuity and zero delivery evidence."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np
import sleep_cmd as cmd
import sleep_evidence_png as png
import sleep_loop as sl
import sleep_vision as sv


class Evidence(unittest.TestCase):
    def test_lossless_and_exact_capture_only(self):
        ref=np.random.default_rng(27).integers(0,256,(130,208,3),dtype=np.uint8)
        orig=ref[::2,::2].copy()
        prepare=png.Prepared(ref,orig)
        self.assertIsNone(prepare.result(ref.copy(),orig))
        self.assertIsNone(prepare.result(ref,orig.copy()))
        self.assertEqual(prepare.result(ref,orig),(png.encode(ref,True),png.encode(orig)))
        ref[0,0,0]^=1
        self.assertIsNone(prepare.result(ref,orig))
        ref[0,0,0]^=1
        orig[0,0,2]^=1
        self.assertIsNone(prepare.result(ref,orig))
        self.assertEqual(png.pair(ref,orig),(png.encode(ref),png.encode(orig)))
        self.assertEqual(png.pair(ref,None),(png.encode(ref),None))

    def test_no_input_or_time_change_and_one_main_thread_commit_per_png(self):
        import threading
        ref=np.random.default_rng(23).integers(0,256,(100,160,3),dtype=np.uint8)
        raw=ref[::2,::2].copy()
        phone=cmd.Phone.__new__(cmd.Phone)
        phone.adapter=NS(landscape=True)
        phone.originals=[(ref,raw)]
        phone._swipe_evidence=png.Prepared(ref,raw)
        phone.frames=[]
        phone.last_capture_at=76.
        phone.input_serial=42
        writes=[]
        def save(data):
            writes.append((threading.get_ident(),data))
            return str(len(writes))
        phone._put_capture=save
        phone.record=Mock()
        self.assertEqual(phone.evidence(ref,"vertical-before-native"),"1")
        self.assertEqual(writes,[(threading.get_ident(),png.encode(ref,True)),
                                 (threading.get_ident(),png.encode(raw))])
        phone.record.assert_called_once()
        self.assertEqual(phone.input_serial,42)
        self.assertEqual(phone.last_capture_at,76.)
        self.assertEqual(phone.frames,[])
        self.assertFalse(hasattr(phone,"_swipe_evidence"))

    def test_share_features_only_across_exact_pixels_and_mask(self):
        vision=sv.Vision.__new__(sv.Vision)
        vision._inspection_key=None
        vision._view_owner=object()
        vision._last_top_overlay=False
        seed=np.zeros((sv.NATIVE[1],sv.NATIVE[0],3),np.uint8)
        a=np.zeros((sv.WORK[1],sv.WORK[0],3),np.uint8)
        def view():
            return sv.View(True,image=a.copy(),motion_mask=a[:,:,0].copy())
        with patch.object(vision,"_normalise_illumination",return_value=(seed,())), \
                patch.object(vision,"_inspect_frame",return_value=view()):
            v=vision.inspect(seed)
            self.assertIs(v.background_cache,vision._lighting_reference.background_cache)
            self.assertFalse(v.image.flags.writeable or v.motion_mask.flags.writeable)
        seed[0,0,0]=1
        with patch.object(vision,"_normalise_illumination",return_value=(seed,(.95,))), \
                patch.object(vision,"_inspect_frame",return_value=view()):
            v=vision.inspect(seed)
            self.assertIsNot(v.background_cache,vision._lighting_reference.background_cache)

    def test_zero_dispatch_on_verified_veto_is_not_completion(self):
        e=sl.Engine.__new__(sl.Engine)
        e.io=NS(input_serial=4,sweep_sent=[],sweep=Mock(side_effect=sl.FrameChanged("changed")))
        e.observations=Mock()
        e.vision_seconds=0.
        e.pending_sweep=dict(track="t",tap_ack="ack",source="before",label="helper",point=(1300,1000))
        e._sweep_drops=Mock(return_value=[])
        e._model_grid=Mock(return_value=([],0,None))
        e._row_plan=Mock(return_value=([(1400,1500),(1432,1500)],None))
        e.observations.start_rows.return_value=(NS(details=dict(source="v34",reason="unknown")),None)
        e._wait_for_sweep=Mock(return_value="pending")
        self.assertEqual(e._sweep(object(),NS(),"helper",(1300,1000)),"pending")
        self.assertEqual(e.io.input_serial,4)
        e.observations.rows_evidence.assert_called_once()
        args=e.observations.rows_evidence.call_args.args
        self.assertEqual(args[1]["outcome"],"NOT_SENT")
        self.assertIsNone(args[1]["device_dispatch"])
        self.assertEqual(args[5],[])
        self.assertEqual(e.pending_sweep["track"],"t")
        self.assertEqual(e.pending_sweep["tap_ack"],"ack")
        e.observations.rows_evidence.reset_mock()
        exc=sl.FrameChanged("uncertain")
        exc.input_not_sent=False
        e.io.sweep.side_effect=exc
        with self.assertRaises(sl.FrameChanged):
            e._sweep(object(),NS(),"helper",(1300,1000))
        e.observations.rows_evidence.assert_not_called()
