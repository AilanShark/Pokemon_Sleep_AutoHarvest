"""Natural update of a social research list. No device or account access."""
import contextlib
import hashlib
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np
import sleep_events as events
import sleep_vision as vision
import sleep_loop as sl

ROOT=Path(__file__).resolve().parents[1]
CAPTURES=['95ddc33ff252c9c18312081c3b4327e4835c6c9092efa151a76971c7ed72dd5b', '490a2a600f9612ffbeaa6eff71771ff561c7314947904298b6afd887fc978072', '4ad03765d2acccdb917a6a106f32a4740286b76bfc56d2ca24dafcb0688eda96', 'd3bd888dbe177dbfe16892873653ea38f9f9081dcf30dcaf72149ce637183fd4']


class Update(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames=[]
        for digest in CAPTURES:
            raw=(ROOT/"tests/v35"/(digest+".png")).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==digest
            cls.frames.append(vision.as_canvas(cv2.imdecode(np.frombuffer(raw,np.uint8),1)))
        cls.reader=events.EventReader()

    def setUp(self):
        self.run=dict(social_slot="2026-12-16T12:00:00+08:00",social_due=True,social_result=None)
        self.cp=dict(social_phase="RESULT",social_process="segment",intent=None,
                     social_opened_at="2026-12-16T12:50:21.343+08:00")
        self.schedule=dict(last_attempt_slot=self.run["social_slot"],attempts=3,
                           last_attempt_at="2026-12-16T12:50:15.131000+08:00",
                           pending_slot=self.run["social_slot"],result="IN_PROGRESS")
        self.owner=dict(social_schedule=self.schedule)
        e=self.e=sl.Engine.__new__(sl.Engine)
        e.token="segment"
        e.events=self.reader
        e.io=NS(adapter=NS(landscape=True),evidence=Mock(return_value="png"),
                exit_page=Mock(side_effect=self.deliver))
        e._bounded_wait=Mock(return_value="hold")
        e._state=lambda:(self.run,self.cp,self.owner)
        e._update=lambda:contextlib.nullcontext((*e._state(),None))
        self.third=self.frames[2]
        self.first=NS(camp=False)
        self.last=NS(camp=False)
        e.social_watch=None
        self.sends=0

    def deliver(self,frame,check,android_back):
        self.assertFalse(android_back)
        verified=check(self.third)
        self.assertEqual(verified.result,"SOCIAL_UPDATE_NOTICE")
        self.assertIn("social_update_close",self.cp)
        self.sends+=1

    def call(self):
        return self.e._social(self.frames[0],self.first,self.frames[1],self.last,self.run,self.cp)

    def test_triplet_only_once_and_same_visit(self):
        initial=self.schedule.copy()
        self.assertIn("通知 OK",self.call())
        self.assertEqual(self.sends,1)
        self.assertEqual(self.cp["social_phase"],"RESULT")
        self.assertEqual(self.call(),"hold")
        self.assertEqual(self.sends,1)
        self.assertEqual(initial,self.schedule)
        self.assertIsNone(self.run["social_result"])

    def test_cleanup_only_when_previous_opened(self):
        self.cp.update(social_phase="EXIT_PREVIOUS",social_cleanup=True)
        self.schedule.update(result="FAILED")
        self.assertIn("通知 OK",self.call())
        self.assertEqual(self.cp["social_phase"],"EXIT_PREVIOUS")
        self.assertEqual(self.schedule["attempts"],3)
        self.assertIsNone(self.run["social_result"])

    def test_missing_context(self):
        for d,k,v in ((self.cp,"social_process","other"),(self.cp,"social_opened_at",None),
                      (self.cp,"pending_sweep",{"track":"other"}),(self.owner,"active_bag_event_id","sale"),
                      (self.run,"social_result",{"result":"x"}),(self.schedule,"receipt",{"at":"now"}),
                      (self.schedule,"last_attempt_slot","another"),(self.schedule,"attempts",0)):
            with self.subTest(field=k),patch.dict(d,{k:v}):
                self.assertEqual(self.call(),"hold")
        self.e.io.exit_page.assert_not_called()

    def test_same_frame_or_changed_dialog(self):
        for stale in (self.frames[0],self.frames[1].view(),self.frames[3]):
            self.third=stale
            with patch.dict(self.cp,{}),self.assertRaises(sl.FrameChanged):
                self.call()
        self.assertEqual(self.sends,0)

    def test_no_second_attempt_when_delivery_unknown(self):
        self.e.io.exit_page.side_effect=TimeoutError()
        with self.assertRaises(TimeoutError):
            self.call()
        self.assertEqual(self.call(),"hold")
        self.assertEqual(self.e.io.exit_page.call_count,1)
        self.assertIsNone(self.run["social_result"])

    def test_confirmed_no_input_can_undo_reservation(self):
        exc=TimeoutError()
        exc.input_not_sent=True
        self.e.io.exit_page.side_effect=exc
        with self.assertRaises(TimeoutError):
            self.call()
        self.assertNotIn("social_update_close",self.cp)
        self.assertIsNone(self.cp["intent"])

    def test_unsupported_phase_and_risk(self):
        for phase in ("ACK","AFTER_FRIENDSHIP","CAMP","RETURN","START","MENU"):
            self.assertNotEqual(self.reader.social(self.frames[0],phase).result,"SOCIAL_UPDATE_NOTICE")
        img=self.frames[0]
        page=events.to_page(img)
        screen=events._Screen(page,self.reader.templates)
        box=screen.dialog()
        lines=self.reader.ocr(page)
        source=events.landscape_native(img)
        with patch.object(self.reader,"page_source",source,create=True):
            self.assertTrue(self.reader._social_update_notice(screen,box,lines))
            for s in ("領取","同意","鑽石","購買","OK","是否","確認分享"):
                label=events.TextLine(s,554,1180,120,35)
                self.assertFalse(self.reader._social_update_notice(screen,box,lines+[label]))
            for s in ("更新","社群研究已更新","即將重新讀取畫面"):
                self.assertFalse(self.reader._social_update_notice(screen,box,[l for l in lines if l.text!=s]))
        changed=source.copy()
        changed[100:215,1200:2000]=0
        with patch.object(self.reader,"page_source",changed,create=True):
            self.assertFalse(self.reader._social_update_notice(screen,box,lines))
        self.assertEqual(self.sends,0)

    def test_update_is_not_reward_or_new_visit(self):
        self.cp.update(social_phase="VERIFY_INTERRUPTED")
        self.assertEqual(self.call(),"hold")
        self.cp.update(social_phase="RESULT_RETRY")
        self.assertIn("通知 OK",self.call())
        self.assertEqual(self.cp["social_phase"],"RESULT_RETRY")
        self.assertEqual(self.schedule["attempts"],3)
