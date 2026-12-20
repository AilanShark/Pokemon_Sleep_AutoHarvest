"""F.58. Offline proof of a one-use close. No ADB or live session."""
import copy
import hashlib
import sys
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import sleep_events as ev
from sleep_loop import Engine, FrameChanged


class TicketList(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = []
        for i, expected in enumerate((
            "fe39999f2f117f1de727baac90c12025167e83a0c2bcfbfc1712a0cb6c66c438",
            "2a36629cd342162fa73e0f7f4c32648c5bf461aef2df1e54d47dcfb4a1d06c5c"
        ), 1):
            raw = (ROOT / "tests" / "fixtures" / f"fs_v33o_ticket{i}.png").read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("Ticket image mismatch")
            cls.images.append(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
        cls.lines = ev._read_text(ev.to_page(cls.images[0]))
        cls.reader = ev.EventReader(ocr=lambda page: cls.lines)

    def test_both_original_screens_real_ocr(self):
        reader = ev.EventReader()
        for img in self.images:
            step = reader.social(img, "AFTER_FRIENDSHIP")
            self.assertEqual((step.kind, step.native, step.result, step.next_phase),
                             ("TAP", True, "SOCIAL_TICKET_LIST", "AFTER_FRIENDSHIP"))
            self.assertLess(abs(step.point[0] - 1920), 20)
            self.assertLess(abs(step.point[1] - 2072), 20)

    def test_no_other_phase_accepts_it_or_creates_a_receipt(self):
        for phase in ("RESULT", "RESULT_RETRY", "ACK", "RETURN", "EXIT_PREVIOUS", "RETURN_MENU"):
            self.assertEqual(self.reader.social(self.images[0], phase).kind, "WAIT", phase)

    def test_text_conflicts_never_close(self):
        for word in ("未領取", "可領取", "確認使用", "要領取嗎？", "購買", "鑽石", "刪除",
                     "分享設定", "OK", "萬能糖果", "食材券S×2", "不明"):
            lines = self.lines + [ev.TextLine(word, 545, 1300, 100, 42)]
            reader = ev.EventReader(ocr=lambda page: lines)
            self.assertEqual(reader.social(self.images[0], "AFTER_FRIENDSHIP").kind, "WAIT", word)

    def test_missing_or_wrong_item_amount_header_and_button(self):
        # v35e-03 (F.70): a one-digit count 1-9 is the same list; 0 and 20 are not.
        for source, change in (("食材券S", "食材券M"), ("食材券S", "食材券"),
                               ("2", "0"), ("2", "20"), ("2", ""), ("已領取報酬", "獎勵"),
                               ("領取的報酬", ""), ("OK", "取消")):
            lines = [replace(t, text=t.text.replace(source, change)) for t in self.lines]
            self.assertNotEqual(lines, self.lines)
            reader = ev.EventReader(ocr=lambda page: lines)
            self.assertEqual(reader.social(self.images[0], "AFTER_FRIENDSHIP").kind, "WAIT", change)

    def test_single_digit_count_keeps_every_other_check(self):
        for count in ("1", "3", "9"):
            lines = [replace(t, text=t.text.replace("2", count)) for t in self.lines]
            reader = ev.EventReader(ocr=lambda page: lines)
            step = reader.social(self.images[0], "AFTER_FRIENDSHIP")
            self.assertEqual((step.kind, step.result), ("TAP", "SOCIAL_TICKET_LIST"), count)
            for phase in ("RESULT", "ACK", "RETURN", "RETURN_MENU"):
                self.assertEqual(reader.social(self.images[0], phase).kind, "WAIT", (count, phase))

    def test_extra_button_even_if_ocr_misses_it(self):
        img = self.images[0].copy()
        img[2030:2110,1420:1530] = (85,206,31)
        self.assertEqual(self.reader.social(img, "AFTER_FRIENDSHIP").kind, "WAIT")

    def test_extra_unreadable_row(self):
        img = self.images[0].copy()
        img[875:941,1620:1880] = (40,10,100)
        self.assertEqual(self.reader.social(img, "AFTER_FRIENDSHIP").kind, "WAIT")


class SingleTicketList(unittest.TestCase):
    """2026-12-18 16:01:36 live frame: 已領取報酬／領取的報酬／食材券S×1／OK."""

    @classmethod
    def setUpClass(cls):
        raw = (ROOT / "tests" / "fixtures" / "fs_v35e03_ticket_s1.png").read_bytes()
        if hashlib.sha256(raw).hexdigest() != "b05c7416239ff92750baff8bd0afb63fb570f6789017d4552ff07d496f06783b":
            raise ValueError("Ticket image mismatch")
        cls.image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    def test_live_screen_real_ocr_closes_only_after_friendship(self):
        reader = ev.EventReader()
        step = reader.social(self.image, "AFTER_FRIENDSHIP")
        self.assertEqual((step.kind, step.native, step.result, step.next_phase),
                         ("TAP", True, "SOCIAL_TICKET_LIST", "AFTER_FRIENDSHIP"))
        self.assertLess(abs(step.point[0] - 1920), 20)
        self.assertLess(abs(step.point[1] - 2072), 20)
        for phase in ("RESULT", "RESULT_RETRY", "ACK", "RETURN", "EXIT_PREVIOUS", "RETURN_MENU"):
            self.assertEqual(reader.social(self.image, phase).kind, "WAIT", phase)

    def test_live_screen_with_risk_words_never_closes(self):
        lines = ev._read_text(ev.to_page(self.image))
        for word in ("未領取", "要領取嗎？", "購買", "分享設定", "萬能糖果"):
            extra = lines + [ev.TextLine(word, 545, 1300, 100, 42)]
            reader = ev.EventReader(ocr=lambda page: extra)
            self.assertEqual(reader.social(self.image, "AFTER_FRIENDSHIP").kind, "WAIT", word)


class TicketGuard(unittest.TestCase):
    def setUp(self):
        self.engine = Engine.__new__(Engine)
        self.engine.token = "worker"
        proof = dict(at="2026-12-14T04:02:27+08:00", result="REWARD_CONFIRMED", evidence="fixture.png")
        slot = "2026-12-14T04:00:00+08:00"
        self.run = dict(social_slot=slot, social_result=proof, social_due=True)
        self.cp = dict(social_phase="RETURN", social_process=self.engine.token,
                       social_opened_at="2026-12-14T04:01:59+08:00")
        self.schedule = dict(last_attempt_slot=slot, receipt=copy.deepcopy(proof), result="RETURN_PENDING",
                             last_attempt_at="2026-12-14T04:01:29+08:00")
        account = dict(social_schedule=self.schedule)
        self.engine._state = lambda: (self.run, self.cp, account)
        self.engine._update = lambda: nullcontext((self.run, self.cp, account, {}))
        self.engine._bounded_wait = Mock(return_value="waiting")
        self.engine.social_watch = None
        self.engine.events = Mock()
        self.engine.io = Mock()
        self.engine.io.exit_page.side_effect = self.send
        self.actions = []
        self.post = object()
        self.friend = ev.EventStep("TAP", (1921,1737), "AFTER_FRIENDSHIP",
                                   result="SOCIAL_FRIENDSHIP_DIALOG", native=True)
        self.ticket = ev.EventStep("TAP", (1922,2073), "AFTER_FRIENDSHIP",
                                   result="SOCIAL_TICKET_LIST", native=True)

    def send(self, frame, verify, android_back):
        self.assertFalse(android_back)
        step = verify(self.post)
        self.actions.append(step.result)

    def process(self, step, *, second=None, fresh=None, reuse=False):
        self.engine.events.social.side_effect = [step, second or step, fresh or step]
        v = SimpleNamespace(camp=False)
        img = object()
        return self.engine._social(img, v, img if reuse else object(), v, self.run, self.cp)

    def test_one_close_only_and_never_rewrite_receipt(self):
        prior = copy.deepcopy((self.run, self.schedule))
        self.process(self.friend)
        self.process(self.ticket)
        self.assertEqual(self.process(self.ticket), "waiting")
        self.assertEqual(self.actions, ["SOCIAL_FRIENDSHIP_DIALOG", "SOCIAL_TICKET_LIST"])
        self.assertEqual((self.run, self.schedule), prior)
        self.engine.io.tap.assert_not_called()

    def test_phase_does_not_prove_friendship(self):
        self.cp["social_phase"] = "AFTER_FRIENDSHIP"
        self.assertEqual(self.process(self.ticket), "waiting")
        self.assertEqual(self.actions, [])

    def test_wrong_receipt_type_is_not_enough(self):
        self.run["social_result"]["result"] = "RESEARCH_LIST_VERIFIED"
        self.schedule["receipt"] = self.run["social_result"].copy()
        self.process(self.friend)
        self.assertEqual(self.process(self.ticket), "waiting")
        self.assertEqual(self.actions, ["SOCIAL_FRIENDSHIP_DIALOG"])

    def test_missing_receipt(self):
        self.process(self.friend)
        self.schedule.pop("receipt")
        self.assertEqual(self.process(self.ticket), "waiting")
        self.assertEqual(len(self.actions), 1)

    def test_new_slot_and_visit_and_worker_do_not_inherit_gate(self):
        self.process(self.friend)
        for obj, key, value in ((self.schedule, "last_attempt_slot", "new"),
                                (self.cp, "social_opened_at", "2026-12-14T04:02:00+08:00"),
                                (self.cp, "social_process", "new"),
                                (self.run, "social_due", False)):
            old, obj[key] = obj[key], value
            self.assertEqual(self.process(self.ticket), "waiting", key)
            obj[key] = old
        self.assertEqual(len(self.actions), 1)

    def test_inconsistent_frames(self):
        self.process(self.friend)
        self.assertEqual(self.process(self.ticket, second=self.friend), "waiting")
        self.assertEqual(self.process(self.ticket, reuse=True), "waiting")
        self.assertEqual(len(self.actions), 1)

    def test_fresh_frame_changed_rejects_without_touch(self):
        self.process(self.friend)
        with self.assertRaises(FrameChanged):
            self.process(self.ticket, fresh=replace(self.ticket, result="SOCIAL_CLAIMED_DIALOG"))
        self.assertEqual(len(self.actions), 1)
        self.assertEqual(self.cp["social_phase"], "AFTER_FRIENDSHIP")

    def test_uncertain_ack_cannot_resend(self):
        self.process(self.friend)
        self.engine.io.exit_page.side_effect = OSError("unconfirmed")
        with self.assertRaises(OSError):
            self.process(self.ticket)
        self.assertNotIn("social_ticket_gate", self.cp)
        self.assertEqual(self.process(self.ticket), "waiting")
