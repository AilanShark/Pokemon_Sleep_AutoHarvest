"""v31：社群研究「已領取報酬」清單（2026-12-11 20:01:10 實機，zh-TW 3.10.0）。

回執與友誼度通知之後，遊戲另列出已發給的報酬，只有一個 OK。v30 不認得這個
視窗，連續等待六次後 LOAD_STAGE_TIMEOUT。原圖為該時刻的原生 3840×2400 截圖。
"""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import sleep_events as events

FIXTURE = ROOT / "tests/fixtures/fs_v31_social_claimed_reward.png"


def read(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)


class ClaimedRewardList(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = read(FIXTURE)
        cls.reader = events.EventReader()

    def test_after_receipt_the_single_ok_closes_the_list(self):
        for phase in ("RETURN", "AFTER_FRIENDSHIP"):
            with self.subTest(phase=phase):
                step = self.reader.social(self.frame, phase)
                self.assertEqual((step.kind, step.next_phase, step.result),
                                 ("TAP", "AFTER_FRIENDSHIP", "SOCIAL_CLAIMED_DIALOG"),
                                 msg=f"{phase}: {step.reason}")
                self.assertTrue(step.native)
                # The OK button of the native capture (text centre about 1921, 2072).
                self.assertLess(abs(step.point[0] - 1920), 40)
                self.assertLess(abs(step.point[1] - 2072), 40)

    def test_unavailable_text_must_wait_for_a_fresh_image(self):
        # A failed OCR call cannot borrow an OK from a preceding frame.
        from unittest.mock import patch
        from subprocess import TimeoutExpired
        import sleep_ocr_transport as channel
        with patch.object(channel, "read_frame", side_effect=TimeoutExpired("offline OCR", 8)) as run:
            for phase in ("RETURN", "AFTER_FRIENDSHIP", "EXIT_PREVIOUS"):
                with self.subTest(phase=phase):
                    decision = self.reader.social(self.frame, phase)
                    self.assertEqual((decision.kind, decision.point, decision.result), ("WAIT", None, None))
                    self.assertIn("OCR", decision.reason)
            self.assertGreaterEqual(run.call_count, 3)

    def test_leftover_list_is_closed_and_a_missed_receipt_is_recorded_once(self):
        step = self.reader.social(self.frame, "EXIT_PREVIOUS")
        self.assertEqual((step.kind, step.next_phase, step.result), ("TAP", "EXIT_PREVIOUS", "SOCIAL_CLAIMED_DIALOG"))
        result = self.reader.social(self.frame, "RESULT")
        self.assertEqual((result.kind, result.next_phase, result.result, result.point),
                         ("CONFIRMED", "ACK", "REWARD_CONFIRMED", None))
        ack = self.reader.social(self.frame, "ACK")
        self.assertEqual((ack.kind, ack.next_phase, ack.result), ("TAP", "RETURN", "SOCIAL_CLAIMED_DIALOG"))

    def test_offers_unknown_text_and_other_dialogs_are_not_closed(self):
        real = events._read_text(self.frame)
        texts = {line.text for line in real}
        self.assertIn("已領取報酬", texts)
        variants = {
            "offer": [replace(l, text="可領取報酬") if l.text == "已領取報酬" else
                      replace(l, text="可領取的報酬") if l.text == "領取的報酬" else l for l in real],
            "no_item": [l for l in real if "糖果" not in l.text],
            "question": [*real, events.TextLine("要領取嗎？", 1500, 900, 220, 44)],
            "purchase": [*real, events.TextLine("購買", 1500, 900, 90, 44)],
        }
        for name, lines in variants.items():
            reader = events.EventReader(ocr=lambda image, lines=lines, **kw: lines)
            for phase in ("RESULT", "ACK", "RETURN", "AFTER_FRIENDSHIP", "EXIT_PREVIOUS"):
                with self.subTest(name=name, phase=phase):
                    self.assertEqual(reader.social(self.frame, phase).kind, "WAIT")


if __name__ == "__main__":
    unittest.main()
