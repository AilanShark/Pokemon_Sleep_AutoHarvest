"""v24k 離線測試：錯誤代碼 001100 獨立事件 60 秒人工操作判定與 120 秒等待復原流程。"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "tools", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import patrol_guard as guard
import sleep_events as ev
import sleep_loop as loop
import sleep_manual as manual
from test_sleep_loop import FakePhone, FakeVision


def _err_001100(point=(1922, 1493)):
    return ev.EventStep(
        "RECOVER_TAP", point,
        reason="遊戲提示視窗（OK，錯誤代碼：001100），依提示會回到標題畫面",
        result="GAME_NOTICE_TITLE", native=True, error_code="001100",
    )


def _err_other_code(code="001001", point=(1922, 1493)):
    return ev.EventStep(
        "RECOVER_TAP", point,
        reason=f"遊戲提示視窗（OK，錯誤代碼：{code}），依提示會回到標題畫面",
        result="GAME_NOTICE_TITLE", native=True, error_code=code,
    )


def _net_error(point=(1922, 1493)):
    return ev.EventStep(
        "RECOVER_TAP", point,
        reason="網路連線中斷，依遊戲提示重新連入",
        result="NETWORK_NOTICE", native=True,
    )


def _title_step(point=(1920, 1800)):
    return ev.EventStep(
        "RECOVER_TAP", point,
        reason="Pokémon Sleep 標題畫面的開始提示",
        result="GAME_TITLE", native=True,
    )


class _ManualPhone(FakePhone):
    """具備 manual_wait 門鎖、可控制時間前進與按鍵中斷的測試裝置。"""

    def __init__(self, clock_box):
        super().__init__()
        self.clock_box = clock_box
        self.manual_wait = False
        self.poll_hook = None
        self.controls = SimpleNamespace(poll=self._poll)
        self.status_calls = 0
        self.waited = []
        self.taps = []
        self.records = []
        self.input_serial = 0

    def record(self, message):
        self.records.append(message)

    def _poll(self):
        if self.poll_hook:
            self.poll_hook(self.clock_box["now"])

    def wait(self, seconds):
        self.waited.append(seconds)
        self.clock_box["now"] += seconds

    def status(self, require_hold=False):
        self.status_calls += 1
        return {"connected": True, "foreground": "jp.pokemon.pokemonsleep"}

    def exit_page(self, frame, fresh, *, android_back=False):
        if self.manual_wait:
            raise AssertionError("人工等待門鎖開啟時禁止送出退出點擊")
        checked = fresh(frame)
        self.taps.append((self.clock_box["now"], checked.result, getattr(checked, "error_code", None), checked.point))
        self.input_serial += 1
        return checked

    def pinch(self, *args, **kwargs):
        if self.manual_wait:
            raise AssertionError("人工等待門鎖開啟時禁止送出雙指縮放")
        self.input_serial += 1


def _make_engine(clock_box, *, start_cycle=True):
    box = {
        "data": {
            "sessions": {},
            "runs": {},
            "devices": {guard.PROFILE: {"binding_status": "VERIFIED"}},
            "accounts": {guard.ACCOUNT: {"identity_status": "VERIFIED"}},
        }
    }

    @contextmanager
    def edit():
        draft = deepcopy(box["data"])
        yield draft
        box["data"] = draft

    phone = _ManualPhone(clock_box)
    engine = loop.Engine(
        FakeVision(), phone,
        state_edit=edit,
        state_read=lambda: deepcopy(box["data"]),
        events=SimpleNamespace(popup=lambda *a: None),
        clock=lambda: clock_box["now"],
        auto_zoom=True,
    )
    if start_cycle:
        engine.start()
        engine.zoom_pending = False
    return engine, phone, box


def _camp_view():
    return SimpleNamespace(camp=True, hud_verified=True, scene_status="OK")


def _noncamp_view():
    return SimpleNamespace(camp=False, hud_verified=False, scene_status="UNKNOWN")


def _static_frame(seed=0):
    img = np.full((600, 960, 3), 240, dtype=np.uint8)
    cv2.rectangle(img, (200, 120), (760, 480), (40, 40, 40), 4)
    cv2.putText(img, f"001100-{seed}", (260, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 4)
    return img


class Error001100RecognitionTests(unittest.TestCase):
    """驗證錯誤視窗與錯誤代碼 001100 之嚴格辨識規則。"""

    def test_extract_error_code_strictness(self):
        self.assertEqual(ev._extract_error_code("發生了錯誤。請從標題畫面重新開始遊戲。錯誤代碼：001100"), "001100")
        self.assertEqual(ev._extract_error_code("錯誤代碼001100"), "001100")
        self.assertEqual(ev._extract_error_code("錯誤代碼: 001001"), "001001")
        # 嚴格排除超長數字避免 0011001 被誤切為 001100
        self.assertNotEqual(ev._extract_error_code("錯誤代碼：0011001"), "001100")
        self.assertIsNone(ev._extract_error_code("發生了錯誤，請從標題畫面重新開始遊戲"))

    def test_generic_notice_distinguishes_001100_from_other_codes_and_generic_title(self):
        img = np.full((800, 1220, 3), 255, dtype=np.uint8)
        cv2.rectangle(img, (480, 560), (740, 650), (180, 180, 180), 4)
        reader = ev.EventReader()
        reader.templates = {}

        with mock.patch.object(ev, "_button_encloses", return_value=True):
            reader.ocr = lambda _: [
                ev.TextLine("發生了錯誤", 480, 320, 260, 40),
                ev.TextLine("請從標題畫面重新開始遊戲", 360, 380, 500, 40),
                ev.TextLine("錯誤代碼：001100", 450, 460, 320, 40),
                ev.TextLine("OK", 590, 590, 40, 30),
            ]
            step_001100 = reader.generic_notice(img)
            self.assertIsNotNone(step_001100)
            self.assertEqual(step_001100.result, "GAME_NOTICE_TITLE")
            self.assertEqual(step_001100.error_code, "001100")

            reader.ocr = lambda _: [
                ev.TextLine("發生了錯誤", 480, 320, 260, 40),
                ev.TextLine("請從標題畫面重新開始遊戲", 360, 380, 500, 40),
                ev.TextLine("錯誤代碼：001001", 450, 460, 320, 40),
                ev.TextLine("OK", 590, 590, 40, 30),
            ]
            step_other = reader.generic_notice(img)
            self.assertEqual(step_other.result, "GAME_NOTICE_TITLE")
            self.assertEqual(step_other.error_code, "001001")

            reader.ocr = lambda _: [
                ev.TextLine("日期已變更", 480, 320, 260, 40),
                ev.TextLine("請返回標題畫面", 420, 380, 360, 40),
                ev.TextLine("OK", 590, 590, 40, 30),
            ]
            step_plain = reader.generic_notice(img)
            self.assertEqual(step_plain.result, "GAME_NOTICE_TITLE")
            self.assertIsNone(step_plain.error_code)

    def test_real_live_001100_landscape_screenshot(self):
        sample = ROOT / "patrol_data/datasets/popups_and_events/intercepted_20261205/161939_notice_native_3840x2400.png"
        if not sample.is_file():
            self.skipTest("缺少實機 001100 橫向樣本檔")
        img = cv2.imread(str(sample))
        step = ev.EventReader().generic_notice(img)
        self.assertIsNotNone(step)
        self.assertEqual(step.kind, "RECOVER_TAP")
        self.assertEqual(step.result, "GAME_NOTICE_TITLE")
        self.assertEqual(step.error_code, "001100")
        self.assertTrue(step.native)
        self.assertIn("001100", step.reason)


class Error001100StateMachineTests(unittest.TestCase):
    """驗證規格第六章全部 11 項情境與關鍵邊界條件。"""

    def _cp(self, engine, box):
        return box["data"]["runs"][engine.cycle_id]["cmd_checkpoint"]

    def test_1_and_2_first_event_taps_ok_and_same_dialog_repeats_count_once(self):
        """情境 1 & 2：第一次出現 001100 記錄時間按 OK；同一視窗反覆辨識仍只計 1 次。"""
        clock = {"now": 1000.0}
        engine, phone, box = _make_engine(clock)
        step = _err_001100()
        engine._notice = lambda *a, **k: step

        # 第一次確認（T1 = 1000.0）
        msg = engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertIn("已點擊", msg)
        self.assertEqual(len(phone.taps), 1)
        self.assertEqual(engine.error_001100_state["count"], 1)
        self.assertEqual(engine.error_001100_state["first_at"], 1000.0)
        self.assertTrue(engine.error_001100_state["active"])
        self.assertTrue(engine.error_001100_state["reenter_attempted"])

        # 同一個視窗尚未關閉，連續反覆辨識多步（1005s, 1010s, 1015s）：不得判定人工操作、不得更新 T1、不得計為第 2 次
        for dt in (5.0, 10.0, 15.0):
            clock["now"] = 1000.0 + dt
            engine._interruptions("f1", "f2", False, self._cp(engine, box))
            self.assertEqual(engine.error_001100_state["count"], 1)
            self.assertEqual(engine.error_001100_state["first_at"], 1000.0)

    def test_3_second_independent_event_at_30s_waits_120s_without_ok(self):
        """情境 3：前一次解除並嘗試重入後，30 秒再次出現 001100 -> 不按 OK，立即觸發 120 秒人工等待。"""
        clock = {"now": 1000.0}
        engine, phone, box = _make_engine(clock)
        current = {"step": _err_001100()}
        engine._notice = lambda *a, **k: current["step"]

        # T1 = 1000.0：第一次獨立 001100 -> 按 OK
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertEqual(len(phone.taps), 1)

        # T = 1008.0：視窗已解除（進入標題畫面）
        clock["now"] = 1008.0
        current["step"] = _title_step()
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertFalse(engine.error_001100_state["active"])
        self.assertEqual(len(phone.taps), 2)  # 點擊標題開始

        # T2 = 1030.0（ΔT = 30.0s <= 60s）：第二次獨立 001100 -> 立即觸發 HumanIntervention，不得按 OK
        clock["now"] = 1030.0
        current["step"] = _err_001100()
        with self.assertRaises(loop.HumanIntervention) as ctx:
            engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertIn("001100", str(ctx.exception))
        self.assertIn("登入衝突", str(ctx.exception))
        self.assertEqual(len(phone.taps), 2)  # 嚴格未按第二次 001100 的 OK
        self.assertEqual(engine.error_001100_state["count"], 2)

    def test_4_second_independent_event_at_exact_60s_triggers_wait(self):
        """情境 4：第二次獨立事件恰好於 60.0 秒出現（含邊界）-> 立即等待 120 秒，不按 OK。"""
        clock = {"now": 2000.0}
        engine, phone, box = _make_engine(clock)
        current = {"step": _err_001100()}
        engine._notice = lambda *a, **k: current["step"]

        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertEqual(len(phone.taps), 1)

        # 視窗解除（載入畫面）
        clock["now"] = 2005.0
        current["step"] = None
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertFalse(engine.error_001100_state["active"])

        # 恰好 ΔT = 60.0 秒
        clock["now"] = 2060.0
        current["step"] = _err_001100()
        with self.assertRaises(loop.HumanIntervention):
            engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertEqual(len(phone.taps), 1)

    def test_5_second_independent_event_at_61s_resets_round_and_taps_ok(self):
        """情境 5：61.0 秒後再次出現 -> 不判定人工操作，清除前次紀錄，以本次作為新一輪第 1 次並按 OK。"""
        clock = {"now": 3000.0}
        engine, phone, box = _make_engine(clock)
        current = {"step": _err_001100()}
        engine._notice = lambda *a, **k: current["step"]

        # T1 = 3000.0
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertEqual(len(phone.taps), 1)

        # 視窗解除
        clock["now"] = 3010.0
        current["step"] = None
        engine._interruptions("f1", "f2", False, self._cp(engine, box))

        # T = 3061.0（ΔT = 61.0s > 60s）：不判定人工操作，建立新 T1=3061.0、count=1 並按 OK
        clock["now"] = 3061.0
        current["step"] = _err_001100()
        msg = engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertIn("已點擊", msg)
        self.assertEqual(len(phone.taps), 2)
        self.assertEqual(engine.error_001100_state["count"], 1)
        self.assertEqual(engine.error_001100_state["first_at"], 3061.0)

        # 解除後再過 40 秒（T = 3101.0，距新 T1 僅 40s <= 60s）才觸發人工操作等待
        clock["now"] = 3070.0
        current["step"] = None
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        clock["now"] = 3101.0
        current["step"] = _err_001100()
        with self.assertRaises(loop.HumanIntervention):
            engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertEqual(len(phone.taps), 2)

    def test_6_7_8_and_11_wait_120s_recovery_handoff_repeat_and_camp_zoom(self):
        """情境 6、7、8、11：120 秒等待不送操作／不重計、期滿清零豁免原視窗按 OK 交棒重登、
        可重複觸發第二輪 120 秒等待，且回營後核對拉遠鏡頭恢復巡場。"""
        clock = {"now": 5000.0}
        engine, phone, box = _make_engine(clock)
        current = {"step": _err_001100(), "view": _noncamp_view(), "frame": _static_frame(1)}
        engine._notice = lambda *a, **k: current["step"]
        engine._capture = lambda: (current["frame"], current["view"])
        engine._same_button = lambda a, b: True

        # 第 1 次 001100 -> 按 OK
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        clock["now"] = 5005.0
        current["step"] = None
        engine._interruptions("f1", "f2", False, self._cp(engine, box))

        # 25 秒後第 2 次 001100 -> 拋出 HumanIntervention（不按 OK）
        clock["now"] = 5025.0
        current["step"] = _err_001100()
        with self.assertRaises(loop.HumanIntervention) as ctx:
            engine._interruptions("f1", "f2", False, self._cp(engine, box))
        taps_before_wait = len(phone.taps)
        self.assertEqual(taps_before_wait, 1)

        # 進入固定 120 秒人工操作等待；等待期間原 001100 視窗持續存在
        wait_started = clock["now"]
        manual.ManualRecovery(engine, clock=lambda: clock["now"]).run(ctx.exception)

        # 驗證情境 6：等待恰好歷經至少 120 秒（不含額外多輪等待）
        self.assertGreaterEqual(clock["now"] - wait_started, manual.MANUAL_WAIT_SECONDS)
        self.assertLess(clock["now"] - wait_started, manual.MANUAL_WAIT_SECONDS + 10.0)
        # 驗證情境 7：120 秒結束後清除本輪紀錄，對原本持續存在的 001100 按一次 OK 並交棒，且不計為新事件！
        self.assertEqual(len(phone.taps), taps_before_wait + 1)
        self.assertEqual(phone.taps[-1][1], "GAME_NOTICE_TITLE")
        self.assertEqual(phone.taps[-1][2], "001100")
        self.assertGreaterEqual(phone.taps[-1][0] - wait_started, manual.MANUAL_WAIT_SECONDS)
        self.assertEqual(engine.error_001100_state["count"], 0)
        self.assertIsNone(engine.error_001100_state["first_at"])
        self.assertTrue(engine.error_001100_state["active_exempt"])
        self.assertFalse(phone.manual_wait)
        self.assertTrue(engine.zoom_pending)

        # 剛按完 OK 後即使同一個舊 001100 視窗還滯留一幀，依然不得被計為新事件
        clock["now"] += 2.0
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertEqual(engine.error_001100_state["count"], 0)

        # 舊視窗解除 -> 進入標題畫面
        clock["now"] += 3.0
        current["step"] = _title_step()
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertFalse(engine.error_001100_state["active"])
        self.assertFalse(engine.error_001100_state["active_exempt"])

        # 驗證情境 8：恢復後再次於 60 秒內遇到兩次獨立 001100 -> 再次進入固定 120 秒人工等待
        clock["now"] += 5.0
        current["step"] = _err_001100()
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertEqual(engine.error_001100_state["count"], 1)

        clock["now"] += 5.0
        current["step"] = None
        engine._interruptions("f1", "f2", False, self._cp(engine, box))

        clock["now"] += 20.0
        current["step"] = _err_001100()
        with self.assertRaises(loop.HumanIntervention) as ctx2:
            engine._interruptions("f1", "f2", False, self._cp(engine, box))

        # 第二次 120 秒結束時，模擬畫面已切至標題畫面（其他已知狀態），按標題開始交棒
        current["step"] = _title_step()
        wait2_started = clock["now"]
        manual.ManualRecovery(engine, clock=lambda: clock["now"]).run(ctx2.exception)
        self.assertGreaterEqual(clock["now"] - wait2_started, manual.MANUAL_WAIT_SECONDS)
        self.assertEqual(phone.taps[-1][1], "GAME_TITLE")

        # 驗證情境 11：登入後回到營地 -> 觸發拉遠（zoom_pending=True）與重設起點，恢復巡場
        clock["now"] += 5.0
        current["step"] = None
        current["view"] = _camp_view()
        reentry_msg = engine._interruptions("f1", "f2", True, self._cp(engine, box))
        self.assertIn("預設鏡頭", reentry_msg)
        self.assertTrue(engine.zoom_pending)
        zoom_called = []
        engine._confirm_camp_zoom = lambda f1, fr, vw: (zoom_called.append(True), setattr(engine, "zoom_pending", False), "已核對預設鏡頭")[2]
        res = engine._reentry_camp(_camp_view(), "f2", _camp_view(), None)
        self.assertEqual(res, "已核對預設鏡頭")
        self.assertEqual(len(zoom_called), 1)
        self.assertFalse(engine.zoom_pending)

    def test_9_other_error_codes_and_network_notice_keep_v17u_isolated(self):
        """情境 9：其他錯誤代碼（如 001001）與 NETWORK_NOTICE 維持既有 v17u 機制，不觸發 001100 人工等待。"""
        clock = {"now": 7000.0}
        engine, phone, box = _make_engine(clock)
        current = {"step": _err_other_code("001001")}
        engine._notice = lambda *a, **k: current["step"]

        # 兩次 001001 在 20 秒內出現 -> 絕不拋 HumanIntervention，維持既有 2 次重試
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        clock["now"] += 5.0
        current["step"] = None
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        clock["now"] += 15.0
        current["step"] = _err_other_code("001001")
        # 補 2 次 rechecks 模擬一般重試，皆不應拋 HumanIntervention
        for _ in range(3):
            engine._interruptions("f1", "f2", False, self._cp(engine, box))
            clock["now"] += 2.0
        self.assertEqual(engine.error_001100_state["count"], 0)
        self.assertIsNone(engine.error_001100_state["first_at"])

        # NETWORK_NOTICE 亦不得污染 001100 狀態
        current["step"] = _net_error()
        engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertEqual(engine.error_001100_state["count"], 0)

    def test_10_user_p_q_stop_honored_during_120s_wait(self):
        """情境 10：120 秒等待期間使用者按 P、Q 或建立 STOP 須立即生效且不送出任何遊戲觸控。"""
        for label, exc_cls in (("P", RuntimeError), ("Q", KeyboardInterrupt), ("STOP", SystemExit)):
            with self.subTest(control=label):
                clock = {"now": 9000.0}
                engine, phone, box = _make_engine(clock)

                def _interrupt(now, _cls=exc_cls, _lbl=label):
                    if now >= 9015.0:
                        raise _cls(f"USER_{_lbl}")

                phone.poll_hook = _interrupt
                with self.assertRaises(exc_cls):
                    manual.ManualRecovery(engine, clock=lambda: clock["now"]).run(
                        loop.HumanIntervention("錯誤代碼 001100 登入衝突")
                    )
                self.assertEqual(len(phone.taps), 0)
                self.assertTrue(phone.manual_wait)
                self.assertLess(clock["now"] - 9000.0, 25.0)

    def test_startup_before_cycle_001100_manual_wait_does_not_crash(self):
        """邊界補測：程式啟動階段（尚未建立 cycle_id）遇 60 秒內兩次 001100 也能完整走完 120 秒等待並交棒。"""
        clock = {"now": 11000.0}
        engine, phone, _ = _make_engine(clock, start_cycle=False)
        current = {"step": _err_001100(), "view": _noncamp_view(), "frame": _static_frame(9)}
        engine._notice = lambda *a, **k: current["step"]
        engine._capture = lambda: (current["frame"], current["view"])
        engine._same_button = lambda a, b: True

        engine._interruptions("f1", "f2", False)
        clock["now"] += 5.0
        current["step"] = None
        engine._interruptions("f1", "f2", False)
        clock["now"] += 20.0
        current["step"] = _err_001100()
        with self.assertRaises(loop.HumanIntervention) as ctx:
            engine._interruptions("f1", "f2", False)
        manual.ManualRecovery(engine, clock=lambda: clock["now"]).run(ctx.exception)
        self.assertEqual(len(phone.taps), 2)
        self.assertEqual(engine.error_001100_state["count"], 0)
        self.assertFalse(phone.manual_wait)

    def test_frame_changed_before_ok_does_not_double_count_or_shift_t1(self):
        """邊界補測：第一次 001100 點擊 OK 前遇 FrameChanged 未送出，不更新 T1 也不重計為第 2 次。"""
        clock = {"now": 12000.0}
        engine, phone, box = _make_engine(clock)
        step = _err_001100()
        engine._notice = lambda *a, **k: step

        first_call = {"fail": True}
        orig_exit = phone.exit_page

        def flaky_exit(frame, fresh, *, android_back=False):
            if first_call["fail"]:
                first_call["fail"] = False
                raise loop.FrameChanged("送出前畫面變動")
            return orig_exit(frame, fresh, android_back=android_back)

        phone.exit_page = flaky_exit
        with self.assertRaises(loop.FrameChanged):
            engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertEqual(engine.error_001100_state["count"], 1)
        self.assertEqual(engine.error_001100_state["first_at"], 12000.0)
        self.assertFalse(engine.error_001100_state["reenter_attempted"])

        clock["now"] = 12006.0
        msg = engine._interruptions("f1", "f2", False, self._cp(engine, box))
        self.assertIn("已點擊", msg)
        self.assertEqual(len(phone.taps), 1)
        self.assertEqual(engine.error_001100_state["count"], 1)
        self.assertEqual(engine.error_001100_state["first_at"], 12000.0)
        self.assertTrue(engine.error_001100_state["reenter_attempted"])


if __name__ == "__main__":
    unittest.main()
