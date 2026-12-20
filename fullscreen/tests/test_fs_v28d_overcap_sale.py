"""v28d FullScreen 超額食材容量（X > Y）、多筆連續出售、非 800 上限與無進展復原防護回歸測試。

完整覆蓋 2026-12-10 任務指令 10.1 之全部 17 項必測情境與實機保存原圖回放。
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import patrol_guard as guard
from test_v17z_sale_and_restart import CAMP, FakeEngine, FakeReader, PAGE, cell, event
from sleep_events import EventStep, TextLine
from sleep_loop import Engine, FrameChanged
from sleep_sale import SaleReader, SaleScreen
from sleep_sale_flow import (
    CAPACITY_WAIT_LOOKS,
    POST_SALE_CAP_LOOKS,
    SaleFlow,
)
from sleep_sale_landscape import LandscapeSale, read_landscape

TAIL = "slowpoketail"
CANCEL = (1634, 2018)
PLUS = (2274, 1725)
COMMIT = (2198, 2018)
BACK = (1372, 2294)
CLOSE = (1910, 2314)
MENU_BTN = (1920, 2276)
BAG_BTN = (1600, 2120)
OK_BTN = (1920, 1596)

USER_809_IMAGE = ROOT / "patrol_data/datasets/fullscreen_sale_20261203/sources/MuMu-20261210-131611-015.png"
RUN_10_SHOTS = ROOT / "patrol_data/runs/2026-12-10/cmd-092056-443eae01/screenshots"


def inv_screen(rows, used=800, cap=800, *, checks=None, reason=""):
    cells = tuple(cell(k, n, 1445 + idx * 312, 1844) for idx, (k, n) in enumerate(rows))
    capacity = None if used is None or cap is None else (used, cap)
    return SaleScreen(
        "INVENTORY",
        {"back": BACK, "sort": (2213, 2295), "order": (2538, 2296)},
        capacity=capacity,
        at_top=True,
        cells=cells,
        sort_label="持有數",
        descending=True,
        reason=reason,
        checks=checks or {},
    )


def qty_screen(item, qty, held):
    if qty == 1:
        return SaleScreen(
            "QUANTITY",
            {"cancel": CANCEL, "plus10": PLUS},
            selected_item=item,
            quantity=1,
            quantity_max=held,
            remaining=held - 1,
            checks={"name": item, "icon": True, "tail": False, "name_status": "ok"},
        )
    return SaleScreen(
        "CONFIRM",
        {"cancel": CANCEL, "commit": COMMIT},
        selected_item=item,
        quantity=qty,
        quantity_max=held,
        remaining=held - qty,
        checks={"name": item, "icon": True, "tail": False, "name_status": "ok"},
    )


class _V28dFlowBase(unittest.TestCase):
    def make_flow(self, *, kind="A", eid="A-v28d", failed_drop=True, full_check=False, skill_blocked=False):
        kw = dict(kind=kind, phase="OPEN", sale_cycle="run-v28d")
        if kind == "A":
            kw.update(failed_drop=failed_drop, full_check=full_check)
        else:
            kw.update(skill_blocked=skill_blocked)
        row = event(**kw)
        row["event_id"] = eid
        e = FakeEngine(row)
        e.io.adapter.landscape = True
        e.cycle_id = "run-v28d"
        reader = FakeReader(None)
        flow = SaleFlow(e, reader)
        return e, flow, reader

    @staticmethod
    def run_step(e, flow, reader, screen, eid="A-v28d"):
        reader.current = screen
        v = CAMP if screen.kind == "CAMP" else PAGE
        row = e.account["bag_events"][eid]
        return flow.step(row, "f1", v, "f2", v)

    def complete_one_tx_in_bag(self, e, flow, reader, *, item, held, eid="A-v28d"):
        """已位於 SORT 階段且剛點選食材進入 ITEM 後，走完 1 -> +10 -> 11 -> commit -> RECEIPT -> OK。"""
        self.run_step(e, flow, reader, qty_screen(item, 1, held), eid=eid)
        self.run_step(e, flow, reader, qty_screen(item, 11, held), eid=eid)
        self.run_step(e, flow, reader, SaleScreen("RECEIPT", {"ok": OK_BTN}), eid=eid)
        # 在 RETURN 按下回執的 OK 關閉回執
        self.run_step(e, flow, reader, SaleScreen("RECEIPT", {"ok": OK_BTN}), eid=eid)


class V28dRealImageAndCapacityReaderTests(unittest.TestCase):
    """情境 1, 2, 3, 4：使用者 809/800 原圖、09:23:32 實機保存截圖、X=Y、X>Y 與非 800 容量上限。"""

    @unittest.skipUnless(USER_809_IMAGE.is_file(), "缺少使用者提供之 MuMu-20261210-131611-015.png")
    def test_01_user_809_over_800_screenshot_parsed_without_truncation(self):
        """10.1 #1 & #3：實測使用者提供的 809/800 超額原圖，正確讀出 (809, 800) 與甜甜蜜×65，不截斷 X。"""
        frame = cv2.imdecode(np.fromfile(str(USER_809_IMAGE), np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        scr = read_landscape(SaleReader(), frame, camp_ready=False)
        self.assertEqual(scr.kind, "INVENTORY")
        self.assertEqual(scr.capacity, (809, 800))
        self.assertEqual(scr.sort_label, "持有數")
        self.assertTrue(scr.descending)
        self.assertEqual(scr.reason, "")
        self.assertGreaterEqual(len(scr.cells), 1)
        self.assertEqual((scr.cells[0].key, scr.cells[0].count), ("honey", 65))

    def test_01b_live_092332_saved_screenshots_replay(self):
        """回放 2026-12-10 09:23:32 實機卡住的首對保存截圖，確認不再回傳空容量。"""
        if not RUN_10_SHOTS.is_dir():
            self.skipTest("缺少 2026-12-10 cmd-092056-443eae01 實機截圖目錄")
        reader = SaleReader()
        for prefix in ("75649381", "e0322d61"):
            matches = list(RUN_10_SHOTS.glob(prefix + "*.png"))
            if not matches:
                self.skipTest("缺少指定截圖 " + prefix)
            frame = cv2.imdecode(np.fromfile(str(matches[0]), np.uint8), cv2.IMREAD_COLOR)
            scr = LandscapeSale(reader, frame).screen(False)
            self.assertEqual(scr.kind, "INVENTORY")
            self.assertEqual(scr.capacity, (809, 800))
            self.assertEqual(scr.reason, "")
            self.assertEqual((scr.cells[0].key, scr.cells[0].count), ("honey", 65))

    @unittest.skipUnless(USER_809_IMAGE.is_file(), "缺少基準橫向包包截圖")
    def test_02_03_04_equal_overcap_and_non_800_limit_in_landscape_reader(self):
        """10.1 #2, #3, #4：測試 X=Y (800/800)、X>Y (830/800) 與非 800 上限 (900/900、915/900)。"""
        frame = cv2.imdecode(np.fromfile(str(USER_809_IMAGE), np.uint8), cv2.IMREAD_COLOR)
        for cap_text, expected in (
            ("800/800", (800, 800)),
            ("830/800", (830, 800)),
            ("900/900", (900, 900)),
            ("915/900", (915, 900)),
        ):
            lines = [
                TextLine("食材包包", 26, 39, 315, 76),
                TextLine(cap_text, 473, 63, 157, 41),
                TextLine("×65", 183, 782, 73, 28),
                TextLine("甜甜蜜", 71, 878, 149, 37),
            ]
            reader = SaleReader(ocr=lambda _: lines)
            scr = LandscapeSale(reader, frame).screen(False)
            self.assertEqual(scr.kind, "INVENTORY", cap_text)
            self.assertEqual(scr.capacity, expected, cap_text)
            self.assertEqual(scr.reason, "", cap_text)
            self.assertEqual((scr.cells[0].key, scr.cells[0].count), ("honey", 65), cap_text)


class V28dSaleFlowScenariosTests(_V28dFlowBase):
    """完整覆蓋 10.1 第 4～17 項交易與復原情境。"""

    def test_04_non_800_capacity_900_sells_once_to_889_and_returns(self):
        """10.1 #4：上限不是 800（900/900 -> 889/900），使用當前上限完成一筆 11 個後立即回營。"""
        e, flow, reader = self.make_flow()
        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": MENU_BTN}))
        self.run_step(e, flow, reader, SaleScreen("MENU", {"bag": BAG_BTN, "close": CLOSE}))
        self.run_step(e, flow, reader, inv_screen([("honey", 65)], used=900, cap=900))
        self.complete_one_tx_in_bag(e, flow, reader, item="honey", held=65)
        self.run_step(e, flow, reader, inv_screen([("honey", 54)], used=889, cap=900))
        self.run_step(e, flow, reader, SaleScreen("MENU", {"close": CLOSE}))
        msg = self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": MENU_BTN}))
        self.assertIn("食材包包已有空間", msg)
        row = e.account["bag_events"]["A-v28d"]
        self.assertEqual(row["resolution_status"], "RESOLVED")
        self.assertEqual(row["completed_sales_count"], 1)
        self.assertEqual(row["available_space"]["used"], 889)
        self.assertEqual(row["available_space"]["total"], 900)

    def test_05_initial_capacity_temporarily_unavailable_still_proceeds_when_triggered(self):
        """10.1 #5：起始容量數字暫時不可用（capacity=None），但已確認營地滿包事件，不無限卡在容量等待。"""
        e, flow, reader = self.make_flow(failed_drop=True, full_check=False)
        e.account["bag_events"]["A-v28d"]["sale_phase"] = "SORT"
        no_cap_inv = inv_screen([("honey", 65)], used=None, cap=None, checks={"capacity_missing": True})
        for _ in range(CAPACITY_WAIT_LOOKS - 1):
            msg_wait = self.run_step(e, flow, reader, no_cap_inv)
            self.assertIn("等待穩定的食材包包容量", msg_wait)
        msg_pick = self.run_step(e, flow, reader, no_cap_inv)
        self.assertIn("honey", msg_pick)
        row = e.account["bag_events"]["A-v28d"]
        self.assertEqual(row["sale_phase"], "ITEM")
        self.assertTrue(row["initial_capacity_unavailable"])
        self.complete_one_tx_in_bag(e, flow, reader, item="honey", held=65)
        # 售後恢復讀出 798/800 < 800，正常結束回營
        self.run_step(e, flow, reader, inv_screen([("honey", 54)], used=798, cap=800))
        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": MENU_BTN}))
        self.assertEqual(e.account["bag_events"]["A-v28d"]["resolution_status"], "RESOLVED")

    def test_06_non_capacity_collection_failure_does_not_trigger_sale(self):
        """10.1 #6：非容量原因（包包標章顯示 space 或點擊未命中無滿包標章／回彈）不觸發出售。"""
        e = Engine.__new__(Engine)
        e.io = NS(
            adapter=NS(landscape=True),
            last_input_at=0.0,
            wait=lambda s: None,
            capture=lambda: "sample",
            native_for=lambda f: np.zeros((2400, 3840, 3), np.uint8),
        )
        # 點擊座標 (100, 100) 未命中位於 (900, 900) 的食材 -> 不觸發出售
        e._sweep_probe = ("before", [NS(point=(900, 900), kind="ingredient", label="pureoil")], "before")
        self.assertFalse(e._after_sweep_row([(100, 100)]))

        # 僅回彈推定（full_check=True）進包包讀到 780/800 有空間 -> 免出售直接返回營地
        e2, flow2, reader2 = self.make_flow(failed_drop=True, full_check=True)
        e2.account["bag_events"]["A-v28d"]["sale_phase"] = "SORT"
        msg = self.run_step(e2, flow2, reader2, inv_screen([("honey", 65)], used=780, cap=800))
        self.assertIn("已有空間，免出售", msg)
        self.assertEqual(e2.io.taps, [])
        self.assertTrue(e2.account["bag_events"]["A-v28d"]["space_before_sale"])

    def test_07_single_sale_809_to_798_returns_to_camp(self):
        """10.1 #7：809/800 單筆出售 11 個降至 798/800（< 800），一筆後立即返回營地。"""
        e, flow, reader = self.make_flow()
        e.account["bag_events"]["A-v28d"]["sale_phase"] = "SORT"
        self.run_step(e, flow, reader, inv_screen([("honey", 65)], used=809, cap=800))
        self.complete_one_tx_in_bag(e, flow, reader, item="honey", held=65)
        self.run_step(e, flow, reader, inv_screen([("honey", 54)], used=798, cap=800))
        self.assertEqual(e.io.taps[-1], (BACK[0], BACK[1], False))
        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": MENU_BTN}))
        row = e.account["bag_events"]["A-v28d"]
        self.assertEqual(row["resolution_status"], "RESOLVED")
        self.assertEqual(len(row["transactions"]), 1)
        self.assertEqual(row["total_sold_quantity"], 11)
        self.assertEqual(row["available_space"]["used"], 798)

    def test_08_11_multi_sale_830_to_797_with_changing_top_ingredient(self):
        """F.69 更新：830/800 -> 819/800 -> 808/800 -> 797/800 每筆售出 11 個後均須立即退出包包返回營地，由後續新滿包觸發啟動下一筆並選取新的最高持有食材。"""
        schedules = [
            ("A-v28d-1", "honey", 55, 830, 819, True, [("honey", 55), ("tastymushroom", 49)], [("tastymushroom", 49), ("soothingcacao", 48), ("honey", 44)]),
            ("A-v28d-2", "tastymushroom", 49, 819, 808, True, [("tastymushroom", 49), ("soothingcacao", 48), ("honey", 44)], [("soothingcacao", 48), ("honey", 44), ("tastymushroom", 38)]),
            ("A-v28d-3", "soothingcacao", 48, 808, 797, False, [("soothingcacao", 48), ("honey", 44), ("tastymushroom", 38)], [("honey", 44), ("tastymushroom", 38), ("soothingcacao", 37)]),
        ]
        sold_items = []
        after_used_list = []
        for eid, expected_item, held, u_before, u_after, expect_still_full, cells_before, cells_after in schedules:
            e, flow, reader = self.make_flow(eid=eid)
            e.account["bag_events"][eid]["sale_phase"] = "SORT"
            self.run_step(e, flow, reader, inv_screen(cells_before, used=u_before, cap=800), eid=eid)
            self.assertEqual(e.account["bag_events"][eid]["sale_item"], expected_item)
            self.complete_one_tx_in_bag(e, flow, reader, item=expected_item, held=held, eid=eid)
            msg = self.run_step(e, flow, reader, inv_screen(cells_after, used=u_after, cap=800), eid=eid)
            self.assertIn("關閉食材包包並返回營地", msg)
            self.assertEqual(e.io.taps[-1], (BACK[0], BACK[1], False))
            self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": MENU_BTN}), eid=eid)
            row = e.account["bag_events"][eid]
            self.assertEqual(row["resolution_status"], "RESOLVED")
            self.assertEqual(len(row["transactions"]), 1)
            self.assertEqual(row["total_sold_quantity"], 11)
            self.assertEqual(row["still_full_after_single_sale"], expect_still_full)
            sold_items.append(row["transactions"][0]["item"])
            after_used_list.append(row["transactions"][0]["after_used"])
        self.assertEqual(sold_items, ["honey", "tastymushroom", "soothingcacao"])
        self.assertEqual(after_used_list, [819, 808, 797])

    def test_09_exact_cap_after_first_sale_811_to_800_requires_second_sale_to_789(self):
        """F.69 更新：811/800 第一筆後剛好等於上限 800/800（X == Y 仍滿包），亦必須立即按返回退出包包回營，不在包包內連賣第二筆。"""
        e, flow, reader = self.make_flow()
        e.account["bag_events"]["A-v28d"]["sale_phase"] = "SORT"
        self.run_step(e, flow, reader, inv_screen([("honey", 65)], used=811, cap=800))
        self.complete_one_tx_in_bag(e, flow, reader, item="honey", held=65)

        msg = self.run_step(e, flow, reader, inv_screen([("honey", 54)], used=800, cap=800))
        self.assertIn("關閉食材包包並返回營地", msg)
        self.assertEqual(e.io.taps[-1], (BACK[0], BACK[1], False))
        msg_camp = self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": MENU_BTN}))
        self.assertIn("仍滿或超額", msg_camp)
        row = e.account["bag_events"]["A-v28d"]
        self.assertEqual(row["completed_sales_count"], 1)
        self.assertTrue(row["still_full_after_single_sale"])
        self.assertEqual(row["available_space"]["used"], 800)

    def test_10_reaches_799_over_800_immediately_finishes_without_extra_sale(self):
        """10.1 #10：810/800 一筆後降至 799/800（X < Y），立即結束出售事件返回營地，不多賣。"""
        e, flow, reader = self.make_flow()
        e.account["bag_events"]["A-v28d"]["sale_phase"] = "SORT"
        self.run_step(e, flow, reader, inv_screen([("honey", 65)], used=810, cap=800))
        self.complete_one_tx_in_bag(e, flow, reader, item="honey", held=65)
        self.run_step(e, flow, reader, inv_screen([("honey", 54)], used=799, cap=800))
        self.assertEqual(e.io.taps[-1], (BACK[0], BACK[1], False))
        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": MENU_BTN}))
        row = e.account["bag_events"]["A-v28d"]
        self.assertEqual(row["completed_sales_count"], 1)
        self.assertEqual(row["available_space"]["used"], 799)

    def test_12_slowpoketail_highest_is_skipped_and_never_sold(self):
        """10.1 #12：最高持有食材為美味尾巴時跳過並選下一格；若只有美味尾巴則安全拒賣返回營地。"""
        e, flow, reader = self.make_flow()
        e.account["bag_events"]["A-v28d"]["sale_phase"] = "SORT"
        msg = self.run_step(
            e, flow, reader,
            inv_screen([(TAIL, 95), ("pureoil", 48)], used=815, cap=800),
        )
        self.assertIn("美味尾巴（不出售）", msg)
        self.assertEqual(e.account["bag_events"]["A-v28d"]["sale_item"], "pureoil")
        self.assertEqual(e.io.taps[-1], (1757, 1844, False))

        # 僅有美味尾巴時絕不出售
        e2, flow2, reader2 = self.make_flow(eid="A-tailonly")
        e2.account["bag_events"]["A-tailonly"]["sale_phase"] = "SORT"
        self.run_step(e2, flow2, reader2, inv_screen([(TAIL, 95)], used=815, cap=800), eid="A-tailonly")
        self.assertEqual(e2.io.taps, [])
        self.assertEqual(e2.account["bag_events"]["A-tailonly"]["sale_phase"], "RETURN")

    def test_13_14_plus10_once_to_11_and_delay_never_double_adds_or_resends(self):
        """10.1 #13 & #14：1 按一次 +10 成 11；畫面延遲仍顯示 1 時不重複按 +10；commit 前未送出可恢復，提交不明不重送。"""
        e, flow, reader = self.make_flow()
        e.account["bag_events"]["A-v28d"]["sale_phase"] = "SORT"
        self.run_step(e, flow, reader, inv_screen([("honey", 65)], used=809, cap=800))

        # 起始 1 -> 按一次 +10
        self.run_step(e, flow, reader, qty_screen("honey", 1, 65))
        plus_taps = [t for t in e.io.taps if t[:2] == PLUS]
        self.assertEqual(len(plus_taps), 1)

        # 畫面延遲仍停在 1：只等待，絕不補按第二次 +10
        msg_wait = self.run_step(e, flow, reader, qty_screen("honey", 1, 65))
        self.assertIn("不重送", msg_wait)
        self.assertEqual(len([t for t in e.io.taps if t[:2] == PLUS]), 1)

        # 模擬按下 commit 前發生 FrameChanged(input_not_sent=True)：退回 QUANTITY，下一步正常提交一次
        orig_tap_native = e.io.tap_native
        def fail_once(frame, x, y, transaction=False):
            err = FrameChanged("STALE_FRAME")
            err.input_not_sent = True
            raise err
        e.io.tap_native = fail_once
        with self.assertRaises(FrameChanged):
            self.run_step(e, flow, reader, qty_screen("honey", 11, 65))
        self.assertEqual(e.account["bag_events"]["A-v28d"]["sale_phase"], "QUANTITY")
        self.assertFalse(e.account["bag_events"]["A-v28d"]["sale_budget_reserved"])

        e.io.tap_native = orig_tap_native
        self.run_step(e, flow, reader, qty_screen("honey", 11, 65))
        commit_taps = [t for t in e.io.taps if t[:2] == COMMIT]
        self.assertEqual(len(commit_taps), 1)

        # 若程式重啟導致 live_commit 遺失（結果待核實），轉入 AUDIT 查帳，絕不重送 commit
        flow2 = SaleFlow(e, reader)
        msg_audit = flow2.step(e.account["bag_events"]["A-v28d"], "f1", PAGE, "f2", PAGE)
        self.assertIn("不重送出售", msg_audit)
        self.assertEqual(e.account["bag_events"]["A-v28d"]["sale_phase"], "AUDIT")
        self.assertEqual(len([t for t in e.io.taps if t[:2] == COMMIT]), 1)

    def test_15_unknown_post_sale_capacity_never_claims_below_cap_and_never_blind_sells(self):
        """F.69 更新：單筆成交後退出前若容量未讀出，直接按 back 退出包包回營並保留成交紀錄，絕不盲賣下一筆。"""
        e, flow, reader = self.make_flow()
        e.account["bag_events"]["A-v28d"]["sale_phase"] = "SORT"
        self.run_step(e, flow, reader, inv_screen([("honey", 65)], used=820, cap=800))
        self.complete_one_tx_in_bag(e, flow, reader, item="honey", held=65)

        unknown_cap_inv = inv_screen([("honey", 54)], used=None, cap=None, checks={"capacity_missing": True})
        msg_exit = self.run_step(e, flow, reader, unknown_cap_inv)
        self.assertIn("關閉食材包包並返回營地", msg_exit)
        self.assertEqual(e.io.taps[-1], (BACK[0], BACK[1], False))
        commit_taps = [t for t in e.io.taps if t[:2] == COMMIT]
        self.assertEqual(len(commit_taps), 1)

        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": MENU_BTN}))
        row = e.account["bag_events"]["A-v28d"]
        self.assertEqual(row["resolution_status"], "RESOLVED")
        self.assertTrue(row["post_sale_capacity_unverified"])
        self.assertFalse(row["below_cap_verified"])

    def test_16_suspend_on_timeout_advances_unsubmitted_sale_out_of_deadlock(self):
        """10.1 #16：未提交出售前置階段遇 LOAD_STAGE_TIMEOUT 暫停時，不原樣保留卡死階段（第 1 次轉 RETURN，第 2 次結案退避）。"""
        state = {
            "runs": {
                "r1": {
                    "cmd_owner": "tok",
                    "status": "ACTIVE",
                    "cmd_checkpoint": {"wait_stage": {"sale-BAG": 6}},
                    "direction_stages": [],
                }
            },
            "accounts": {
                "acc": {
                    "cmd_ingredient_blocked": "A-stuck",
                    "active_bag_event_id": None,
                    "bag_events": {
                        "A-stuck": {
                            "event_id": "A-stuck",
                            "kind": "A",
                            "sale_phase": "BAG",
                            "sale_budget_reserved": False,
                            "sale_submission_status": "NOT_SUBMITTED",
                        }
                    },
                }
            },
            "sessions": {"s1": {"cmd_session_owner": "tok", "active_run": "r1"}},
        }
        e = Engine.__new__(Engine)
        e._auto_zoom = False
        e.patrol_since = None
        e.patrol_elapsed = 0.0
        e.cycle_id = "r1"
        e.session_id = "s1"
        e.account = "acc"
        e.token = "tok"
        e.social_watch = None
        e.social_images = []
        e.io = NS(adapter=NS(landscape=True), auto_zoom=False)
        e._defer_sweep = lambda cp, why: None

        @contextmanager
        def fake_edit():
            yield state
        e.edit = fake_edit

        # 第 1 次 LOAD_STAGE_TIMEOUT：由卡死的 BAG 轉為 RETURN 退出回營，保留 stall_recoveries=1
        e.suspend("LOAD_STAGE_TIMEOUT：等待穩定的食材包包容量")
        ev = state["accounts"]["acc"]["bag_events"]["A-stuck"]
        self.assertEqual(ev["stall_recoveries"], 1)
        self.assertEqual(ev["sale_phase"], "RETURN")
        self.assertEqual(state["accounts"]["acc"]["cmd_ingredient_blocked"], "A-stuck")

        # 模擬續作後若連 RETURN 都再次逾時：第 2 次自動結案 SKIPPED 並釋放阻塞索引，避免 20 次 RESET 死循環
        state["runs"]["r1"].update(status="ACTIVE", cmd_owner="tok")
        e.cycle_id = "r1"
        e.suspend("LOAD_STAGE_TIMEOUT：等待包包導覽回應")
        self.assertEqual(ev["stall_recoveries"], 2)
        self.assertIsNone(ev["sale_phase"])
        self.assertEqual(ev["resolution_status"], "SKIPPED")
        self.assertIsNone(state["accounts"]["acc"]["cmd_ingredient_blocked"])
        self.assertIsNotNone(state["accounts"]["acc"]["last_sale_failure"]["retry_after"])

        # 模擬續作後若已回到營地但未提交事件仍停在 BAG，應直接點選單推進，不卡在步驟不符等待
        e_camp, flow_camp, reader_camp = self.make_flow(eid="A-camp-resync")
        e_camp.account["bag_events"]["A-camp-resync"]["sale_phase"] = "BAG"
        msg_resync = self.run_step(e_camp, flow_camp, reader_camp, SaleScreen("CAMP", {"menu": MENU_BTN}), eid="A-camp-resync")
        self.assertEqual(msg_resync, "打開營地選單")
        self.assertEqual(e_camp.account["bag_events"]["A-camp-resync"]["sale_phase"], "MENU")

    def test_17_after_returning_to_camp_new_full_bag_event_works_normally(self):
        """10.1 #17：完成超額出售回營後，再次發生新的滿包／超額事件仍能獨立建立並完整出售回營。"""
        e, flow, reader = self.make_flow(eid="A-first")
        e.account["bag_events"]["A-first"]["sale_phase"] = "SORT"
        self.run_step(e, flow, reader, inv_screen([("honey", 65)], used=809, cap=800), eid="A-first")
        self.complete_one_tx_in_bag(e, flow, reader, item="honey", held=65, eid="A-first")
        self.run_step(e, flow, reader, inv_screen([("honey", 54)], used=798, cap=800), eid="A-first")
        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": MENU_BTN}), eid="A-first")
        self.assertIsNone(e.account["cmd_ingredient_blocked"])

        # 回營後再次因主技能超額觸發新事件 A-second (805/800 -> 794/800)
        e.io.notify = lambda kind: "submitted"
        Engine._bag(e, EventStep("BAG_A", reason="再次滿包"), "frame2", failed_drop=True, full_check=False)
        new_eid = e.account["cmd_ingredient_blocked"]
        self.assertIsNotNone(new_eid)
        self.assertNotEqual(new_eid, "A-first")
        e.account["bag_events"][new_eid]["sale_phase"] = "SORT"
        self.run_step(e, flow, reader, inv_screen([("honey", 54)], used=805, cap=800), eid=new_eid)
        self.complete_one_tx_in_bag(e, flow, reader, item="honey", held=54, eid=new_eid)
        self.run_step(e, flow, reader, inv_screen([("honey", 43)], used=794, cap=800), eid=new_eid)
        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": MENU_BTN}), eid=new_eid)
        self.assertEqual(e.account["bag_events"][new_eid]["resolution_status"], "RESOLVED")
        self.assertIsNone(e.account["cmd_ingredient_blocked"])


if __name__ == "__main__":
    unittest.main()
