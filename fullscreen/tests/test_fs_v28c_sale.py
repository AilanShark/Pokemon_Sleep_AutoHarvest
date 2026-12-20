"""v28c FullScreen 出售系統回歸測試（涵蓋暖暖薑實機原圖、美味尾巴保護、1->11 防重送、有界重觀察與跨事件失敗保留）。"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import patrol_guard as guard
from test_v17z_sale_and_restart import CAMP, FakeEngine, FakeReader, PAGE, cell, event
from sleep_events import EventStep
from sleep_loop import Engine
from sleep_sale import SaleReader, SaleScreen
from sleep_sale_flow import (
    ITEM_VERIFY_LOOKS,
    SALE_CONSECUTIVE_FAILURE_LIMIT,
    SaleFlow,
)
from sleep_sale_landscape import LandscapeSale

GINGER = "warmingginger"
TAIL = "slowpoketail"
CANCEL = (1634, 2018)
PLUS = (2274, 1725)
COMMIT = (2198, 2018)
RUN_09_SHOTS = ROOT / "patrol_data/runs/2026-12-09/cmd-162107-d4478630/screenshots"


def make_preview(qty, key=GINGER, held=54, left=None, reason="", checks=None):
    rem = held - qty if left is None else left
    if key is None or key == TAIL:
        return SaleScreen("CONFIRM", {"cancel": CANCEL}, quantity=None, reason=reason, checks=checks or {})
    buttons = {"cancel": CANCEL, "plus10" if qty == 1 else "commit": PLUS if qty == 1 else COMMIT}
    return SaleScreen(
        "QUANTITY" if qty == 1 else "CONFIRM",
        buttons,
        selected_item=key,
        quantity=qty,
        quantity_max=held,
        remaining=rem,
        checks=checks or {"name": key, "icon": True, "tail": False, "name_status": "ok"},
    )


def make_inventory(*rows, used=800):
    cells = tuple(cell(k, n, 1445 + idx * 312, 1844) for idx, (k, n) in enumerate(rows))
    return SaleScreen(
        "INVENTORY",
        {"back": (1372, 2294)},
        capacity=(used, 800),
        at_top=True,
        cells=cells,
        sort_label="持有數",
        descending=True,
    )


class V28cWarmingGingerReplayTests(unittest.TestCase):
    """回放 2026-12-09 cmd-162107-d4478630 原始失敗截圖與多尺度補讀邏輯。"""

    def test_real_warmingginger_inventory_and_modal_screenshots(self):
        if not RUN_09_SHOTS.is_dir():
            self.skipTest("缺少 cmd-162107-d4478630 實機截圖目錄")
        reader = SaleReader()

        for bag_prefix in ("ffa37632ac34", "23e05b78330b"):
            matches = list(RUN_09_SHOTS.glob(bag_prefix + "*.png"))
            self.assertEqual(len(matches), 1)
            frame = cv2.imdecode(np.frombuffer(matches[0].read_bytes(), np.uint8), 1)
            inv = LandscapeSale(reader, frame).screen(False)
            self.assertEqual(inv.kind, "INVENTORY")
            self.assertEqual(inv.capacity, (800, 800))
            self.assertEqual(inv.sort_label, "持有數")
            self.assertTrue(inv.descending)
            self.assertEqual((inv.cells[0].key, inv.cells[0].count), (GINGER, 54))

        for modal_prefix in ("2f5a99bc46d2", "39e12e3ec7b5", "c14196f88b52", "35f6154d6aab"):
            matches = list(RUN_09_SHOTS.glob(modal_prefix + "*.png"))
            self.assertEqual(len(matches), 1)
            frame = cv2.imdecode(np.frombuffer(matches[0].read_bytes(), np.uint8), 1)
            scr = LandscapeSale(reader, frame).screen(False)
            self.assertEqual(
                (scr.kind, scr.selected_item, scr.quantity, scr.quantity_max, scr.remaining),
                ("QUANTITY", GINGER, 1, 54, 53),
            )
            self.assertEqual(scr.buttons, {"cancel": CANCEL, "plus10": PLUS})
            self.assertTrue(scr.checks.get("icon"))
            self.assertFalse(scr.checks.get("tail"))
            self.assertEqual(scr.checks.get("name_status"), "ok")

    def test_fallback_scales_and_strict_conflict_or_tail_rejection(self):
        names_map = {"暖暖薑": GINGER, "窩心洋芋": "softpotato", "美味尾巴": TAIL}

        # 1. native="" -> narrow=["", "暖暖薑"] -> retry@0.5="" -> full@0.65="暖暖薑" => 通過
        reader_ok = NS(
            names=names_map,
            ocr=Mock(side_effect=[[], [], [NS(text="暖暖薑")], [], [NS(text="暖暖薑")]]),
            _icon=lambda f, k, *a: False if k == TAIL else True,
        )
        ls_ok = LandscapeSale(reader_ok, np.zeros((2400, 3840, 3), np.uint8))
        self.assertEqual(ls_ok.transaction_item(), GINGER)
        self.assertEqual(ls_ok.checks.get("name_status"), "ok")
        self.assertEqual(reader_ok.ocr.call_count, 5)

        # 2. full@0.65="" -> pad@0.65="" -> pad@1.0="暖暖薑" => 通過
        reader_pad = NS(
            names=names_map,
            ocr=Mock(side_effect=[[], [], [NS(text="暖暖薑")], [], [], [], [NS(text="暖暖薑")]]),
            _icon=lambda f, k, *a: False if k == TAIL else True,
        )
        ls_pad = LandscapeSale(reader_pad, np.zeros((2400, 3840, 3), np.uint8))
        self.assertEqual(ls_pad.transaction_item(), GINGER)

        # 3. F.69: 備援尺度出現非美味尾巴異名衝突，但圖示已確認為非美味尾巴 => 放行並標記 relaxed_conflict
        reader_conflict = NS(
            names=names_map,
            ocr=Mock(side_effect=[[], [], [NS(text="暖暖薑")], [], [NS(text="窩心洋芋")]]),
            _icon=lambda f, k, *a: False if k == TAIL else True,
        )
        ls_conflict = LandscapeSale(reader_conflict, np.zeros((2400, 3840, 3), np.uint8))
        self.assertEqual(ls_conflict.transaction_item(), GINGER)
        self.assertEqual(ls_conflict.checks.get("name_status"), "relaxed_conflict")
        self.assertEqual(ls_conflict.checks.get("ocr_name_status"), "conflict")
        self.assertFalse(ls_conflict.checks.get("tail"))

        # 4. 圖示不匹配 => 拒絕且標記 icon_mismatch
        reader_bad_icon = NS(
            names=names_map,
            ocr=Mock(side_effect=[[], [], [NS(text="暖暖薑")], [], [NS(text="暖暖薑")]]),
            _icon=lambda f, k, *a: False,
        )
        ls_bad_icon = LandscapeSale(reader_bad_icon, np.zeros((2400, 3840, 3), np.uint8))
        self.assertIsNone(ls_bad_icon.transaction_item())
        self.assertEqual(ls_bad_icon._item_failure_reason(None), "出售視窗食材圖示與名稱不符")

        # 5. 美味尾巴（名稱或圖示衝突）=> 絕對拒絕且標記禁售美味尾巴
        reader_tail = NS(
            names=names_map,
            ocr=Mock(side_effect=[[NS(text="美味尾巴")]]),
            _icon=lambda f, k, *a: True,
        )
        ls_tail = LandscapeSale(reader_tail, np.zeros((2400, 3840, 3), np.uint8))
        self.assertEqual(ls_tail.transaction_item(), TAIL)
        self.assertEqual(ls_tail._item_failure_reason(TAIL), "禁售食材美味尾巴攔截")

    def test_cell_key_fallback_supports_dense_stroke_missing_half_scale(self):
        names_map = {"暖暖薑": GINGER, "美味尾巴": TAIL}
        reader = NS(
            names=names_map,
            ocr=Mock(side_effect=[[], [NS(text="暖暖薑", x=10)], [NS(text="暖暖薑", x=10)]]),
            _icon=lambda f, k, *a: False if k == TAIL else True,
        )
        ls = LandscapeSale(reader, np.zeros((2400, 3840, 3), np.uint8))
        self.assertEqual(ls._cell_key(1445, []), GINGER)


class V28cSaleFlowResilienceTests(unittest.TestCase):
    """驗證 1->11 操作、暫時缺讀有界重觀察、跨事件失敗保留／有界退避與成交後解除。"""

    def build(self, phase="ITEM", kind="A", **overrides):
        self.row = event(
            kind=kind,
            phase=phase,
            failed_drop=(kind == "A"),
            skill_blocked=(kind == "B"),
            sale_item=GINGER,
            before_count=54,
            before_used=800,
            before_capacity=800,
        )
        self.row.update(overrides)
        self.e = FakeEngine(self.row)
        self.e.cycle_id = "run-v28c"
        self.e.io.adapter.landscape = True
        self.e._record_screen = Mock()
        self.e.io.record = Mock()
        self.flow = SaleFlow(self.e, FakeReader(None))

    def step(self, first_scr, second_scr=None, view=PAGE):
        self.flow.reader.screen = Mock(side_effect=[first_scr, second_scr or first_scr])
        return self.flow.step(self.row, "f1", view, "f2", view)

    def test_transient_unverified_name_reobserves_then_completes_1_to_11_sale(self):
        self.build("ITEM")
        transient = SaleScreen(
            "CONFIRM",
            {"cancel": CANCEL},
            reason="出售視窗食材名稱未辨識、數量模板未核實，僅可取消",
            checks={"name_status": "unrecognized", "tail_icon_probe": False, "start": 0, "quantity": 1, "held": 54},
        )
        # 第 1 次短暫未讀出名稱：不盲按取消，有界重觀察
        msg1 = self.step(transient)
        self.assertIn("重新擷取新畫面確認", msg1)
        self.assertEqual(self.e.io.taps, [])
        self.assertEqual(self.row["sale_phase"], "ITEM")
        self.assertEqual(self.row["item_verify_looks"], 1)

        # 下一步新畫面穩定讀出暖暖薑數量 1 -> 按一次 +10 -> 延遲一拍不重送 -> 確認 11 提交 -> 回執成交 -> 回營
        msg2 = self.step(make_preview(1, GINGER, held=54))
        self.assertIn("+10", msg2)
        self.assertEqual(self.e.io.taps, [(*PLUS, False)])
        self.assertEqual(self.row["expected_quantity"], 11)

        # 畫面延遲仍為 1 時不得重複按 +10
        self.step(make_preview(1, GINGER, held=54))
        self.assertEqual(self.e.io.taps, [(*PLUS, False)])

        # 確認為 11 後提交出售
        msg_commit = self.step(make_preview(11, GINGER, held=54))
        self.assertIn("已提交出售 11 個", msg_commit)
        self.assertIn("已送出待核實成交", msg_commit)
        self.assertEqual(self.e.io.taps[-1], (*COMMIT, True))

        # 收到遊戲回執核實成交，回營後結案並可建立後續新滿包事件
        msg_ok = self.step(SaleScreen("RECEIPT", {"ok": (1920, 1596)}))
        self.assertIn("已核實成交", msg_ok)
        self.step( make_inventory(("greengrasssoybeans", 53), (GINGER, 43), used=789) )
        self.step(SaleScreen("CAMP"), view=CAMP)
        self.assertEqual(self.row["resolution_status"], "RESOLVED")
        self.assertIsNone(self.e.account["cmd_ingredient_blocked"])
        self.assertNotIn("last_sale_failure", self.e.account)

        # 後續再次正常滿包，可建立新事件
        self.e.io.notify = lambda k: "submitted"
        Engine._bag(self.e, EventStep("BAG_A", reason="再次滿包"), "frame", failed_drop=True)
        new_eid = self.e.account["cmd_ingredient_blocked"]
        self.assertIsNotNone(new_eid)
        self.assertNotEqual(new_eid, self.row["event_id"])

    def test_tail_or_conflict_cancels_immediately_without_extra_looks(self):
        for bad_checks in (
            {"name": TAIL, "name_status": "tail_name", "tail": True, "start": 0, "quantity": 1, "held": 54},
            {"name_status": "tail_icon_conflict", "tail": True, "start": 0, "quantity": 1, "held": 54},
            {"name_status": "conflict", "start": 0, "quantity": 1, "held": 54},
            {"name": GINGER, "name_status": "icon_mismatch", "icon": False, "start": 0, "quantity": 1, "held": 54},
        ):
            self.build("ITEM")
            bad_scr = SaleScreen("CONFIRM", {"cancel": CANCEL}, reason="核對失敗", checks=bad_checks)
            self.step(bad_scr)
            self.assertEqual(self.e.io.taps, [(*CANCEL, False)])
            self.assertEqual(self.row["sale_phase"], "RETURN")

    def test_repeated_cancellation_preserves_failure_and_applies_bounded_backoff_until_resolved(self):
        self.build("ITEM")
        transient = SaleScreen(
            "CONFIRM",
            {"cancel": CANCEL},
            reason="出售視窗食材名稱未辨識未核實，僅可取消",
            checks={"name_status": "unrecognized", "tail_icon_probe": False, "start": 0, "quantity": 1, "held": 54},
        )
        # 模擬連續 SALE_CONSECUTIVE_FAILURE_LIMIT 次事件因同一未核實條件取消回營
        account = None
        for idx in range(SALE_CONSECUTIVE_FAILURE_LIMIT):
            if idx == 0:
                account = self.e.account
            else:
                eid = f"A-{idx+1}"
                row = event(kind="A", phase="ITEM", failed_drop=True, sale_item=GINGER,
                            before_count=54, before_used=800, before_capacity=800)
                row["event_id"] = eid
                account["bag_events"][eid] = row
                account["cmd_ingredient_blocked"] = eid
                self.row = row
                self.e.account = account
            for _ in range(ITEM_VERIFY_LOOKS):
                self.step(transient)
            self.step(transient)  # 超過重觀察上限後按取消
            self.assertEqual(self.row["sale_phase"], "RETURN")
            self.assertIsNotNone(self.row.get("sale_cancel_detail"))
            self.step(SaleScreen("CAMP"), view=CAMP)

        failure = account.get("last_sale_failure")
        self.assertIsNotNone(failure)
        self.assertEqual(failure["candidate_item"], GINGER)
        self.assertEqual(failure["consecutive_count"], SALE_CONSECUTIVE_FAILURE_LIMIT)
        self.assertIsNotNone(failure["retry_after"])

        # 退避期間若立即再開 OPEN 事件，會安全略過無效重開且不延長計數
        eid_backoff = "A-backoff"
        row_b = event(kind="A", phase="OPEN", failed_drop=True)
        row_b["event_id"] = eid_backoff
        account["bag_events"][eid_backoff] = row_b
        account["cmd_ingredient_blocked"] = eid_backoff
        self.row = row_b
        msg_skip = self.step(SaleScreen("CAMP", {"menu": (1920, 2276)}), view=CAMP)
        self.assertIn("有界退避", msg_skip)
        self.assertEqual(self.row["sale_phase"], "RETURN")
        self.step(SaleScreen("CAMP"), view=CAMP)
        self.assertEqual(account["last_sale_failure"]["consecutive_count"], SALE_CONSECUTIVE_FAILURE_LIMIT)

        # 退避時間到期後不轉為永久禁售，可正常打開營地選單重試
        account["last_sale_failure"]["retry_after"] = (
            datetime.now(guard.TZ) - timedelta(seconds=1)
        ).isoformat(timespec="milliseconds")
        eid_retry = "A-retry"
        row_r = event(kind="A", phase="OPEN", failed_drop=True)
        row_r["event_id"] = eid_retry
        account["bag_events"][eid_retry] = row_r
        account["cmd_ingredient_blocked"] = eid_retry
        self.row = row_r
        self.e.io.taps.clear()
        self.step(SaleScreen("CAMP", {"menu": (1920, 2276)}), view=CAMP)
        self.assertEqual(self.e.io.taps, [(1920, 2276, False)])
        self.assertEqual(self.row["sale_phase"], "MENU")


if __name__ == "__main__":
    unittest.main()
