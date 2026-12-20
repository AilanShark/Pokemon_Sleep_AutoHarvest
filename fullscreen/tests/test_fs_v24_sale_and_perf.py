"""FullScreen v24 (#3～#7) 販售安全修正、中斷放行、取消封鎖上限、OCR 強化與效能優化測試。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import patrol_guard as guard
import sleep_cmd
import sleep_loop
from sleep_events import EventStep
from sleep_loop import Engine, FrameChanged, RUNTIME_KEEP_RUNS, BAG_BLOCK_RETRY_SECONDS
from sleep_sale import InventoryItem, SaleReader, SaleScreen
from sleep_sale_flow import IN_BAG_RETRY_LIMIT, SALE_CYCLE_LIMIT, SALE_HOURLY_LIMIT, SaleFlow
from sleep_sale_landscape import LandscapeSale, read_landscape
from sleep_vision import Target
from test_v17z_sale_and_restart import CAMP, FakeEngine, FakeReader, PAGE, event

BAG_SAMPLE_163428 = ROOT / "patrol_data/datasets/fullscreen_sale_20261203/sources/MuMu-20261204-163428-342.png"
SORTED = dict(
    buttons={"back": (1372, 2294), "sort": (2213, 2295), "order": (2538, 2296)},
    capacity=(800, 800),
    at_top=True,
    sort_label="持有數",
    descending=True,
)


def make_cell(key, count, x=1445, y=1844):
    return InventoryItem(key, count, (x, y))


class V24CommitRollbackAndExitCheckTests(unittest.TestCase):
    """#3：按出售前 input_not_sent 正確退回 QUANTITY＋退出包包前二次核對總數與個別數量。"""

    def _make_fs_flow(self, row_overrides=None):
        row = event(kind="A", phase="QUANTITY", failed_drop=True, sale_item="greengrasscorn",
                    before_used=800, before_capacity=800, before_count=60, expected_quantity=11)
        if row_overrides:
            row.update(row_overrides)
        e = FakeEngine(row)
        e.io.adapter.landscape = True
        e.cycle_id = "run-v24"
        e._record_screen = lambda msg: None
        reader = FakeReader(SaleScreen("CAMP"))
        flow = SaleFlow(e, reader)
        return e, flow, reader

    def test_commit_input_not_sent_rolls_back_to_quantity_not_confirm(self):
        e, flow, reader = self._make_fs_flow()
        confirm = SaleScreen(
            "CONFIRM",
            {"commit": (2198, 2018), "cancel": (1634, 2018)},
            selected_item="greengrasscorn",
            quantity=11,
            quantity_max=60,
            remaining=49,
        )
        reader.current = confirm

        orig_tap = e.io.tap_native

        def fail_before_send(*args, **kwargs):
            raise FrameChanged("最後畫面核對逾時（模擬電腦卡頓）")

        e.io.tap_native = fail_before_send
        with self.assertRaises(FrameChanged):
            flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)

        row = e.account["bag_events"]["A-1"]
        # 關鍵：退回原 phase（QUANTITY），而非 CONFIRM
        self.assertEqual(row["sale_phase"], "QUANTITY")
        self.assertFalse(row["sale_budget_reserved"])
        self.assertEqual(row["sale_submission_status"], "NOT_SUBMITTED")

        # 下一步畫面恢復正常時，應直接點「出售」而非「取消」
        e.io.tap_native = orig_tap
        msg = flow.step(row, "f1", PAGE, "f2", PAGE)
        self.assertIn("已提交出售 11 個", msg)
        self.assertEqual(e.io.taps, [(2198, 2018, True)])
        self.assertEqual(row["sale_phase"], "VERIFY")
        self.assertEqual(row["sale_submission_status"], "SUBMITTED")

    def test_exit_bag_confirms_decreased_total_and_item_then_exits(self):
        e, flow, reader = self._make_fs_flow({
            "sale_phase": "RETURN",
            "sale_submission_status": "CONFIRMED",
            "sale_budget_reserved": True,
            "return_path": [],
        })
        reader.current = SaleScreen(
            "INVENTORY",
            **dict(
                SORTED,
                capacity=(789, 800),
                cells=(make_cell("honey", 57, 1445), make_cell("greengrasscorn", 49, 1757)),
            ),
        )
        flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)
        row = e.account["bag_events"]["A-1"]
        check = row.get("post_exit_check")
        self.assertTrue(row.get("post_exit_checked") and check)
        self.assertEqual((check["used"], check["capacity"], check["after_count"]), (789, 800, 49))
        # 核對減少無誤後正常按返回退出包包
        self.assertEqual(e.io.taps, [(1372, 2294, False)])

    def test_exit_bag_still_full_and_unchanged_retries_in_bag_up_to_limit(self):
        # F.69 (2026-12-17): 停用留在包包內重開新事件（IN_BAG_RETRY_LIMIT = 0），售後即使顯示 800/800 仍一律按返回退出包包回營。
        e, flow, reader = self._make_fs_flow({
            "sale_phase": "RETURN",
            "sale_submission_status": "CONFIRMED",
            "sale_budget_reserved": True,
            "return_path": [],
        })
        reader.current = SaleScreen(
            "INVENTORY",
            **dict(
                SORTED,
                capacity=(800, 800),
                cells=(make_cell("greengrasscorn", 60, 1445), make_cell("honey", 57, 1757)),
            ),
        )
        msg = flow.step(e.account["bag_events"]["A-1"], "f1", PAGE, "f2", PAGE)
        self.assertIn("關閉食材包包並返回營地", msg)
        self.assertEqual(e.io.taps, [(1372, 2294, False)])
        self.assertEqual(e.account["cmd_ingredient_blocked"], "A-1")
        self.assertTrue(e.account["bag_events"]["A-1"]["post_exit_checked"])


class V24SaleInterruptionTests(unittest.TestCase):
    """#4：販售途中放行斷線、標題、時區／跨日、官方通知，同時阻擋一般 generic_notice。"""

    def _make_engine(self, *, interruption=None, reentry=None, generic=None, menu_notice=None):
        e = Engine.__new__(Engine)
        e.cycle_id = "run-v24"
        e.events = SimpleNamespace(
            interruption=lambda f: interruption,
            reentry=lambda f: reentry,
            generic_notice=lambda f: generic,
            menu_notice=lambda f, allow_ocr=True: menu_notice,
        )
        e._social_open = lambda: False
        e._record_screen = lambda msg: None
        e.handled = []
        e.exits = []
        e._interruptions = lambda f1, f2, bc, cp=None, **kw: (e.handled.append(kw) or "INTERRUPT_HANDLED")
        e._exit_page = lambda f, step, reader: e.exits.append(step.result)
        return e

    def test_fast_path_handles_timezone_and_menu_notice(self):
        tz = EventStep("RECOVER_TAP", (1920, 1500), reason="時區變更", result="TIMEZONE_NOTICE", native=True)
        e = self._make_engine(interruption=tz)
        res = e._sale_interruption("f1", "f2", False, {}, fast_only=True)
        self.assertEqual(res, "INTERRUPT_HANDLED")
        self.assertFalse(e.handled[0]["allow_generic"])

        mn = EventStep("RECOVER_TAP", (1920, 2000), reason="關閉活動通知", result="MENU_NOTICE", native=True)
        e2 = self._make_engine(menu_notice=mn)
        res2 = e2._sale_interruption("f1", "f2", False, {}, fast_only=True)
        self.assertIn("活動通知", res2)
        self.assertEqual(e2.exits, ["MENU_NOTICE"])

    def test_unknown_screen_allows_reentry_and_title_notice_but_blocks_generic_receipt_ok(self):
        net = EventStep("RECOVER_TAP", (1920, 1500), reason="網路錯誤", result="NETWORK_NOTICE", native=True)
        e = self._make_engine(reentry=net)
        self.assertEqual(e._sale_interruption("f1", "f2", False, {}, fast_only=False), "INTERRUPT_HANDLED")

        title_err = EventStep("RECOVER_TAP", (1920, 1500), reason="001100", result="GAME_NOTICE_TITLE", native=True)
        e2 = self._make_engine(generic=title_err)
        self.assertEqual(e2._sale_interruption("f1", "f2", False, {}, fast_only=False), "INTERRUPT_HANDLED")

        # 模擬販售回執 OK 被 generic_notice 誤判為 GAME_NOTICE：必須被擋下不得放行！
        receipt_ok = EventStep("RECOVER_TAP", (1920, 1596), reason="一般提示", result="GAME_NOTICE", native=True)
        e3 = self._make_engine(generic=receipt_ok)
        self.assertIsNone(e3._sale_interruption("f1", "f2", False, {}, fast_only=False))
        self.assertEqual(e3.handled, [])

    def test_saleflow_unknown_delegates_to_sale_interruption(self):
        row = event(kind="A", phase="MENU", failed_drop=True)
        e = FakeEngine(row)
        e.io.adapter.landscape = True
        e.cycle_id = "run-v24"
        called = []
        e._sale_interruption = lambda f1, f2, bc, cp, fast_only=False: (called.append(fast_only) or "REENTRY_OK")
        flow = SaleFlow(e, FakeReader(SaleScreen("UNKNOWN")))
        res = flow.step(row, "f1", PAGE, "f2", PAGE)
        self.assertEqual(res, "REENTRY_OK")
        self.assertEqual(called, [False])


class V24LimitsAndOcrTests(unittest.TestCase):
    """#5（取消封鎖與上限）與 #6（清單格切字合併／雙縮放容錯／排序標題拼接／實機截圖驗證）。"""

    def test_no_block_and_no_cap_constants(self):
        self.assertEqual(BAG_BLOCK_RETRY_SECONDS, 0.0)
        self.assertIsNone(SALE_HOURLY_LIMIT)
        self.assertIsNone(SALE_CYCLE_LIMIT)
        # v24e (2026-12-05): 版本日期已推進至 2026-12-05-fullscreen-v24e，改檢核 -fullscreen-v24 系列標記
        self.assertIn("-fullscreen-v35", sleep_cmd.PROGRAM_VERSION)
        self.assertFalse(Engine._space_check_refused({"bag_events": {"A-1": {"full_check": True, "space_before_sale": True,
                                                                            "available_space": {"at": guard.now()}}}}))
        self.assertFalse(Engine._prior_helper_blocked({"prior_helper_blocks": {"helper": guard.now()}}, "helper"))

    def test_cell_key_fragment_merge_and_dual_scale_fallback(self):
        frame = np.zeros((2400, 3840, 3), dtype=np.uint8)
        reader = SaleReader(ocr=lambda img: [])
        ls = LandscapeSale(reader, frame)
        ls.identify = lambda texts, x, y, size: "softpotato" if "窩心洋芋" in texts else None

        # 同列字元被切碎：["窩", "心洋芋"] 依 x 合併後辨識成功
        lines = [
            SimpleNamespace(text="窩", x=100, y=880, w=30, h=30),
            SimpleNamespace(text="心洋芋", x=132, y=880, w=80, h=30),
        ]
        self.assertEqual(ls._cell_key(1445, lines), "softpotato")

        # 首輪全錯字時，改用 0.5x / 0.75x 雙縮放容錯，兩者一致才採信
        calls = iter([
            [SimpleNamespace(text="窩心洋芋", x=10, y=10, w=50, h=20)],
            [SimpleNamespace(text="窩心洋芋", x=10, y=10, w=50, h=20)],
        ])
        ls.reader = SaleReader(ocr=lambda img: next(calls))
        self.assertEqual(ls._cell_key(1445, [SimpleNamespace(text="寫心洋", x=110, y=880, w=70, h=30)]), "softpotato")

        # 兩次縮放結果不一致時仍拒絕
        calls2 = iter([
            [SimpleNamespace(text="窩心洋芋", x=10, y=10, w=50, h=20)],
            [SimpleNamespace(text="萌綠玉米", x=10, y=10, w=50, h=20)],
        ])
        ls.reader = SaleReader(ocr=lambda img: next(calls2))
        self.assertIsNone(ls._cell_key(1445, [SimpleNamespace(text="不明", x=110, y=880, w=70, h=30)]))

    def test_split_sort_heading_joined_before_matching(self):
        frame = np.zeros((2400, 3840, 3), dtype=np.uint8)
        inv_lines = [
            SimpleNamespace(text="800/800", x=450, y=60, w=120, h=30),
            SimpleNamespace(text="排序", x=40, y=390, w=80, h=30),
            SimpleNamespace(text="按名稱", x=180, y=390, w=120, h=30),
        ]
        foot_lines = [SimpleNamespace(text="名稱", x=20, y=20, w=80, h=30)]
        calls = iter([inv_lines, foot_lines])
        ls = LandscapeSale(SaleReader(ocr=lambda img: next(calls)), frame)
        ls.matches = lambda key, flip=False: key in ("full", "descending") and not flip
        screen = ls.inventory()
        self.assertEqual(screen.sort_label, "名稱")
        self.assertTrue(screen.descending)

    @unittest.skipUnless(BAG_SAMPLE_163428.exists(), "缺少 2026-12-04 16:34:28 實機包包截圖")
    def test_real_163428_bag_screenshot_reads_capacity_and_top_row(self):
        data = np.fromfile(str(BAG_SAMPLE_163428), dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        screen = read_landscape(SaleReader(), frame, camp_ready=False)
        self.assertEqual(screen.kind, "INVENTORY")
        self.assertEqual(screen.capacity, (800, 800))
        self.assertEqual(screen.sort_label, "持有數")
        self.assertTrue(screen.descending)
        self.assertGreaterEqual(len(screen.cells), 2)
        self.assertEqual((screen.cells[0].key, screen.cells[0].count), ("greengrasscorn", 60))
        self.assertEqual((screen.cells[1].key, screen.cells[1].count), ("honey", 57))


class V24PerformanceTests(unittest.TestCase):
    """#7：runtime.json 瘦身＋緊湊格式、before_harvest 減少重複存檔、DISMISS 同一步直通 OPEN。"""

    def test_runtime_keep_runs_and_compact_json(self):
        self.assertEqual(RUNTIME_KEEP_RUNS, 3)
        with tempfile.TemporaryDirectory() as tmp:
            rt = Path(tmp) / "runtime.json"
            other = Path(tmp) / "other.json"
            payload = {"a": 1, "b": {"c": [1, 2, 3]}}
            guard.atomic_json(rt, payload)
            guard.atomic_json(other, payload)
            rt_text = rt.read_text(encoding="utf-8")
            other_text = other.read_text(encoding="utf-8")
            self.assertNotIn("\n  ", rt_text)
            self.assertIn("\n  ", other_text)
            self.assertEqual(json.loads(rt_text), payload)

    def test_dismiss_in_camp_opens_menu_in_same_step(self):
        row = event(kind="A", phase="DISMISS", failed_drop=True)
        e = FakeEngine(row)
        e.io.adapter.landscape = True
        e.cycle_id = "run-v24"
        flow = SaleFlow(e, FakeReader(SaleScreen("CAMP", {"menu": (1920, 2276)})))
        flow.step(row, "f1", CAMP, "f2", CAMP)
        # 不需多等一步：DISMISS 直接轉 OPEN 並同一步點選單進入 MENU
        self.assertEqual(e.io.taps, [(1920, 2276, False)])
        self.assertEqual(row["sale_phase"], "MENU")

    def test_before_harvest_skips_disk_write_for_tiny_shift(self):
        e = Engine.__new__(Engine)
        e.alternate_touch = False
        e.deferred_view = None
        e.recent_view = None
        e.harvest_observation = None
        t_old = Target("berry", "figy", (2000, 1200))
        t_tiny = Target("berry", "figy", (2005, 1204))     # 距離 ~6.4 px <= 18 px
        t_far = Target("berry", "figy", (2035, 1200))      # 距離 35 px > 18 px
        e.planned_target = t_old
        e._guard_manual_page = lambda *a: None
        e._guard_geometry = lambda *a: None

        old_view = SimpleNamespace(camp=True, targets=[t_old], unresolved_bubbles=(), reframe_bubbles=())
        e.vision = SimpleNamespace(inspect=lambda f: e._next_view)
        e.io = SimpleNamespace(evidence=mock.Mock(return_value="fresh.png"))
        e._same_harvest = lambda target, old, view: view.targets[0]
        e._collect_stationary = lambda old, view: True
        e._remember_drops = lambda f, v: None
        e._track = lambda cur, cp, view: None
        e._world = lambda cur, cp: (0, 0)

        state_cp = {"intent": {"track": "trk-1", "status": "PLANNED"}, "tracks": [{"id": "trk-1"}]}
        writes = []

        @contextmanager
        def fake_update():
            writes.append(1)
            yield {}, state_cp, {}, {}

        e._update = fake_update
        e._state = lambda: ({}, state_cp, {})

        # 微小位移（<= 18 px）：不應重存 fresh PNG 也不應重寫 runtime.json
        e.harvest_observation = ("f0", old_view, t_old, "src.png", "trk-1")
        e._next_view = SimpleNamespace(camp=True, targets=[t_tiny], unresolved_bubbles=(), reframe_bubbles=())
        pt = e.before_harvest("f0", "f1")
        self.assertEqual(pt, (2005, 1204))
        self.assertEqual(e.io.evidence.call_count, 0)
        self.assertEqual(len(writes), 0)

        # 較大位移（> 18 px）：仍應重存 fresh PNG 與更新意圖
        e.harvest_observation = ("f0", old_view, t_old, "src.png", "trk-1")
        e._next_view = SimpleNamespace(camp=True, targets=[t_far], unresolved_bubbles=(), reframe_bubbles=())
        pt2 = e.before_harvest("f0", "f2")
        self.assertEqual(pt2, (2035, 1200))
        self.assertEqual(e.io.evidence.call_count, 1)
        self.assertEqual(len(writes), 1)

    def test_v24d_preflight_reuses_anchor_and_stops_unmatchable_old_tracks(self):
        # v24d (18:13 夜景 STALE_FRAME 自主修復)：
        # 1. 預檢錨點內不重讀磁碟 PNG、不重跑歷史 SIFT，直接以 anchor 對位＋delta 推算；
        # 2. 跨光線時段連續對位失敗達 UNLOCATED_REGISTER_MISS_LIMIT 次後即略過重複 SIFT。
        e = Engine.__new__(Engine)
        ref = SimpleNamespace(camp=True)
        anchor_v = SimpleNamespace(camp=True)
        fresh_v = SimpleNamespace(camp=True)
        e.registrations = {(id(ref), id(anchor_v)): (ref, anchor_v, (10.0, -20.0))}
        e.unlocated_misses = {}
        e._preflight_anchor = (anchor_v, fresh_v, (2.0, 3.0))
        e._source_view_cached = lambda src: ref
        e._source_view = mock.Mock(side_effect=AssertionError("預檢內不應重讀磁碟 PNG"))
        e._source_point = lambda trk, r: (500.0, 600.0)
        e.vision = SimpleNamespace(register=mock.Mock(side_effect=AssertionError("預檢內不應重跑歷史 SIFT")))

        trk = {"unlocated": True, "source": "old-dusk.png"}
        pt = e._project_track(trk, {}, fresh_v)
        self.assertEqual(pt, (512.0, 583.0))

        # 離開預檢後，若跨光線連續失敗達上限，不再呼叫 _source_view 或 register
        e._preflight_anchor = None
        e.registrations.clear()
        calls = {"src": 0, "reg": 0}
        e._source_view = lambda src: (calls.__setitem__("src", calls["src"] + 1) or ref)
        e.vision = SimpleNamespace(register=lambda a, b: (calls.__setitem__("reg", calls["reg"] + 1) or None))
        for _ in range(sleep_loop.UNLOCATED_REGISTER_MISS_LIMIT + 3):
            v_new = SimpleNamespace(camp=True)
            self.assertIsNone(e._project_track(trk, {}, v_new))
        self.assertEqual(calls["src"], sleep_loop.UNLOCATED_REGISTER_MISS_LIMIT)
        self.assertEqual(calls["reg"], sleep_loop.UNLOCATED_REGISTER_MISS_LIMIT)


if __name__ == "__main__":
    unittest.main()
