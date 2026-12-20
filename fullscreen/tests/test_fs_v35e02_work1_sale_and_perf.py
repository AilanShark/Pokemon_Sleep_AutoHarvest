"""v35e-02 (F.69) 工作一滿包單筆出售、非美味尾巴辨識放寬、社群研究銜接與原定效能修復專項測試。"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parents[1] if ROOT.parent.name == "backup" else ROOT
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import patrol_guard as guard
import sleep_loop
from sleep_loop import Engine, FrameChanged
from sleep_sale import (
    NON_TAIL_SENTINEL,
    SALE_QTY,
    TAIL_KEY,
    InventoryItem,
    SaleReader,
    SaleScreen,
    is_tail_text,
    is_valid_non_tail_key,
)
from sleep_sale_flow import IN_BAG_RETRY_LIMIT, SaleFlow
from sleep_sale_landscape import LandscapeSale
from sleep_vision import Target
import test_fs_v28d_overcap_sale as overcap


class F69NonTailRelaxationAndMorningReplayTests(unittest.TestCase):
    """涵蓋 2026/12/17 05:50～08:07 實機異常原圖重播、多尺度名稱衝突放寬與美味尾巴硬性禁售。"""

    def test_tail_text_and_valid_key_guards(self):
        for tail_word in ("美味尾巴", "尾巴", "尾", "おいしいシッポ", "シッポ", "slowpoketail", "Slowpoke Tail"):
            self.assertTrue(is_tail_text(tail_word), tail_word)
        reader = SaleReader()
        for zh_name, key in reader.names.items():
            if key != TAIL_KEY:
                self.assertFalse(is_tail_text(zh_name), f"非尾巴食材誤判為尾巴文字: {zh_name} ({key})")
                self.assertTrue(is_valid_non_tail_key(key))
        self.assertTrue(is_valid_non_tail_key(NON_TAIL_SENTINEL))
        self.assertFalse(is_valid_non_tail_key(TAIL_KEY))
        self.assertFalse(is_valid_non_tail_key(""))
        self.assertFalse(is_valid_non_tail_key(None))

    def test_verify_non_tail_icon_distinguishes_all_19_non_tail_from_slowpoketail(self):
        reader = SaleReader()
        tail_sample = ROOT / "patrol_data/datasets/fullscreen_sale_20261203/sources/slowpoketail.png"
        potato_modal = ROOT / "patrol_data/datasets/fullscreen_sale_20261203/sources/softpotato_54_1_20261204.png"
        self.assertTrue(tail_sample.is_file() and potato_modal.is_file())

        potato_img = cv2.imdecode(np.fromfile(potato_modal, np.uint8), cv2.IMREAD_COLOR)
        sizes = LandscapeSale(reader, potato_img)._icon_sizes(153)
        box = (1920 - 153, 600 - 153, 1920 + 153, 600 + 153)
        matched, info = reader.verify_non_tail_icon(
            potato_img, box, sizes, preferred_keys=["softpotato"]
        )
        self.assertEqual(matched, "softpotato")
        self.assertFalse(info["tail_blocked"])
        self.assertLess(info["best_score"], 0.045)
        self.assertGreaterEqual(info["tail_score"], 0.065)

        # 將出售視窗中央圖示貼換為美味尾巴圖示：必須 100% 觸發 tail_blocked 攔截！
        tail_rgba = cv2.imdecode(np.fromfile(tail_sample, np.uint8), cv2.IMREAD_UNCHANGED)
        fake_tail_modal = potato_img.copy()
        fake_tail_modal[447:753, 1767:2073] = 255
        resized_tail = cv2.resize(tail_rgba, (184, 184), interpolation=cv2.INTER_AREA)
        y0, x0 = 600 - 92, 1920 - 92
        if resized_tail.shape[2] == 4:
            alpha = (resized_tail[:, :, 3:4].astype(np.float32)) / 255.0
            roi = fake_tail_modal[y0:y0 + 184, x0:x0 + 184].astype(np.float32)
            fake_tail_modal[y0:y0 + 184, x0:x0 + 184] = np.uint8(
                roi * (1.0 - alpha) + resized_tail[:, :, :3].astype(np.float32) * alpha
            )
        else:
            fake_tail_modal[y0:y0 + 184, x0:x0 + 184] = resized_tail[:, :, :3]
        matched_t, info_t = reader.verify_non_tail_icon(
            fake_tail_modal, box, sizes, preferred_keys=["softpotato"]
        )
        self.assertTrue(info_t["tail_blocked"])
        self.assertEqual(matched_t, TAIL_KEY)

        ls_fake_tail = LandscapeSale(reader, fake_tail_modal).transaction()
        self.assertEqual(set(ls_fake_tail.buttons), {"cancel"})

    def test_unknown_ocr_name_with_verified_non_tail_icon_allows_sale_of_11(self):
        """即使精確食材名稱 OCR 完全切碎為未知字（無尾巴字樣），只要圖示正向確認非尾巴且數量核實為 11，仍允許出售。"""
        potato_modal = ROOT / "patrol_data/datasets/fullscreen_sale_20261203/sources/softpotato_54_1_20261204.png"
        frame = cv2.imdecode(np.fromfile(potato_modal, np.uint8), cv2.IMREAD_COLOR)
        reader = SaleReader(ocr=lambda crop: [NS(text="氵羊芛", x=10)])
        scr = LandscapeSale(reader, frame).transaction()
        self.assertEqual(scr.kind, "QUANTITY")
        self.assertEqual(scr.selected_item, "softpotato")
        self.assertEqual((scr.quantity, scr.quantity_max, scr.remaining), (1, 54, 53))
        self.assertEqual(set(scr.buttons), {"cancel", "plus10"})

    def test_20261217_morning_live_failure_screenshots_replay_to_quantity_plus10(self):
        """重播 2026/12/17 05:50 (A 類) 與 07:44、08:07 (B 類) 實機取消原圖，確認新版均成功通過核對並開放 +10。"""
        shots_dir = PROJECT_ROOT / "patrol_data/runs/2026-12-17/cmd-054523-f7ae6ab4/screenshots"
        if not shots_dir.is_dir():
            self.skipTest("缺少 2026-12-17 cmd-054523-f7ae6ab4 實機原圖目錄")
        reader = SaleReader()

        # 清單頁原圖：驗證 800/800、持有數降冪、首格選取 softpotato
        for inv_sha in (
            "699d06f11dbbd94568d346e83f3029ab9d4e8ec68c5bd22cfe5d2e9373a0bc96",
            "ce9ebaa7adbb5bacfd657293a7ae70e4b996ecd3b723129daef639695d6faa71",
            "cd3bf195243c961aee21f029da1545f2c8767f6fad588d82cfb61ab8a89b5009",
        ):
            p = shots_dir / f"{inv_sha}.png"
            if not p.is_file():
                continue
            raw = p.read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), inv_sha)
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            inv = reader.screen(im)
            self.assertEqual(inv.kind, "INVENTORY")
            self.assertEqual(inv.capacity, (800, 800))
            self.assertTrue(inv.descending)
            self.assertEqual(inv.cells[0].key, "softpotato")

        # 出售視窗原圖（舊版因多尺度讀值衝突取消）：新版均須回傳 QUANTITY、softpotato、數量 1、開放 plus10
        modal_shas = (
            "ef4d58d2fdd82288f7901579a330f6c2be5cd7d44156d5fcc3b857122c57e103",
            "426b8d983b2a294eabe30530335234c23d81a9b16d5ef9187d945ebbceffaa5a",
            "2ddae79e3c792696c97206283c4c3d228eec56af813c720637c98da4d9662046",
            "57daf4d2badba2ab5af12fa05e9417ec119caa163dc564724923d490adc0daa5",
            "930126503e8157149dcf2113cf51eda4816fc8e4a56d0ddb274ee4d99ae28952",
            "ba58ce1177952e6649e689658f4ee87f3ab353c773523ffb2126069c43bcbc60",
        )
        checked = 0
        for sha in modal_shas:
            p = shots_dir / f"{sha}.png"
            if not p.is_file():
                continue
            raw = p.read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), sha)
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            scr = reader.screen(im)
            self.assertEqual(scr.kind, "QUANTITY", sha)
            self.assertEqual(scr.selected_item, "softpotato", sha)
            self.assertEqual(scr.quantity, 1, sha)
            self.assertGreaterEqual(scr.quantity_max or 0, SALE_QTY, sha)
            self.assertEqual(scr.remaining, (scr.quantity_max or 0) - 1, sha)
            self.assertEqual(set(scr.buttons), {"cancel", "plus10"}, sha)
            self.assertFalse((scr.checks or {}).get("tail"), sha)
            checked += 1
        self.assertEqual(checked, 6)


class F69SingleSaleSocialAndTrackReleaseTests(overcap._V28dFlowBase):
    """涵蓋單筆 11 個後必回營、並列最高選取、B 類同幫手重觸發、社群研究排程銜接、未決交易保護與舊退避相容。"""

    def test_in_bag_retry_disabled_and_tied_holdings_follow_screen_order_skipping_tail(self):
        self.assertEqual(IN_BAG_RETRY_LIMIT, 0)
        e, flow, reader = self.make_flow()
        e.account["bag_events"]["A-v28d"]["sale_phase"] = "SORT"
        # 美味尾巴與兩種非尾巴並列 54：跳過第一格尾巴，依畫面由左至右選取第二格 softpotato，不改動排序
        msg = self.run_step(
            e, flow, reader,
            overcap.inv_screen([(TAIL_KEY, 54), ("softpotato", 54), ("greengrasscorn", 54)], used=800, cap=800),
        )
        self.assertIn("美味尾巴（不出售）", msg)
        self.assertEqual(e.account["bag_events"]["A-v28d"]["sale_item"], "softpotato")
        self.assertEqual(e.io.taps[-1], (1757, 1844, False))

    def test_unread_badge_and_sentinel_item_sync_count_from_modal_and_sell_11(self):
        """清單格為 NON_TAIL_SENTINEL 且徽章未讀出 (-1) 時，於出售視窗核實非尾巴品項與持有數 >= 11 後正常出售 11 個。"""
        e, flow, reader = self.make_flow()
        e.account["bag_events"]["A-v28d"]["sale_phase"] = "SORT"
        cells = (InventoryItem(NON_TAIL_SENTINEL, -1, (1445, 1844)),)
        inv = SaleScreen(
            "INVENTORY", {"back": overcap.BACK, "sort": (2213, 2295), "order": (2538, 2296)},
            capacity=(800, 800), at_top=True, cells=cells, sort_label="持有數", descending=True,
        )
        self.run_step(e, flow, reader, inv)
        self.assertEqual(e.account["bag_events"]["A-v28d"]["sale_item"], NON_TAIL_SENTINEL)
        self.assertEqual(e.account["bag_events"]["A-v28d"]["before_count"], -1)

        # 出售視窗雙幀核實為 softpotato、持有 62、起始數量 1 -> 同步品項與 before_count=62 並按一次 +10
        self.run_step(e, flow, reader, overcap.qty_screen("softpotato", 1, 62))
        row = e.account["bag_events"]["A-v28d"]
        self.assertEqual(row["sale_item"], "softpotato")
        self.assertEqual(row["before_count"], 62)
        self.assertEqual(row["expected_quantity"], 11)
        self.run_step(e, flow, reader, overcap.qty_screen("softpotato", 11, 62))
        self.run_step(e, flow, reader, SaleScreen("RECEIPT", {"ok": overcap.OK_BTN}))
        self.run_step(e, flow, reader, SaleScreen("RECEIPT", {"ok": overcap.OK_BTN}))
        self.run_step(e, flow, reader, overcap.inv_screen([("softpotato", 51)], used=789, cap=800))
        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": overcap.MENU_BTN}))
        self.assertEqual(row["resolution_status"], "RESOLVED")
        self.assertEqual(row["total_sold_quantity"], 11)

    def test_ground_track_attempts_and_b_class_same_helper_allow_repeated_independent_rounds(self):
        """超額需多趟回營單筆出售時釋放 A 類食材 attempts 占用，且同一幫手可再次獨立觸發 B 類主技能受阻出售、不追蹤原幫手。"""
        # 1) A 類地面食材 track 已達 attempts=2 觸發出售 -> 成交結案後 attempts 退回 1，允許回營後若仍超額再次點取觸發下一趟
        e, flow, reader = self.make_flow(eid="A-over")
        e.cp["tracks"] = [{"id": "trk-ing-1", "kind": "ingredient", "label": "honey", "attempts": 2, "possible_prior_ids": ["old"]}]
        row_a = e.account["bag_events"]["A-over"]
        row_a["sale_phase"] = "SORT"
        row_a["original_target_evidence"] = {"track": "trk-ing-1", "kind": "ingredient", "label": "honey", "point": [500, 600]}
        self.run_step(e, flow, reader, overcap.inv_screen([("honey", 65)], used=830, cap=800), eid="A-over")
        self.complete_one_tx_in_bag(e, flow, reader, item="honey", held=65, eid="A-over")
        self.run_step(e, flow, reader, overcap.inv_screen([("honey", 54)], used=819, cap=800), eid="A-over")
        self.assertEqual(e.io.taps[-1], (overcap.BACK[0], overcap.BACK[1], False))
        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": overcap.MENU_BTN}), eid="A-over")
        self.assertEqual(e.cp["tracks"][0]["attempts"], 1)
        self.assertTrue(row_a["still_full_after_single_sale"])

        # 2) B 類同一隻幫手（赫拉克羅斯）觸發出售與回營：不設定 retry_event 追蹤原幫手，且原軌跡標記 SKILL_BLOCKED_RESOLVED 不鎖死後續自然巡場
        e_b, flow_b, reader_b = self.make_flow(eid="B-hera1", kind="B")
        e_b.cp["tracks"] = [{"id": "trk-hera", "kind": "help", "label": "heracross", "attempts": 1, "state": "UNKNOWN"}]
        e_b.cp["retry_event"] = "B-hera1"
        row_b = e_b.account["bag_events"]["B-hera1"]
        row_b.update(
            sale_phase="SORT",
            skill_blocked=True,
            failed_drop=False,
            original_target_evidence={"track": "trk-hera", "kind": "help", "label": "heracross", "point": [1200, 1100]},
        )
        self.run_step(e_b, flow_b, reader_b, overcap.inv_screen([("softpotato", 62)], used=815, cap=800), eid="B-hera1")
        self.complete_one_tx_in_bag(e_b, flow_b, reader_b, item="softpotato", held=62, eid="B-hera1")
        self.run_step(e_b, flow_b, reader_b, overcap.inv_screen([("softpotato", 51)], used=804, cap=800), eid="B-hera1")
        self.run_step(e_b, flow_b, reader_b, SaleScreen("CAMP", {"menu": overcap.MENU_BTN}), eid="B-hera1")
        self.assertEqual(row_b["resolution_status"], "RESOLVED")
        self.assertEqual(row_b["skill_followup"], "NORMAL_PATROL_NO_TARGETED_RETRY")
        self.assertNotIn("retry_event", e_b.cp)
        self.assertEqual(e_b.cp["tracks"][0]["state"], "SKILL_BLOCKED_RESOLVED")
        self.assertIsNone(e_b.account["active_bag_event_id"])

    def test_due_social_research_runs_immediately_after_single_sale_or_safe_cancel_from_menu(self):
        """5.1 & 5.2：出售期間社群研究到期時，無論單筆成交後仍滿包或因安全條件取消，退出包包至主選單即優先銜接社群研究；未決交易則絕不旁路。"""
        # Case A: 820/800 售出 11 個仍為 809/800 超額，退出包包至 MENU 時社群研究已到期 -> 不連賣第二筆，直接啟動社群研究
        e, flow, reader = self.make_flow(eid="A-soc1")
        e.run = {"social_due": False, "social_result": None}
        e.account["social_schedule"] = {"last_success_slot": "2026-12-17T04:00:00+08:00"}
        e.events = NS(social=Mock())
        social_calls = []
        e._social = lambda f1, first, f2, view, r, cp: (social_calls.append((r.get("social_slot"), cp.get("social_phase"))) or "已於主選單啟動到期社群研究")
        orig_update = e._update
        from contextlib import contextmanager
        @contextmanager
        def full_update():
            yield e.run, e.cp, e.account, None
        e._update = full_update
        e._state = lambda: (e.run, e.cp, e.account)

        e.account["bag_events"]["A-soc1"]["sale_phase"] = "SORT"
        with patch.object(guard, "now", return_value="2026-12-17T08:05:00.000+08:00"):
            self.run_step(e, flow, reader, overcap.inv_screen([("honey", 65)], used=820, cap=800), eid="A-soc1")
            self.complete_one_tx_in_bag(e, flow, reader, item="honey", held=65, eid="A-soc1")
            # INVENTORY (809/800 仍超額) -> 按 BACK 退出包包
            self.run_step(e, flow, reader, overcap.inv_screen([("honey", 54)], used=809, cap=800), eid="A-soc1")
            self.assertEqual(e.io.taps[-1], (overcap.BACK[0], overcap.BACK[1], False))
            # 退出至 MENU -> 直接結案本次單筆出售並交棒給到期社群研究 08:00！
            note = self.run_step(e, flow, reader, SaleScreen("MENU", {"close": (1920, 2294)}), eid="A-soc1")
        self.assertEqual(note, "已於主選單啟動到期社群研究")
        self.assertEqual(len(social_calls), 1)
        self.assertEqual(social_calls[0], ("2026-12-17T08:00:00+08:00", "MENU"))
        self.assertIsNone(e.account["cmd_ingredient_blocked"])
        self.assertEqual(e.account["bag_events"]["A-soc1"]["resolution_status"], "RESOLVED")

        # Case B: 因只有美味尾巴而安全取消出售，退出至 MENU 時有到期社群研究 -> 安全結案 SKIPPED 並執行到期社群研究
        e2, flow2, reader2 = self.make_flow(eid="A-soc-cancel")
        e2.run = {"social_due": False, "social_result": None}
        e2.account["social_schedule"] = {"last_success_slot": "2026-12-17T04:00:00+08:00"}
        e2.events = NS(social=Mock())
        social_calls_2 = []
        e2._social = lambda f1, first, f2, view, r, cp: (social_calls_2.append(cp.get("social_phase")) or "取消後啟動到期社群研究")
        @contextmanager
        def full_update_2():
            yield e2.run, e2.cp, e2.account, None
        e2._update = full_update_2
        e2._state = lambda: (e2.run, e2.cp, e2.account)
        e2.account["bag_events"]["A-soc-cancel"]["sale_phase"] = "SORT"
        with patch.object(guard, "now", return_value="2026-12-17T08:10:00.000+08:00"):
            self.run_step(e2, flow2, reader2, overcap.inv_screen([(TAIL_KEY, 80)], used=800, cap=800), eid="A-soc-cancel")
            note2 = self.run_step(e2, flow2, reader2, SaleScreen("MENU", {"close": (1920, 2294)}), eid="A-soc-cancel")
        self.assertEqual(note2, "取消後啟動到期社群研究")
        self.assertEqual(social_calls_2, ["MENU"])
        self.assertEqual(e2.account["bag_events"]["A-soc-cancel"]["resolution_status"], "SKIPPED")

        # Case C: 未決交易（SUBMITTED / SALE_UNCERTAIN）期間即使社群研究到期，亦絕不旁路查帳去跑社群研究
        e3, flow3, reader3 = self.make_flow(eid="A-uncertain")
        e3.run = {"social_due": False}
        e3.account["social_schedule"] = {"last_success_slot": "2026-12-17T04:00:00+08:00"}
        e3.events = NS(social=Mock())
        e3._social = Mock(side_effect=AssertionError("未決交易不得旁路執行社群研究"))
        row3 = e3.account["bag_events"]["A-uncertain"]
        row3.update(sale_phase="RETURN", sale_submission_status="SUBMITTED", sale_budget_reserved=True, sale_quantity=11)
        msg3 = self.run_step(e3, flow3, reader3, SaleScreen("MENU", {"bag": overcap.BAG_BTN}), eid="A-uncertain")
        self.assertIn("不重送出售", msg3)
        self.assertEqual(row3["sale_phase"], "AUDIT")
        e3._social.assert_not_called()

    def test_legacy_multiscale_conflict_backoff_ignored_while_tail_backoff_respected(self):
        e, flow, _ = self.make_flow()
        e.account["last_sale_failure"] = {
            "reason": "出售視窗食材名稱多尺度讀值衝突未核實，僅可取消（未出售）",
            "consecutive_count": 12,
            "retry_after": "2099-01-01T00:00:00.000+08:00",
        }
        self.assertIsNone(flow._failure_backoff_info())

        e.account["last_sale_failure"] = {
            "reason": "禁售食材美味尾巴攔截（未出售）",
            "consecutive_count": 3,
            "retry_after": "2099-01-01T00:00:00.000+08:00",
        }
        self.assertIsNotNone(flow._failure_backoff_info())


class F69ArchiveAndYieldPerfFixesTests(unittest.TestCase):
    """驗證 ISS-124 runtime.json 舊循環歸檔瘦身與 FS528-YIELD 底部未歸屬氣泡防假陽性讓位。"""

    def test_archive_old_runs_prunes_closed_bag_event_runs_while_keeping_open_and_recent(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "runtime.json"
            runs = {}
            for i in range(1, 11):
                rid = f"cmd-20261217-0{i:05d}"
                runs[rid] = {
                    "run_id": rid,
                    "status": "ACTIVE" if i == 10 else "COMPLETED",
                    "started_at": f"2026-12-17T{i:02d}:00:00.000+08:00",
                    "completed_at": None if i == 10 else f"2026-12-17T{i:02d}:20:00.000+08:00",
                }
            state = {
                "schema_version": 1,
                "sessions": {"s1": {"active_run": "cmd-20261217-000010"}},
                "accounts": {
                    "main-account": {
                        "active_bag_event_id": "B-open",
                        "bag_events": {
                            # 已結案的舊事件引用 000001..000005：不應再阻止這些已完成舊循環歸檔
                            **{
                                f"A-closed-{i}": {
                                    "event_id": f"A-closed-{i}",
                                    "run_id": f"cmd-20261217-0{i:05d}",
                                    "sale_submission_status": "CONFIRMED",
                                    "resolution_status": "RESOLVED",
                                    "resolved_at": "2026-12-17T01:00:00.000+08:00",
                                }
                                for i in range(1, 6)
                            },
                            # 尚未結案事件引用 000006：必須保留於線上 runs 不得歸檔
                            "B-open": {
                                "event_id": "B-open",
                                "run_id": "cmd-20261217-000006",
                                "sale_phase": "VERIFY",
                                "sale_submission_status": "SUBMITTED",
                                "resolved_at": None,
                            },
                        },
                    }
                },
                "runs": runs,
            }
            archive_dir = Path(tmp) / "runs_archive"
            archived = sleep_loop.archive_old_runs(state, limit=3, archive_dir=archive_dir)
            self.assertEqual(archived, 6)  # 1, 2, 3, 4, 5, 7 歸檔；保留 6 (未結案引用) 與 8, 9, 10 (最新 3 筆含 ACTIVE)
            self.assertEqual(
                sorted(state["runs"].keys()),
                ["cmd-20261217-000006", "cmd-20261217-000008", "cmd-20261217-000009", "cmd-20261217-000010"],
            )
            archive_files = list(archive_dir.glob("runs-*.jsonl"))
            self.assertEqual(len(archive_files), 1)
            lines = [json.loads(line) for line in archive_files[0].read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 6)

    def test_before_harvest_does_not_treat_prior_unresolved_bubble_as_brand_new_yield(self):
        """FS528-YIELD：前幀已存在於 unresolved_bubbles 的底部氣泡於前檢瞬間短暫變成 help 時，不誤判為新出現氣泡而無限 new 讓位，改走既有 settled 90 秒去重。"""
        from sleep_vision import View
        drop = Target("berry", "lumberry", (240, 1701))
        e = Engine.__new__(Engine)
        e.clock = lambda: 1000.0
        e.vision_seconds = 0.0
        e.registrations = {}
        e.alternate_touch = False
        e.planned_skill_retry = None
        e._drop_fallback_over_walking = True
        e._guard_manual_page = lambda *a: None
        e._guard_geometry = lambda *a: None
        e._state = lambda: ({}, {}, {})
        e._eligible = lambda t, *a: True
        e._remember_drops = lambda *a: None
        e._collect_stationary = lambda *a: True
        e._same_harvest = lambda target, old, view: target if target.kind == "berry" else Target("help", "helper", (1900, 1810), (1900, 1780))
        e._fallback_yielded = lambda t: True  # 該處已在 90 秒視窗內讓位過一次
        e.io = NS(adapter=NS(landscape=True), owns_input=True, manual_wait=False)

        # v35e-03: the real View keeps labels in unresolved_bubbles and the
        # positions in unresolved_bubble_points (the test once mixed the two).
        old = View(True, (drop,), True, unresolved_bubbles=("help",),
                   unresolved_bubble_points=(("help", (1900, 1780)),))
        fresh_hit = Target("help", "helper", (1905, 1810), (1902, 1782))
        fresh = View(True, (drop, fresh_hit), True)
        fresh._stationary_ref_id = id(old)
        fresh.stage_timing = {"fast_preflight": True}
        e.vision = NS(inspect_stationary_reuse=lambda f, o: fresh)
        f0 = object()
        e.planned_target = drop
        e.harvest_observation = (f0, old, drop, "ev.png", "tid")

        # 因 (1902, 1782) 對應前幀已存在的 unresolved_bubbles ("help", (1900, 1780))，且 _fallback_yielded 為 True（90s 內已讓過），不再拋出 DROP_YIELD new！
        self.assertEqual(e.before_harvest(f0, "f1"), drop.point)

        # 反之：若前檢真的出現一顆前幀完全不存在的全新高優先氣泡 (900, 900)，仍 100% 依 F.39 立即拋出 FrameChanged 讓位！
        brand_new = View(True, (drop, Target("help", "helper", (900, 950), (900, 900))), True)
        brand_new._stationary_ref_id = id(old)
        brand_new.stage_timing = {"fast_preflight": True}
        e.vision = NS(inspect_stationary_reuse=lambda f, o: brand_new)
        e.planned_target = drop
        e.harvest_observation = (f0, old, drop, "ev.png", "tid")
        with self.assertRaisesRegex(FrameChanged, "出現優先度更高的目標"):
            e.before_harvest(f0, "f1")

    def test_before_harvest_label_only_unresolved_bubbles_never_crash(self):
        """v35e-03：2026-12-18 五次 ValueError（too many values to unpack）的實況形狀。

        前幀 unresolved_bubbles 只含種類字串、沒有 unresolved_bubble_points 時，
        不得拆包當機；全新高優先氣泡仍照 F.39 讓位，不因此放行補收。"""
        from sleep_vision import View
        drop = Target("berry", "lumberry", (240, 1701))
        e = Engine.__new__(Engine)
        e.clock = lambda: 1000.0
        e.vision_seconds = 0.0
        e.registrations = {}
        e.alternate_touch = False
        e.planned_skill_retry = None
        e._drop_fallback_over_walking = True
        e._guard_manual_page = lambda *a: None
        e._guard_geometry = lambda *a: None
        e._state = lambda: ({}, {}, {})
        e._eligible = lambda t, *a: True
        e._remember_drops = lambda *a: None
        e._collect_stationary = lambda *a: True
        e._same_harvest = lambda target, old, view: target if target.kind == "berry" else None
        e._fallback_yielded = lambda t: False
        e.io = NS(adapter=NS(landscape=True), owns_input=True, manual_wait=False)
        old = View(True, (drop,), True, unresolved_bubbles=("help", "help"))
        brand_new = View(True, (drop, Target("help", "helper", (900, 950), (900, 900))), True)
        brand_new._stationary_ref_id = id(old)
        brand_new.stage_timing = {"fast_preflight": True}
        e.vision = NS(inspect_stationary_reuse=lambda f, o: brand_new)
        f0 = object()
        e.planned_target = drop
        e.harvest_observation = (f0, old, drop, "ev.png", "tid")
        with self.assertRaisesRegex(FrameChanged, "出現優先度更高的目標"):
            e.before_harvest(f0, "f1")

    def test_before_harvest_keeps_full_inspect_for_pureoil_and_reuses_other_drops(self):
        """pureoil 採集前檢須維持完整 vision.inspect()（保留 sleep_oil_site.verify 草葉遮擋重新定位），其他一般掉落物才啟用靜止重用。"""
        from sleep_vision import View
        oil_target = Target("ingredient", "pureoil", (2145, 1671))
        berry_target = Target("berry", "lumberry", (240, 1701))

        def make_engine():
            e = Engine.__new__(Engine)
            e.vision_seconds = 0.0
            e.registrations = {}
            e.alternate_touch = False
            e.planned_skill_retry = None
            e._drop_fallback_over_walking = False
            e._guard_manual_page = lambda *a: None
            e._guard_geometry = lambda *a: None
            e._registered_shift = lambda *a: (0.0, 0.0)
            e._state = lambda: ({}, {}, {})
            e._remember_drops = lambda *a: None
            e._collect_stationary = lambda *a: True
            e.io = NS(adapter=NS(landscape=True), owns_input=True, manual_wait=False)
            return e

        # 1) pureoil -> 強制呼叫完整 vision.inspect()，絕不進入 inspect_stationary_reuse()
        calls_oil = []
        old_oil = View(True, (oil_target,), True)
        fresh_oil = View(True, (oil_target,), True)
        e1 = make_engine()
        e1._same_harvest = lambda t, o, v: oil_target
        e1.vision = NS(
            inspect=lambda f: (calls_oil.append(("inspect", f)) or fresh_oil),
            inspect_stationary_reuse=lambda f, o: (calls_oil.append(("reuse", f)) or fresh_oil),
        )
        f0 = object()
        e1.planned_target = oil_target
        e1.harvest_observation = (f0, old_oil, oil_target, "ev.png", "tid")
        self.assertEqual(e1.before_harvest(f0, "f1"), oil_target.point)
        self.assertEqual(calls_oil, [("inspect", "f1")])

        # 2) 其他非 pureoil 掉落物（如 lumberry）-> 維持走 inspect_stationary_reuse() 加速
        calls_berry = []
        old_berry = View(True, (berry_target,), True)
        fresh_berry = View(True, (berry_target,), True)
        fresh_berry._stationary_ref_id = id(old_berry)
        e2 = make_engine()
        e2._same_harvest = lambda t, o, v: berry_target
        e2.vision = NS(
            inspect=lambda f: (calls_berry.append(("inspect", f)) or fresh_berry),
            inspect_stationary_reuse=lambda f, o: (calls_berry.append(("reuse", f)) or fresh_berry),
        )
        e2.planned_target = berry_target
        e2.harvest_observation = (f0, old_berry, berry_target, "ev.png", "tid2")
        self.assertEqual(e2.before_harvest(f0, "f1"), berry_target.point)
        self.assertEqual(calls_berry, [("reuse", "f1")])


if __name__ == "__main__":
    unittest.main()
