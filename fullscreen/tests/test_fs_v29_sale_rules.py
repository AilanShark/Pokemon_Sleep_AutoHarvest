"""售後提前回營、跨版事件和營地重新收取的離線回歸。"""
import sys
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import test_fs_ground_full as ground
import test_fs_v28d_overcap_sale as cases
import test_sleep_loop as patrol
from sleep_sale import SaleScreen
from sleep_sale_flow import CAPACITY_RECHECK_SECONDS, POST_SALE_CAP_LOOKS, SaleFlow
from sleep_vision import Target


class SaleRules(cases._V28dFlowBase):
    def start_transaction(self, used):
        e, flow, reader = self.make_flow()
        row = e.account["bag_events"]["A-v28d"]
        row["sale_phase"] = "SORT"
        self.run_step(e, flow, reader, cases.inv_screen([("honey", 65)], used=used))
        self.complete_one_tx_in_bag(e, flow, reader, item="honey", held=65)
        return e, flow, reader, row

    def test_receipt_then_early_camp_audits_real_capacity_without_repeating_commit(self):
        # F.69 (2026-12-17): 單筆 11 個成交取得回執後直接回到營地時，立即結案該單筆事件恢復巡場，不再重開包包連賣第二筆。
        e, flow, reader, row = self.start_transaction(830)
        flow = SaleFlow(e, reader)
        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": cases.MENU_BTN}))
        self.assertEqual(row["sale_submission_status"], "CONFIRMED")
        self.assertEqual(row["resolution_status"], "RESOLVED")
        self.assertIsNone(e.account["cmd_ingredient_blocked"])
        self.assertEqual(len(row["transactions"]), 1)
        self.assertEqual(sum(t[:2] == cases.COMMIT for t in e.io.taps), 1)

    def test_unavailable_post_sale_readback_keeps_receipt_and_pending_audit(self):
        # F.69: 單筆成交回營即完成結案並完整保留回執，且營地空閒時不再無觸發排程主動開包包（due_capacity_recheck 為 None）。
        e, flow, reader, row = self.start_transaction(809)
        receipt = row["sale_result_evidence"]
        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": cases.MENU_BTN}))
        self.assertEqual(row["resolution_status"], "RESOLVED")
        self.assertFalse(row["verification_pending"])
        self.assertEqual((row["sale_submission_status"], row["sale_result_evidence"]), ("CONFIRMED", receipt))
        self.assertEqual(sum(t[:2] == cases.COMMIT for t in e.io.taps), 1)
        self.assertIsNone(SaleFlow.due_capacity_recheck(e.account, cases.guard.now()))

    def test_idle_dispatcher_after_restart_reads_current_capacity_without_authorizing_another_sale(self):
        # F.69: 重啟後即使存有舊版 UNVERIFIED_POST_SALE_CAPACITY 紀錄，營地空閒分派器亦不主動開包包，須待新滿包觸發。
        previous, flow, reader, row = self.start_transaction(809)
        self.run_step(previous, flow, reader, SaleScreen("CAMP", {"menu": cases.MENU_BTN}))
        receipt = row["sale_result_evidence"]
        legacy_row = deepcopy(row)
        legacy_row.update(resolution_status="UNVERIFIED_POST_SALE_CAPACITY", verification_pending=True,
                          next_capacity_check_at=cases.guard.now())
        fixture = ground.GroundTaps("test_red_badge_opens_direct_sale_immediately")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        e = fixture.engine
        fixture.account().update(bag_events={"A-v28d": legacy_row}, cmd_ingredient_blocked=None)
        e.start()
        social_idle = patch.object(e, "_social_due", return_value=None)
        social_idle.start()
        self.addCleanup(social_idle.stop)
        e.step()
        self.assertIsNone(fixture.opened())
        self.assertFalse(fixture.phone.taps)
        self.assertEqual(fixture.account()["bag_events"]["A-v28d"]["sale_result_evidence"], receipt)

    def test_unreadable_later_visit_uses_persisted_backoff_and_preserves_receipt(self):
        # F.69: start_capacity_recheck 已停用回傳 None，保留原成交回執且絕不額外送出點擊。
        e, flow, reader, row = self.start_transaction(809)
        self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": cases.MENU_BTN}))
        receipt = row["sale_result_evidence"]
        due = cases.guard.now()
        self.assertIsNone(SaleFlow.due_capacity_recheck(e.account, due))
        self.assertIsNone(SaleFlow.start_capacity_recheck(e, row["event_id"], due))
        self.assertEqual(row["sale_result_evidence"], receipt)
        self.assertEqual(sum(t[:2] == cases.COMMIT for t in e.io.taps), 1)

    def test_legacy_badges_reobserve_but_positive_rebound_and_submitted_sale_survive(self):
        for reason in ("營地畫面辨識到食材包包紅色 800/800 滿額指示",
                       "水平連點後辨識到食材包包 800/800 滿額指示",
                       "辨識到食材包包 800/800 滿額指示", None):
            e, flow, reader = self.make_flow()
            row = e.account["bag_events"]["A-v28d"]
            row.pop("collection_block_evidence")
            row.update(sale_phase="QUANTITY", trigger_reason=reason, prompt_evidence="old-full-badge.png")
            self.run_step(e, flow, reader, cases.qty_screen("honey", 11, 65))
            self.run_step(e, flow, reader, SaleScreen("CAMP", {"menu": cases.MENU_BTN}))
            self.assertFalse(e.io.taps, reason)
            self.assertEqual(row["resolution_status"], "AWAITING_FRESH_BLOCKAGE", reason)
            self.assertTrue(row["needs_fresh_blockage"])
            e.io.notify = lambda kind: "submitted"
            patrol.Engine._bag(e, cases.EventStep("BAG_A", reason="A 類地圖食材回收受阻"), "fresh",
                               failed_drop=True)
            fresh_id = e.account["cmd_ingredient_blocked"]
            self.assertNotEqual(fresh_id, row["event_id"])
            self.assertEqual(row["superseded_by"], fresh_id)
            self.assertEqual(row["sale_submission_status"], "NOT_SUBMITTED")
        e, flow, reader = self.make_flow()
        row = e.account["bag_events"]["A-v28d"]
        row.pop("collection_block_evidence")
        row.update(sale_phase="SORT", trigger_reason="地面食材彈回原位（1 次）", prompt_evidence="old-bounce.png")
        self.run_step(e, flow, reader, cases.inv_screen([("honey", 65)], used=809))
        self.assertEqual(row["sale_phase"], "ITEM")
        row.update(sale_phase="VERIFY", trigger_reason=None, sale_budget_reserved=True,
                   sale_submission_status="SUBMITTED", sale_quantity=11)
        self.run_step(e, SaleFlow(e, reader), reader, cases.qty_screen("honey", 11, 65))
        self.assertEqual(row["sale_phase"], "AUDIT")
        self.assertEqual(sum(t[:2] == cases.COMMIT for t in e.io.taps), 0)

    def test_after_sale_dispatcher_collects_fresh_food_at_same_lap(self):
        fixture = ground.GroundTaps("test_red_badge_opens_direct_sale_immediately")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        e, phone = fixture.engine, fixture.phone
        leek = Target("ingredient", "largeleek", (620, 1450))
        fixture.stay(leek)
        e.start()
        original_cycle = e.cycle_id
        original_laps = fixture.case.run_state()["completed_laps"]
        fixture.badges = [None, "red", None]
        e.step()
        row = fixture.opened()
        self.assertEqual(row["collection_block_evidence"]["basis"], "settled_ingredient_and_badge")
        # Same engine, ledger and normal sale dispatcher; only device I/O and
        # the camera observation are simulated in this offline state test.
        reader = cases.FakeReader(None)
        e.sale_flow = SaleFlow(e, reader)
        phone.adapter.virtual = True
        phone.tap_native = lambda f, x, y, transaction=False: phone.taps.append((x, y))
        phone.next_scene = None
        for screen in (SaleScreen("CAMP", {"menu": cases.MENU_BTN}),
                       SaleScreen("MENU", {"bag": cases.BAG_BTN}),
                       cases.inv_screen([("honey", 65)], used=809), cases.qty_screen("honey", 1, 65),
                       cases.qty_screen("honey", 11, 65), SaleScreen("RECEIPT", {"ok": cases.OK_BTN}),
                       SaleScreen("RECEIPT", {"ok": cases.OK_BTN}), cases.inv_screen([("honey", 54)], used=798),
                       SaleScreen("CAMP", {"menu": cases.MENU_BTN})):
            reader.current = screen
            view = patrol.scene(camp=screen.kind == "CAMP")
            e.sale_flow.step(fixture.opened(), view, view, view, view)
        self.assertIsNone(fixture.opened())
        self.assertEqual(fixture.account()["bag_events"][row["event_id"]]["available_space"]["used"], 798)
        self.assertTrue(e.zoom_pending)
        def verified_camera(*_):
            with e._update() as (_, cp, __, ___):
                cp["zoom_required"] = False
            e.zoom_pending = False
            return "離線鏡頭已核對"
        milk = Target("ingredient", "moomoomilk", (910, 1540))
        phone.frame, phone.next_scene = patrol.scene(milk), patrol.scene()
        e.recent_view = None
        with patch.object(e, "_confirm_camp_zoom", side_effect=verified_camera):
            e.step()
        fixture.badges = [None, "space", None]
        e.step()
        self.assertIn(milk.point, phone.taps)
        cp = fixture.case.run_state()["cmd_checkpoint"]
        self.assertEqual(cp["last_target"]["label"], "moomoomilk")
        self.assertIn(next(t["state"] for t in cp["tracks"] if t["label"] == "moomoomilk"),
                      ("VACATED", "COLLECTED", "DEPARTED"))
        self.assertEqual((e.cycle_id, fixture.case.run_state()["completed_laps"]), (original_cycle, original_laps))
