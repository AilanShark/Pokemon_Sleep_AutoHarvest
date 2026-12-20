"""v23c (user STEER 2026-12-04 07:38; live 07:33:07-07:35:56): a full
ingredient bag must open the sale flow when ground ingredients will not go in.

Live sequence: the tap at 07:33:07 showed a GRAY 800/800 badge (the tap filled
the last free slots, scale 1.1 pop-in) and the pile stayed; five more taps on
the same pile bounced back. The old check only knew the red badge at one fixed
scale and kept no memory between taps, so no event was ever opened.
"""
from pathlib import Path
import sys
import time
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace as Obj
from unittest.mock import patch

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools")]
import patrol_guard as guard
import sleep_full_hud
from sleep_full_hud import DATA, badge_state, full_hud
from sleep_vision import Target
import test_sleep_loop as base
from test_v17z_sale_and_restart import FakeEngine, FakeReader, cell, event, CAMP, PAGE, SORTED
from sleep_sale import SaleScreen
from sleep_sale_flow import SaleFlow

LIVE = DATA / "live_badges"


def live(name):
    frame = np.zeros((2400, 3840, 3), np.uint8)
    frame[200:560, 1000:1900] = cv2.imdecode(np.fromfile(str(LIVE / (name + ".png")), np.uint8), cv2.IMREAD_COLOR)
    return frame


def video(name):
    frame = np.zeros((2400, 3840, 3), np.uint8)
    frame[250:485, 1150:1980] = cv2.imdecode(np.fromfile(str(DATA / (name + ".png")), np.uint8), cv2.IMREAD_COLOR)
    return frame


class BadgeReading(unittest.TestCase):
    def test_live_and_video_badges(self):
        expected = {
            "gray_800_20261204_073307": "gray",        # 07:33:07, the tap filled the bag (scale 1.1)
            "red_800_20261204_064749": "red",          # 06:47:49, refused tap that did open A
            "red_800_popin_20261204_060554": "red",    # badge still sliding in over the rank capsule
            "gray_768_20261203_221727": "space",
            "gray_797_20261204_003725": "space",
            "gray_798_20261204_012237": "space",
            "none_20261204_073306": None,
        }
        for name, state in expected.items():
            self.assertEqual(badge_state(live(name)), state, name)
        self.assertEqual(badge_state(video("full")), "red")
        self.assertEqual(badge_state(video("covered")), "red")   # "0/800" in red, "80" behind the potato
        self.assertEqual(badge_state(video("space")), "space")   # 790/800
        self.assertIsNone(badge_state(video("normal")))
        # v23d 使用者提供之卡比獸等級下方 800/800 滿額指示參考圖
        user_ref = cv2.imdecode(np.fromfile(str(DATA / "sources/MuMu-20261204-155204-090.png"), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(badge_state(user_ref), "red")
        self.assertTrue(full_hud(video("full")))
        self.assertFalse(full_hud(live("gray_800_20261204_073307")))
        self.assertIsNone(badge_state(video("full")[:100]))


class GroundTaps(unittest.TestCase):
    """Real Engine.step() with a fake phone; badge reading scripted per call
    (before, first and second post-tap frame)."""

    def setUp(self):
        self.case = base.EngineTests("test_reject_stale_frame_never_consumes_allowance")
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        phone = base.FakePhone()
        phone.adapter = Obj(landscape=True)
        phone.native_for = lambda f: f
        phone.notify = lambda kind: "submitted"
        phone.last_input_at = time.monotonic()
        self.case.phone = phone
        self.case.engine = self.case.make_engine()
        self.engine, self.phone = self.case.engine, phone
        self.case.data["accounts"].setdefault(self.engine.account, {"identity_status": "VERIFIED"})
        self.badges = []
        patcher = patch.object(sleep_full_hud, "badge_state", lambda native: self.badges.pop(0) if self.badges else None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def account(self):
        return self.case.data["accounts"][self.engine.account]

    def ground(self):
        return self.case.run_state()["cmd_checkpoint"].get("ground_full") or {}

    def opened(self):
        eid = self.account().get("cmd_ingredient_blocked")
        return self.account()["bag_events"][eid] if eid else None

    def stay(self, *foods):
        self.phone.frame = base.scene(*foods)
        self.phone.next_scene = base.scene(*foods)

    def test_gray_800_badge_opens_sale_immediately(self):
        leek = Target("ingredient", "largeleek", (620, 1450))
        self.stay(leek)
        self.engine.start()
        self.badges = [None, "gray", None]                  # 灰字 800/800 滿額指示即觸發
        message = self.engine.step()
        self.assertIn("800/800", message)
        row = self.opened()
        self.assertTrue(row and row["failed_drop"] and row["full_check"])
        self.assertEqual(row["sale_phase"], "DISMISS")
        self.assertEqual(self.ground(), {})

    def test_single_bounce_without_any_badge_opens_sale(self):
        leek = Target("ingredient", "largeleek", (620, 1450))
        self.stay(leek)
        self.engine.start()
        message = self.engine.step()
        self.assertIn("彈回原位（1 次）", message)
        row = self.opened()
        self.assertTrue(row and row["failed_drop"] and row["full_check"])
        self.assertEqual(row["sale_phase"], "DISMISS")
        self.assertEqual(len(self.phone.taps), 1)

    def test_flying_ingredient_then_bounce_caught_on_first_tap(self):
        # 模擬單顆食材剛點擊時飛離地面（前兩幀地面為空），等到 3.8 秒後才彈回原位。
        leek = Target("ingredient", "largeleek", (620, 1450))
        empty = base.scene()
        bounced = base.scene(leek)
        self.phone.frame = base.scene(leek)
        self.engine.start()
        post_frames = [empty, empty, bounced, bounced]
        orig_capture = self.phone.capture

        def scripted_capture():
            if self.phone.taps and post_frames:
                self.phone.frame = post_frames.pop(0)
            return orig_capture()

        self.phone.capture = scripted_capture
        message = self.engine.step()
        self.assertIn("彈回原位（1 次）", message)
        row = self.opened()
        self.assertTrue(row and row["failed_drop"] and row["full_check"])

    def test_red_badge_opens_direct_sale_immediately(self):
        honey = Target("ingredient", "honey", (620, 1450))
        self.stay(honey)
        self.engine.start()
        self.badges = [None, "red", None]
        self.assertIn("紅色滿額指示", self.engine.step())
        self.assertFalse(self.opened()["full_check"])

    def test_camp_screen_800_badge_alone_does_not_open_a_sale(self):
        # 保存的紅色滿額原圖沒有本次拒收證據，單獨出現時不得打開出售。
        user_ref = cv2.imdecode(np.fromfile(str(DATA / "sources/MuMu-20261204-155204-090.png"), np.uint8), cv2.IMREAD_COLOR)
        self.phone.frame = base.scene()
        self.engine.start()
        self.phone.native_for = lambda f: user_ref
        with patch.object(sleep_full_hud, "badge_state", wraps=badge_state), patch.object(self.engine, "_social_due", return_value=None):
            self.engine.step()
        self.assertIsNone(self.opened())

    def test_count_below_800_never_opens(self):
        leek = Target("ingredient", "largeleek", (620, 1450))
        self.stay(leek)
        self.engine.start()
        self.badges = [None, "space", None]                 # e.g. 797/800: 仍有空間
        self.engine.step()
        self.assertEqual(self.ground(), {})
        self.assertIsNone(self.opened())

    def test_last_slot_filled_with_an_identical_overlapping_item_does_not_sell(self):
        self.stay(Target("ingredient", "largeleek", (620,1450)))
        self.engine.start()
        self.badges = ["space", "gray", "gray"]
        self.engine.step()
        self.assertIsNone(self.opened())

    def test_item_taken_with_gray_800_keeps_collecting(self):
        leek = Target("ingredient", "largeleek", (620, 1450))
        milk = Target("ingredient", "moomoomilk", (900, 1450))
        self.phone.frame = base.scene(leek, milk)
        self.phone.next_scene = base.scene(milk)           # 剛好裝滿顯示灰字 800/800
        self.engine.start()
        self.badges = [None, "gray", None]
        self.engine.step()
        self.assertIsNone(self.opened())

    def test_space_found_holds_unbadged_bounce(self):
        # v24 (#5): 已取消 30 分鐘封鎖，即使 5 分鐘前曾查到包包有空間，新的地面食材彈回仍立即進入販售流程。
        now = datetime.now(guard.TZ)
        self.case.data["accounts"].setdefault(self.engine.account, {})["bag_events"] = {
            "A-old": {"kind": "A", "full_check": True, "space_before_sale": True,
                      "available_space": {"used": 790, "total": 800, "at": (now - timedelta(minutes=5)).isoformat()}}}
        foods = (Target("ingredient", "largeleek", (620, 1450)), Target("ingredient", "moomoomilk", (900, 1450)))
        self.stay(*foods)
        self.engine.start()
        self.engine.step()
        row = self.opened()
        self.assertIsNotNone(row)
        self.assertTrue(row["failed_drop"] and row["full_check"])
        self.assertEqual(row["sale_phase"], "DISMISS")

    def test_new_800_badge_after_space_check_opens_sale_immediately(self):
        five_minutes_ago = (datetime.now(guard.TZ) - timedelta(minutes=5)).isoformat()
        self.case.data["accounts"].setdefault(self.engine.account, {})["bag_events"] = {
            "A-old": {"kind": "A", "full_check": True, "space_before_sale": True,
                      "available_space": {"used": 790, "total": 800, "at": five_minutes_ago}}}
        self.stay(Target("ingredient", "largeleek", (620, 1450)))
        self.engine.start()
        self.badges = [None, "gray", None]
        self.engine.step()
        row = self.opened()
        self.assertTrue(row and row["failed_drop"] and row["full_check"])
        self.assertEqual(row["sale_phase"], "DISMISS")

    def test_badge_seen_before_the_last_space_is_stale(self):
        now = datetime.now(guard.TZ)
        cp = {"ground_full": {"full_at": (now - timedelta(minutes=10)).isoformat(), "full_kind": "gray"}}
        account = {"bag_events": {"B-sold": {"available_space": {"at": (now - timedelta(minutes=2)).isoformat()}}}}
        self.assertNotIn("full_at", base.Engine._ground_state(cp, account))
        account["bag_events"]["B-sold"]["available_space"]["at"] = (now - timedelta(minutes=20)).isoformat()
        self.assertIn("full_at", base.Engine._ground_state(cp, account))


class StreakSaleNeedsFullBag(unittest.TestCase):
    def setUp(self):
        self.row = event(phase="BAG", failed_drop=True, full_check=True, sale_cycle="run")
        self.e = FakeEngine(self.row)
        self.e.io.adapter.landscape = True
        self.e.cycle_id = "run"
        self.reader = FakeReader(None)
        self.flow = SaleFlow(self.e, self.reader)

    def step(self, screen):
        self.reader.current = screen
        v = CAMP if screen.kind == "CAMP" else PAGE
        return self.flow.step(self.row, "f1", v, "f2", v)

    def test_799_is_not_sold(self):
        self.step(SaleScreen("INVENTORY", cells=(cell("pureoil", 55, 1445, 1844),), **dict(SORTED, capacity=(799, 800))))
        self.assertFalse(self.e.io.taps)
        self.assertTrue(self.row["space_before_sale"])

    def test_800_sells_the_first_non_tail(self):
        self.step(SaleScreen("INVENTORY", cells=(cell("slowpoketail", 80, 1445, 1844), cell("pureoil", 55, 1757, 1844)),
                             **dict(SORTED, capacity=(800, 800))))
        self.assertEqual(self.e.io.taps, [(1757, 1844, False)])
        self.assertEqual(self.row["sale_item"], "pureoil")


if __name__ == "__main__":
    unittest.main()
