"""FullScreen v24e 整合回歸測試：工作一（通知與出售）、工作二（連點與殘留補收）、工作三（移動幫手精度與加速前檢）。"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import patrol_guard as guard
import sleep_cmd as cmd
import sleep_geometry as geo
import sleep_loop as loop
from sleep_loop import Engine, walking_bubble_present
from sleep_vision import Target, View, Vision, as_canvas


class _DummyControls:
    def poll(self):
        return None

    def wait(self, _seconds):
        return None


def _make_phone():
    p = cmd.Phone.__new__(cmd.Phone)
    p.controls = _DummyControls()
    p.records = []
    p.record = lambda msg: p.records.append(msg)
    return p


class TestWork1NotificationAndSale(unittest.TestCase):
    """工作一：uid=0(root) 降權送出通知、非 root 直送、防舊通知假陽性、降權失敗安全拒賣。"""

    def test_root_adbd_drops_to_uid_2000_and_confirms_notification(self):
        phone = _make_phone()
        calls = []
        posted = {"active": False, "stamp": 1000}

        def fake_adb(*args, **kwargs):
            calls.append(args)
            if args == ("shell", "id", "-u"):
                return "0"
            if args[:4] == ("shell", "/data/adb/ksu/bin/busybox", "setuidgid", "2000") and args[4:] == ("id", "-u"):
                return "2000"
            if args == ("shell", "cmd", "notification", "list"):
                return "0|com.android.shell|2020|PMSleep_A|2000" if posted["active"] else ""
            if args[:4] == ("shell", "/data/adb/ksu/bin/busybox", "setuidgid", "2000") and args[4:7] == ("cmd", "notification", "post"):
                posted["active"] = True
                posted["stamp"] += 500
                return ""
            if args[:4] == ("shell", "cmd", "notification", "get"):
                return f"mCreationTimeMs=1000\nmUpdateTimeMs={posted['stamp']}\nwhen={posted['stamp']}/{posted['stamp']}"
            raise AssertionError(f"非預期 ADB 呼叫：{args}")

        with patch.object(guard, "adb", side_effect=fake_adb):
            self.assertEqual(phone.notify("A"), "submitted")
            # 第二次同標籤覆寫：時間戳有更新，仍須確認成功且重用已快取的降權前綴
            self.assertEqual(phone.notify("A"), "submitted")
            # notify_text 亦共用降權送出
            posted["active"] = False
            def fake_adb_h(*args, **kwargs):
                if args == ("shell", "cmd", "notification", "list"):
                    return "0|com.android.shell|2020|PMSleep_H|2000" if posted["active"] else ""
                return fake_adb(*args, **kwargs)
            with patch.object(guard, "adb", side_effect=fake_adb_h):
                self.assertEqual(phone.notify_text("PMSleep_H", "測試涵蓋"), "submitted")
        self.assertTrue(any(c[1:4] == ("/data/adb/ksu/bin/busybox", "setuidgid", "2000") and c[4:7] == ("cmd", "notification", "post") for c in calls))

    def test_non_root_device_posts_directly_without_busybox(self):
        phone = _make_phone()
        posted = {"ok": False}

        def fake_adb(*args, **kwargs):
            if args == ("shell", "id", "-u"):
                return "2000"
            if args == ("shell", "cmd", "notification", "list"):
                return "0|com.android.shell|2020|PMSleep_B|2000" if posted["ok"] else ""
            if args[:4] == ("shell", "cmd", "notification", "post"):
                posted["ok"] = True
                return ""
            raise AssertionError(f"非 root 裝置不應呼叫降權工具：{args}")

        with patch.object(guard, "adb", side_effect=fake_adb):
            self.assertEqual(phone.notify("B"), "submitted")

    def test_stale_residual_notification_is_rejected_not_false_positive(self):
        """模擬 12-04 21:50 隱藏假陽性：清單殘留舊 PMSleep_A 且 post 被靜默丟棄時，時間戳未更新須判失敗。"""
        phone = _make_phone()

        def fake_adb(*args, **kwargs):
            if args == ("shell", "id", "-u"):
                return "2000"
            if args == ("shell", "cmd", "notification", "list"):
                return "0|com.android.shell|2020|PMSleep_A|2000"
            if args[:4] == ("shell", "cmd", "notification", "get"):
                # 永遠維持同一個陳舊時間戳（模擬 post 被靜默丟棄）
                return "mCreationTimeMs=1796400000000\nmUpdateTimeMs=1796400000000\nwhen=1796400000000/1796400000000"
            if args[:4] == ("shell", "cmd", "notification", "post"):
                return ""
            raise AssertionError(f"未預期指令：{args}")

        with patch.object(guard, "adb", side_effect=fake_adb):
            self.assertEqual(phone.notify("A"), "failed")
        self.assertTrue(any("時間戳未更新" in r for r in phone.records))

    def test_root_without_dropper_fails_safely_and_blocks_sale(self):
        """uid=0 且無可用降權工具時須安全回傳 failed，不可略過通知核對強行出售。"""
        phone = _make_phone()

        def fake_adb(*args, **kwargs):
            if args == ("shell", "id", "-u"):
                return "0"
            raise guard.GuardError("not found")

        with patch.object(guard, "adb", side_effect=fake_adb):
            self.assertEqual(phone.notify("B"), "failed")
        self.assertTrue(any("NOTIFY_ROOT_UID" in r for r in phone.records))

    def test_suspend_and_game_restarted_clear_expired_pending_sweep(self):
        """修復 cmd-221944 00:32～00:44 連續 5 次 PROTECTED_REGION_UNCERTAIN 迴圈。"""
        e = Engine.__new__(Engine)
        e.patrol_since = None
        e.patrol_elapsed = 0.0
        e._auto_zoom = False
        e.io = SimpleNamespace(adapter=SimpleNamespace(landscape=True))
        e.cycle_id = None
        e.session_id = None
        e.pending_sweep = {"label": "helper", "point": [1000, 1000], "at": 0.0}
        e.start_recovery = {}
        e.suspend("PROTECTED_REGION_UNCERTAIN：逾時")
        self.assertIsNone(e.pending_sweep)

        e.pending_sweep = {"label": "helper", "point": [1000, 1000], "at": 0.0}
        e.game_restarted("遊戲閃退重開")
        self.assertIsNone(e.pending_sweep)


class TestWork2ResidualDropFallback(unittest.TestCase):
    """工作二：不可點擊之移動氣泡不得餓死同畫面殘留掉落物；未歸屬氣泡仍嚴格阻擋。"""

    def _make_minimal_engine(self):
        e = Engine.__new__(Engine)
        e.cycle_id = "c1"
        e.token = "tok"
        e.io = SimpleNamespace(
            adapter=SimpleNamespace(landscape=True),
            wait=lambda s: None,
            evidence=lambda f, lbl: f"ev-{lbl}",
            record=lambda m: None,
        )
        e.vision = SimpleNamespace(
            register=lambda a, b: (0.0, 0.0),
            motion=lambda a, b, d: "NO_MOVEMENT_CONFIRMED",
        )
        e.drop_references = {}
        e.registrations = {}
        e.bubble_clearance = {}
        e.recent_view = None
        e.deferred_view = None
        e.deferred_reason = ""
        e.walking_target = None
        e.pending_sweep = None
        e.skill_return = False
        e.skill_started = None
        e.zoom_pending = False
        e.candy_followup = None
        e.camp_hint_until = 0.0
        e.observation_baseline = None
        e.step_expected_transition = False
        e.own_transition_pending = False
        e.away_page = None
        e.sale_flow = None
        e.own_trigger = ""
        e.captured_at = time.monotonic()
        e.capture_number = 0
        e.vision_seconds = 0.0
        e.state_seconds = 0.0
        e.horizontal_checked = {"taupe_hollow": True}
        e._auto_zoom = False
        return e

    def test_walking_unmatchable_bubble_does_not_starve_stationary_residual_drop(self):
        e = self._make_minimal_engine()
        drop = Target("berry", "figyberry", (1565, 1178))
        # 三張連續畫面中幫手大幅亂跑（無法穩定對應），但殘留樹果完全靜止
        b1 = Target("help", "helper", (2600, 1500), (2600, 1300))
        b2 = Target("help", "helper", (2950, 1500), (2950, 1300))
        b3 = Target("help", "helper", (3300, 1500), (3300, 1300))
        b4 = Target("help", "helper", (3650, 1500), (3650, 1300))
        frames = [
            ("f1", View(True, (b1, drop), True, scene_key="taupe_hollow")),
            ("f2", View(True, (b2, drop), True, scene_key="taupe_hollow")),
            ("f3", View(True, (b3, drop), True, scene_key="taupe_hollow")),
            ("f4", View(True, (b4, drop), True, scene_key="taupe_hollow")),
        ]
        idx = {"i": 0}
        e._first_observation = lambda: (time.monotonic(), *frames[0])
        def next_cap(*_a):
            idx["i"] += 1
            return frames[min(idx["i"], len(frames) - 1)]
        e._capture = next_cap
        e._next_frame = lambda _s: next_cap()
        cp = {"manual_recovery": {}, "position": [0, 0], "home_position": [0, 0], "tracks": [], "pending_drops": [],
              "feet_owners": {}, "seek": None, "scene_key": "taupe_hollow", "edges": {"up": 0, "down": -400}}
        run = {"cmd_owner": "tok", "completed_laps": 0, "social_due": False, "attempts": {}, "direction_stages": [], "cmd_checkpoint": cp}
        account = {"bag_events": {}}
        e._state = lambda: (run, cp, account)
        e._expected_transition = lambda *a: False
        e._guard_patrol_pair = lambda *a: True
        e._guard_scene = lambda *a: False
        e._interruptions = lambda *a: None
        e._expire_bag_blocks = lambda *a: False
        e._lap_far_check = lambda *a: None
        e._camp_full_badge = lambda *a: None
        e._offscreen_drops = lambda *a: None
        e._remember_drops = lambda *a, **kw: None
        e._drop_locations = lambda *a: ([], [])
        e._reframe_bubble = lambda *a: None
        e._feet = lambda *a: "CLEAR"
        e._collect_stationary = lambda a, b: True
        harvested = []
        e._harvest = lambda frame, target, view, prev: harvested.append(target) or f"harvested:{target.label}"

        result = e._step_once()
        self.assertEqual(result, "harvested:figyberry")
        self.assertEqual(len(harvested), 1)
        self.assertEqual(harvested[0], drop)

    def test_unresolved_bubble_still_blocks_residual_drop_fallback(self):
        e = self._make_minimal_engine()
        drop = Target("berry", "figyberry", (1565, 1178))
        frames = [
            ("f1", View(True, (drop,), True, unresolved_bubbles=("help",), scene_key="taupe_hollow")),
            ("f2", View(True, (drop,), True, unresolved_bubbles=("help",), scene_key="taupe_hollow")),
            ("f3", View(True, (drop,), True, unresolved_bubbles=("help",), scene_key="taupe_hollow")),
            ("f4", View(True, (drop,), True, unresolved_bubbles=("help",), scene_key="taupe_hollow")),
        ]
        idx = {"i": 0}
        e._first_observation = lambda: (time.monotonic(), *frames[0])
        def next_cap(*_a):
            idx["i"] += 1
            return frames[min(idx["i"], len(frames) - 1)]
        e._capture = next_cap
        e._next_frame = lambda _s: next_cap()
        cp = {"manual_recovery": {}, "position": [0, 0], "home_position": [0, 0], "tracks": [], "pending_drops": [],
              "feet_owners": {}, "seek": None, "scene_key": "taupe_hollow", "edges": {"up": 0, "down": -400}}
        run = {"cmd_owner": "tok", "completed_laps": 0, "social_due": False, "attempts": {}, "direction_stages": [], "cmd_checkpoint": cp}
        account = {"bag_events": {}}
        e._state = lambda: (run, cp, account)
        e._expected_transition = lambda *a: False
        e._guard_patrol_pair = lambda *a: True
        e._guard_scene = lambda *a: False
        e._interruptions = lambda *a: None
        e._expire_bag_blocks = lambda *a: False
        e._lap_far_check = lambda *a: None
        e._camp_full_badge = lambda *a: None
        e._offscreen_drops = lambda *a: None
        e._remember_drops = lambda *a, **kw: None
        e._drop_locations = lambda *a: ([], [])
        e._reframe_bubble = lambda *a: None
        e._defer_collection = lambda *a: None
        e._check_feet = lambda *a: None
        e._feet = lambda *a: "CLEAR"
        e._collect_stationary = lambda a, b: True
        e._move = lambda *a, **kw: "moved"
        harvested = []
        e._harvest = lambda frame, target, view, prev: harvested.append(target) or "harvested"

        result = e._step_once()
        self.assertEqual(result, "moved")
        self.assertEqual(harvested, [])


class TestWork3MovingHelperAndFastPreflight(unittest.TestCase):
    """工作三：通用幫手移動重定位、防相鄰個體錯換、落空辨識 PRESENT 與補點、快速靜止前檢。"""

    def _engine(self):
        e = Engine.__new__(Engine)
        e.vision = SimpleNamespace()
        return e

    def test_generic_helper_walking_relocates_when_isolated(self):
        e = self._engine()
        old = Target("help", "helper", (3146, 415), (3138, 228))
        new = Target("help", "helper", (3086, 420), (3078, 232))  # 移動 60 虛擬像素（>舊 22px 上限）
        v_old = View(True, (old,), True)
        v_new = View(True, (new,), True)
        self.assertEqual(e._same_harvest(old, v_old, v_new), new)

    def test_generic_helper_pose_shift_under_same_bubble_relocates(self):
        e = self._engine()
        old = Target("help", "helper", (2500, 1600), (2500, 1400))
        new = Target("help", "helper", (2595, 1620), (2510, 1405))  # 氣泡幾乎不動、身體轉身偏移 97 px
        self.assertEqual(e._same_harvest(old, View(True, (old,), True), View(True, (new,), True)), new)

    def test_named_helper_turning_into_generic_helper_relocates_safely(self):
        """重現實機 track de9bad47：赫拉克羅斯轉身後降級為通用 helper。"""
        e = self._engine()
        old = Target("help", "heracross", (2521, 1766), (2498, 1450))
        new = Target("help", "helper", (2590, 1740), (2575, 1452))
        v_old = View(True, (old,), True, helpers=(("heracross", old.point),))
        v_new = View(True, (new,), True, helpers=())
        self.assertEqual(e._same_harvest(old, v_old, v_new), new)

    def test_two_nearby_generic_helpers_refuse_swap(self):
        """兩個通用 helper 距離 <230px 時必須拒絕對應，不可錯換個體。"""
        e = self._engine()
        old = Target("help", "helper", (2000, 1400), (2000, 1200))
        moved = Target("help", "helper", (2070, 1400), (2070, 1200))
        neighbor = Target("help", "helper", (2220, 1400), (2220, 1200))
        v_old = View(True, (old, neighbor), True)
        v_new = View(True, (moved, neighbor), True)
        self.assertIsNone(e._same_harvest(old, v_old, v_new))

    def test_walking_bubble_present_detects_missed_click_after_walk_and_turn(self):
        """落空後幫手移動 258 px 且轉身成為通用 helper，仍正確辨識為 PRESENT 並取得新位置。"""
        old = Target("help", "heracross", (2521, 1766), (2498, 1450))
        other = Target("help", "helper", (3791, 610), (3791, 440))
        moved = Target("help", "helper", (2573, 1538), (2756, 1450))
        v_before = View(True, (old, other), True)
        v_after = View(True, (moved, other), True)
        hit = walking_bubble_present(old, v_before, v_after)
        self.assertEqual(hit, moved)

        # 若目的地原本就存在另一顆氣泡，不可將別隻幫手誤認為原氣泡落空
        v_before_conflict = View(True, (old, Target("help", "helper", (2650, 1550), (2720, 1450))), True)
        self.assertIsNone(walking_bubble_present(old, v_before_conflict, v_after))

    def test_fast_body_preflight_matches_full_inspect_and_falls_back_on_shift(self):
        """使用本機實機連續截圖驗證 inspect_body_preflight 結果一致且鏡頭偏移時回退完整 inspect。"""
        shot_dir = ROOT / "patrol_data/runs/2026-12-05/cmd-025114-38ed32ca/screenshots"
        shots = sorted(shot_dir.glob("*.png"), key=lambda p: p.stat().st_mtime)[-3:] if shot_dir.is_dir() else []
        if len(shots) < 2:
            self.skipTest("缺少本機 2026-12-05 實機截圖樣本")
        vis = Vision(ROOT)
        img_a = as_canvas(cv2.imdecode(np.fromfile(shots[-2], np.uint8), cv2.IMREAD_COLOR))
        img_b = as_canvas(cv2.imdecode(np.fromfile(shots[-1], np.uint8), cv2.IMREAD_COLOR))
        ref = vis.inspect(img_a)
        full_b = vis.inspect(img_b)
        fast_b = vis.inspect_body_preflight(img_b, ref)
        self.assertTrue(fast_b.camp)
        self.assertTrue(fast_b.stage_timing.get("fast_preflight"))
        full_body = [(t.kind, t.label, t.bubble) for t in full_b.targets if t.kind in ("help", "candy")]
        fast_body = [(t.kind, t.label, t.bubble) for t in fast_b.targets if t.kind in ("help", "candy")]
        self.assertEqual(full_body, fast_body)

        # 模擬鏡頭平移（30 虛擬像素）：快速前檢不得誤認靜止，必須回退完整 inspect
        shifted = np.roll(img_b, 30, axis=0)
        fallback = vis.inspect_body_preflight(shifted, ref)
        self.assertFalse(fallback.stage_timing.get("fast_preflight"))

    def test_retap_eligibility_and_two_attempt_cap_after_missed_click(self):
        """落空（PRESENT）後移動至新座標可觸發第 2 次補點，達 2 次上限後停止；UNKNOWN 與 BUBBLE_CLEARED 不盲目補點。"""
        e = Engine.__new__(Engine)
        e.vision = SimpleNamespace()
        e.bubble_clearance = {}
        e._project_track = lambda t, cp, view: tuple(t["source_point"])
        e._old_bubble_cleared = lambda t, cp: False
        run = {"attempts": {}, "cmd_checkpoint": {"tracks": []}}
        account = {"bag_events": {}}
        new_pos = Target("help", "helper", (2680, 1520), (2680, 1340))
        view = View(True, (new_pos,), True)

        # PRESENT（第 1 次點擊落空後幫手移動 180 px，仍於 240 px 追蹤半徑內）→ 允許第 2 次補點
        cp_present = {
            "position": [0, 0], "pending_drops": [],
            "tracks": [{"id": "t1", "kind": "help", "label": "heracross", "state": "PRESENT",
                        "attempts": 1, "source_point": [2520, 1500], "world": [2520.0, 1500.0]}],
        }
        self.assertEqual(e._track(new_pos, cp_present, view)["id"], "t1")
        self.assertTrue(e._eligible(new_pos, run, cp_present, account, view))

        # 已達 2 次嘗試上限 → 不再補點
        cp_present["tracks"][0]["attempts"] = 2
        self.assertFalse(e._eligible(new_pos, run, cp_present, account, view))

        # 結果為 UNKNOWN → 不盲目補點
        cp_unknown = {
            "position": [0, 0], "pending_drops": [],
            "tracks": [{"id": "t2", "kind": "help", "label": "helper", "state": "UNKNOWN",
                        "attempts": 1, "source_point": [2670, 1515], "world": [2670.0, 1515.0]}],
        }
        self.assertFalse(e._eligible(new_pos, run, cp_unknown, account, view))

    def test_bag_retries_unconfirmed_notification_and_never_resends_submitted(self):
        """事件通知若因前次失敗或中斷停在 PLANNED／failed，可於未提交前補送；已 submitted 則不重送。"""
        from contextlib import contextmanager
        from sleep_events import EventStep

        state = {
            "run": {},
            "cp": {"last_target": {"kind": "help", "label": "helper"}},
            "account": {"bag_events": {}},
            "session": {},
        }
        e = Engine.__new__(Engine)
        e.cycle_id = "c1"
        e.own_trigger = "BODY"
        sent = []
        statuses = iter(["failed", "submitted"])
        e.io = SimpleNamespace(
            adapter=SimpleNamespace(landscape=True),
            evidence=lambda f, lbl: "ev.png",
            notify=lambda kind: sent.append(kind) or next(statuses),
        )

        @contextmanager
        def upd():
            yield state["run"], state["cp"], state["account"], state["session"]

        e._update = upd
        ev = EventStep("BAG_B", reason="滿包無法發動技能")
        e._bag(ev, "f1")
        eid = state["account"]["active_bag_event_id"]
        self.assertEqual(state["account"]["bag_events"][eid]["notification"]["status"], "failed")
        # 再次見到同一未提交事件 → 補送通知成功
        e._bag(ev, "f2")
        self.assertEqual(state["account"]["bag_events"][eid]["notification"]["status"], "submitted")
        self.assertEqual(sent, ["B", "B"])
        # 已確認 submitted → 絕不重複發送通知
        e._bag(ev, "f3")
        self.assertEqual(sent, ["B", "B"])

    def test_v24f_distant_unresolved_bubble_does_not_block_relocation_or_far_drop(self):
        """v24f: 1,500 px 外的未歸屬幫忙氣泡不得阻斷本幫手重定位與遠端殘留掉落物；近距離（<260px）仍嚴格阻擋。"""
        e = Engine.__new__(Engine)
        e.vision = SimpleNamespace()
        old = Target("help", "helper", (1550, 1355), (1465, 1168))
        new = Target("help", "helper", (1635, 1345), (1563, 1170))
        far_unres = (("help", (2085, 2323)),)   # 距 (1465, 1168) 約 1,310 px
        near_unres = (("help", (1520, 1180)),)  # 距 (1465, 1168) 約 56 px

        v_old_far = View(True, (old,), True, unresolved_bubbles=("help",), unresolved_bubble_points=far_unres)
        v_new_far = View(True, (new,), True, unresolved_bubbles=("help",), unresolved_bubble_points=far_unres)
        self.assertEqual(e._same_harvest(old, v_old_far, v_new_far), new)

        v_new_near = View(True, (new,), True, unresolved_bubbles=("help",), unresolved_bubble_points=near_unres)
        self.assertIsNone(e._same_harvest(old, v_old_far, v_new_near))

        # 無座標之舊測試樁仍維持全域阻擋（向後相容）
        v_legacy = View(True, (new,), True, unresolved_bubbles=("help",))
        self.assertIsNone(e._same_harvest(old, v_old_far, v_legacy))

    def test_v24f_fast_stationary_preflight_skips_redundant_sift(self):
        """v24f: inspect_body_preflight 已確認靜止（_stationary_ref_id == id(old)）時，before_harvest 不重跑冗餘 SIFT。"""
        e = Engine.__new__(Engine)
        e.vision_seconds = 0.0
        e.registrations = {}
        e.alternate_touch = False
        e.planned_skill_retry = None
        t_old = Target("help", "helper", (3116, 950), (3116, 770))
        t_new = Target("help", "helper", (3126, 950), (3126, 770))
        v_old = View(True, (t_old,), True, scene_key="taupe_hollow")
        v_fast = View(True, (t_new,), True, scene_key="taupe_hollow")
        v_fast._stationary_ref_id = id(v_old)
        v_fast.stage_timing = {"fast_preflight": True, "pixel_stationary": True, "bubble_s": 0.1, "body_s": 0.09}

        e.planned_target = t_old
        e.harvest_observation = ("f0", v_old, t_old, "ev.png", "tid")
        e.vision = SimpleNamespace(
            inspect_body_preflight=lambda f, ref: v_fast,
            register=lambda *a: (_ for _ in ()).throw(AssertionError("不應重複呼叫 SIFT register")),
        )
        e._guard_manual_page = lambda *a: None
        e._guard_geometry = lambda *a: (_ for _ in ()).throw(AssertionError("不應重複呼叫 _guard_geometry SIFT"))
        e._same_harvest = lambda target, old, view: t_new
        pt = e.before_harvest("f0", "f1")
        self.assertEqual(pt, (3126, 950))
        self.assertEqual(e._registered_shift(v_old, v_fast), (0.0, 0.0))


class RankUpCardLandscapeV24gTests(unittest.TestCase):
    """v24g: 橫向繁中卡比獸級別結果卡片（RANK_UP_CARD）辨識與綠色 OK 局部 OCR 確認測試。"""

    CARD_WITH_OK = ROOT / "patrol_data/datasets/popups_and_events/intercepted_20261205/130629_unknown_native_3840x2400.png"
    CARD_COUNTING = ROOT / "patrol_data/datasets/popups_and_events/intercepted_20261205/130619_unknown_native_3840x2400.png"

    @unittest.skipUnless(CARD_WITH_OK.is_file(), "缺少橫向 RANK_UP_CARD 實機樣本")
    def test_v24g_landscape_rank_up_card_with_ok_recognised_via_green_crop(self):
        """整頁 OCR 把「合計」讀成「合十」且漏讀實心綠底白字 OK 時，須由局部按鈕 OCR 精準辨識並點擊 OK。"""
        import cv2
        import sleep_events as ev

        img = cv2.imread(str(self.CARD_WITH_OK))
        self.assertIsNotNone(img)
        step = ev.EventReader().interruption(img)
        self.assertIsNotNone(step)
        self.assertEqual((step.kind, step.result, step.native), ("RECOVER_TAP", "RANK_UP_CARD", True))
        self.assertTrue(1840 <= step.point[0] <= 2000, step.point)
        self.assertTrue(1910 <= step.point[1] <= 2000, step.point)

    @unittest.skipUnless(CARD_COUNTING.is_file(), "缺少橫向 RANK_UP_CARD 計數中實機樣本")
    def test_v24g_landscape_rank_up_card_counting_no_ok_skips_ocr(self):
        """動畫計數中尚無綠色 OK 按鈕時，不得送點亦不得呼叫 OCR。"""
        import cv2
        import sleep_events as ev

        img = cv2.imread(str(self.CARD_COUNTING))
        calls = []
        reader = ev.EventReader(ocr=lambda frame, **kw: calls.append(frame.shape) or [])
        self.assertIsNone(reader.interruption(img))
        self.assertEqual(calls, [])

    @unittest.skipUnless(CARD_WITH_OK.is_file(), "缺少橫向 RANK_UP_CARD 實機樣本")
    def test_v24g_green_button_non_ok_text_rejected(self):
        """若綠色按鈕局部 OCR 讀到非 OK 文字（如購買／分享）或空字串，嚴格拒點僅回 RECOVER_WAIT。"""
        import cv2
        import sleep_events as ev

        img = cv2.imread(str(self.CARD_WITH_OK))
        for bad_label in ("購買", "分享", ""):
            def fake_ocr(frame, _bad=bad_label, **kw):
                if frame.shape[0] > 1000:
                    return [
                        ev.TextLine("卡比獸級別大師16", 196, 295, 414, 43),
                        ev.TextLine("41種", 225, 749, 92, 39),
                        ev.TextLine("62種", 454, 749, 90, 39),
                        ev.TextLine("48種", 684, 749, 92, 39),
                        ev.TextLine("89種", 922, 749, 90, 39),
                        ev.TextLine("合十240種", 465, 1010, 288, 55),
                    ]
                return [ev.TextLine(_bad, 250, 65, 80, 40)] if _bad else []

            step = ev.EventReader(ocr=fake_ocr).interruption(img)
            self.assertIsNotNone(step, bad_label)
            self.assertEqual((step.kind, step.result), ("RECOVER_WAIT", "RANK_UP_CARD"), bad_label)

    @unittest.skipUnless(CARD_WITH_OK.is_file(), "缺少橫向 RANK_UP_CARD 實機樣本")
    def test_v24g_rank_up_card_forbidden_word_rejected(self):
        """卡片內若出現購買／出售／鑽石等禁字，一律拒認回傳 None。"""
        import cv2
        import sleep_events as ev

        img = cv2.imread(str(self.CARD_WITH_OK))
        def fake_ocr(frame, **kw):
            if frame.shape[0] > 1000:
                return [
                    ev.TextLine("卡比獸級別大師16", 196, 295, 414, 43),
                    ev.TextLine("合計240種出售食材", 465, 1010, 288, 55),
                ]
            return [ev.TextLine("OK", 257, 69, 66, 37)]

        self.assertIsNone(ev.EventReader(ocr=fake_ocr).interruption(img))


if __name__ == "__main__":
    unittest.main()
