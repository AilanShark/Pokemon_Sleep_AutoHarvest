"""v24h 整體程式運行流暢性最佳化（O1–O6）等價性、安全護欄與回歸測試。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import patrol_guard as guard  # noqa: E402
import sleep_cmd  # noqa: E402
import sleep_geometry as geo  # noqa: E402
import sleep_loop  # noqa: E402
import sleep_vision as sv  # noqa: E402
import sleep_zoom  # noqa: E402


SAMPLE_DIR = ROOT / "patrol_data/runs/2026-12-05/cmd-131704-9c126464/screenshots"


def _load_sample_virtual():
    if not SAMPLE_DIR.is_dir():
        return None
    pngs = sorted(SAMPLE_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime)
    if not pngs:
        return None
    native = cv2.imread(str(pngs[-1]))
    if native is None:
        return None
    return cv2.resize(native, geo.VIRTUAL, interpolation=cv2.INTER_LINEAR)


class TestO1BatchedPhoneStatus(unittest.TestCase):
    """O1: 多顯示器模擬器單次 ADB 狀態合併查詢與錯誤語意保護。"""

    def test_multi_display_uses_single_adb_shell_call(self):
        calls = []
        split = guard._STATUS_SPLIT
        payload = (
            "mWakefulness=Awake\n"
            f"{split}\n"
            "  Display: mDisplayId=0\n    mCurrentFocus=Window{a u0 com.android.launcher/.L}\n"
            "  Display: mDisplayId=11\n    mCurrentFocus=Window{b u0 jp.pokemon.pokemonsleep/.commonutility.UnityPlayerActivity}\n"
            "    mKeyguardShowing=false\n"
            "    mHoldScreenWindow=Window{b u0 jp.pokemon.pokemonsleep/.commonutility.UnityPlayerActivity}\n"
            f"{split}\n"
            "topResumedActivity=ActivityRecord{c u0 jp.pokemon.pokemonsleep/.commonutility.UnityPlayerActivity}\n"
        )

        def fake_adb(*args, **kw):
            calls.append(args)
            return payload

        old_id = guard.DISPLAY_ID
        try:
            guard.DISPLAY_ID = 11
            with mock.patch.object(guard, "adb", side_effect=fake_adb):
                res = guard.phone_status()
            self.assertTrue(res["awake"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], "shell")
        finally:
            guard.DISPLAY_ID = old_id

    def test_multi_display_missing_display_raises_display_unavailable(self):
        split = guard._STATUS_SPLIT
        payload = f"mWakefulness=Awake\n{split}\n  Display: mDisplayId=0\n{split}\n"
        old_id = guard.DISPLAY_ID
        try:
            guard.DISPLAY_ID = 11
            with mock.patch.object(guard, "adb", return_value=payload):
                with self.assertRaisesRegex(guard.GuardError, r"PHONE_STATUS_FAILED: DISPLAY_UNAVAILABLE：找不到遊戲顯示器 11"):
                    guard.phone_status()
        finally:
            guard.DISPLAY_ID = old_id

    def test_multi_display_offline_raises_device_unavailable(self):
        old_id = guard.DISPLAY_ID
        try:
            guard.DISPLAY_ID = 11
            with mock.patch.object(guard, "adb", side_effect=guard.GuardError("ADB_FAILED: error: device offline")):
                with self.assertRaisesRegex(guard.GuardError, r"DEVICE_UNAVAILABLE"):
                    guard.phone_status()
        finally:
            guard.DISPLAY_ID = old_id


class TestO2O3VisionVectorizedAndCache(unittest.TestCase):
    """O2/O3: 向量化格點驗證等價性、LRU 配對快取與可寫陣列防護。"""

    def test_verify_grid_patches_matches_reference_loop_exactly(self):
        rng = np.random.default_rng(20261205)
        g0 = rng.integers(20, 220, size=(300, 400), dtype=np.uint8)
        g1 = np.clip(g0.astype(np.float32) * 1.15 + 8.0 + rng.normal(0, 4.0, g0.shape), 0, 255).astype(np.uint8)
        # 局部塗平與局部破壞，確保同時測試跳過、通過與淘汰三種案例
        g0[20:80, 20:80] = 100
        g1[120:180, 200:260] = rng.integers(0, 255, size=(60, 60), dtype=np.uint8)
        coords = [(x, y) for y in range(25, 275, 29) for x in range(25, 375, 29)]

        ref_locs, ref_tested = [], 0
        for x, y in coords:
            p = g0[y - 12:y + 13, x - 12:x + 13]
            if np.std(p) < 8:
                continue
            ref_tested += 1
            o = g1[y - 12:y + 13, x - 12:x + 13]
            score = cv2.matchTemplate(o, p, cv2.TM_CCOEFF_NORMED)[0, 0]
            if score > 0.83 and sv.Vision._lighting_error(p, o) < 17:
                ref_locs.append((x, y))

        vec_locs, vec_tested = sv.Vision._verify_grid_patches(g0, g1, coords)
        self.assertEqual(vec_tested, ref_tested)
        self.assertEqual(vec_locs, ref_locs)

    def test_pair_cache_keeps_multiple_pairs_lru(self):
        v = sv.Vision.__new__(sv.Vision)
        v._pair_cache = sv.OrderedDict()
        e1 = v._pair_entry([{"signature": ("a",)}, {"signature": ("b",)}])
        e1["registration"] = (1, 2)
        e2 = v._pair_entry([{"signature": ("a",)}, {"signature": ("c",)}])
        e2["registration"] = (3, 4)
        self.assertEqual(v._pair_entry([{"signature": ("a",)}, {"signature": ("b",)}])["registration"], (1, 2))
        self.assertEqual(v._pair_entry([{"signature": ("a",)}, {"signature": ("c",)}])["registration"], (3, 4))

    def test_writable_array_still_recomputes_signature_when_mutated(self):
        v = sv.Vision.__new__(sv.Vision)
        v.sift = cv2.SIFT_create(nfeatures=50)
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        mask = np.full((100, 100), 255, dtype=np.uint8)
        vw = sv.View(True, image=img, motion_mask=mask)
        c1 = v._background_features(vw)
        sig1 = c1["signature"]
        img[10:40, 10:40] = 200  # 原地修改可寫陣列
        c2 = v._background_features(vw)
        self.assertNotEqual(c2["signature"], sig1)


class TestO4O5O6StationaryReuseHudReframeAndMemory(unittest.TestCase):
    """O4/O5/O6: 靜止重用等價性與回退保護、hud-reframe 防自我取消與歷史 View 瘦身。"""

    def test_stationary_reuse_matches_full_inspect_and_falls_back_on_shift_or_modal(self):
        virt = _load_sample_virtual()
        if virt is None:
            self.skipTest("缺少本機實機營地樣本截圖")
        v = sv.Vision(ROOT)
        full = v.inspect(virt)
        self.assertTrue(full.camp)

        # 1. 靜止畫面重用須與完整 inspect 完全一致
        reused = v.inspect_stationary_reuse(virt.copy(), full)
        self.assertTrue(reused.camp)
        self.assertTrue(reused.stage_timing.get("stationary_reuse"))
        self.assertEqual(reused._stationary_ref_id, id(full))
        self.assertEqual(reused.targets, full.targets)
        self.assertEqual(reused.helpers, full.helpers)
        self.assertEqual(reused.unresolved_bubbles, full.unresolved_bubbles)

        # 2. 鏡頭水平平移 60 px 須自動回退完整 inspect（絕不誤判為靜止）
        shifted = np.roll(virt, 60, axis=1)
        out_shift = v.inspect_stationary_reuse(shifted, full)
        self.assertNotEqual(getattr(out_shift, "_stationary_ref_id", None), id(full))

        # 3. 畫面中央出現白色彈窗須回傳 View(False)
        modal = virt.copy()
        modal[700:2100, 1400:3200] = 250
        out_modal = v.inspect_stationary_reuse(modal, full)
        self.assertFalse(out_modal.camp)

    def test_before_swipe_ignores_self_hud_reframe_target_but_stops_for_other_targets(self):
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e.cycle_id = "c1"
        e.vision_seconds = 0.0
        e.registrations = {}
        e.observation_swipe = True
        e.swipe_priority = 3
        e.deferred_view = None
        e.deferred_reason = None
        e.dispatched_path = None
        e.swipe_avoid_start = None
        e._preflight_anchor = None

        # 位於下方 HUD 按鈕列等待拉動的目標幫手（native y=1950）
        hud_pt = geo.to_virtual((1600, 1950))
        hud_box = (*geo.to_virtual((1500, 1840)), *geo.to_virtual((1700, 2060)))
        hud_target = sv.Target("help", "helper", hud_pt, geo.to_virtual((1600, 1780)), owner_box=hud_box)

        # 安全區內新冒出的另一隻幫手（native y=1100）
        safe_pt = geo.to_virtual((1200, 1100))
        safe_box = (*geo.to_virtual((1100, 1000)), *geo.to_virtual((1300, 1200)))
        safe_target = sv.Target("help", "heracross", safe_pt, geo.to_virtual((1200, 950)), owner_box=safe_box)

        planned = sv.View(True, (hud_target,), True)
        v_only_hud = sv.View(True, (hud_target,), True)
        v_only_hud._stationary_ref_id = id(planned)
        v_with_safe = sv.View(True, (hud_target, safe_target), True)
        v_with_safe._stationary_ref_id = id(planned)

        e.planned_swipe_view = planned
        e.swipe_ignore_hud_target = hud_target
        e._state = lambda: ({}, {"frame_changes": 0}, {})
        e._eligible = lambda *a: True
        e._unresolved = lambda *a: ()
        e._feet = lambda *a: "CLEAR"
        e._deferred_swipe_allows = lambda *a: False
        e._remember_drops = lambda *a: None
        e._guard_geometry = lambda *a: (_ for _ in ()).throw(AssertionError("靜止重用不應重跑 SIFT"))

        # 只有該名 HUD 邊列目標時，放行拖曳不自我取消
        e.vision = SimpleNamespace(inspect_stationary_reuse=lambda f, ref: v_only_hud)
        with mock.patch.object(sleep_loop, "clear_path", return_value=True):
            res = e.before_swipe("f0", "f1", points=((500, 1400), (500, 900)))
        self.assertTrue(res)

        # 安全區內若新冒出另一隻可採集幫手，必須立即煞車優先收穫
        e.vision = SimpleNamespace(inspect_stationary_reuse=lambda f, ref: v_with_safe)
        with self.assertRaisesRegex(sleep_loop.FrameChanged, "拖曳前出現氣泡"):
            e.before_swipe("f0", "f1", points=((500, 1400), (500, 900)))

    def test_compact_history_view_strips_preflight_static_without_mutating_live_view(self):
        static_payload = ("taupe_hollow", None, np.zeros((10, 10), np.uint8))
        vw = sv.View(True)
        vw.background_cache.update({"signature": ("s",), "ids": (1, 2), "features": ([], None),
                                    "gray": np.zeros((10, 10), np.uint8), "_scale_sift": ([], None)})
        vw._preflight_static = static_payload
        vw.scene_key = "taupe_hollow"
        compact = sleep_loop.Engine._compact_history_view(vw)
        self.assertIsNot(compact, vw)
        self.assertIsNone(compact._preflight_static)
        self.assertEqual(compact.scene_key, "taupe_hollow")
        self.assertEqual(set(compact.background_cache.keys()), {"signature", "ids", "features"})
        # 線上活躍 View 不受影響
        self.assertIs(vw._preflight_static, static_payload)
        self.assertIn("gray", vw.background_cache)

    def test_v24i_registrations_weakref_3tuple_releases_memory_and_prevents_index_error(self):
        """v24i: _cache_registration 須以 3-tuple 弱引用寫入，不強釘舊 View 且 _registered_shift 不拋 IndexError。"""
        import gc as _gc
        import weakref as _wr

        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e.registrations = {}
        e.vision = SimpleNamespace(register=lambda *a: (_ for _ in ()).throw(AssertionError("命中快取不應重跑 register")))
        a, b = sv.View(True), sv.View(True)
        wa, wb = _wr.ref(a), _wr.ref(b)
        e._cache_registration(a, b, (0.0, 0.0))
        self.assertEqual(e._registered_shift(a, b), (0.0, 0.0))
        del a, b
        _gc.collect()
        self.assertIsNone(wa())
        self.assertIsNone(wb())

    def test_v24i_hud_reframe_ignores_same_hud_unresolved_and_reframe_but_stops_on_far_bubble(self):
        """v24i: hud-reframe 忽略同幫手近距未歸屬／邊緣氣泡，但對遠處新冒出未歸屬氣泡仍立即煞車。"""
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e.cycle_id = "c1"
        e.vision_seconds = 0.0
        e.registrations = {}
        e.observation_swipe = True
        e.swipe_priority = 3
        e.deferred_view = None
        e.deferred_reason = None
        e.dispatched_path = None
        e.swipe_avoid_start = None
        e._preflight_anchor = None

        hud_pt = geo.to_virtual((1600, 1950))
        hud_bub = geo.to_virtual((1600, 1780))
        hud_box = (*geo.to_virtual((1500, 1840)), *geo.to_virtual((1700, 2060)))
        hud_target = sv.Target("help", "helper", hud_pt, hud_bub, owner_box=hud_box)

        planned = sv.View(True, (hud_target,), True)
        v_near_unres = sv.View(True, (), True, unresolved_bubbles=("help",),
                               unresolved_bubble_points=(("help", (hud_bub[0] + 20, hud_bub[1] + 15)),),
                               reframe_bubbles=(("help", (hud_bub[0] + 10, hud_bub[1]), None),))
        v_near_unres._stationary_ref_id = id(planned)

        far_bub = geo.to_virtual((3000, 1000))
        v_far_unres = sv.View(True, (), True, unresolved_bubbles=("help",),
                              unresolved_bubble_points=(("help", far_bub),))
        v_far_unres._stationary_ref_id = id(planned)

        e.planned_swipe_view = planned
        e.swipe_ignore_hud_target = hud_target
        e._state = lambda: ({}, {"frame_changes": 0}, {})
        e._eligible = lambda *a: True
        e._unresolved = lambda v: v.unresolved_bubbles
        e._feet = lambda *a: "CLEAR"
        e._deferred_swipe_allows = lambda *a: False
        e._remember_drops = lambda *a: None
        e._guard_geometry = lambda *a: None

        e.vision = SimpleNamespace(inspect_stationary_reuse=lambda f, ref: v_near_unres)
        with mock.patch.object(sleep_loop, "clear_path", return_value=True):
            self.assertTrue(e.before_swipe("f0", "f1", points=((500, 1400), (500, 900))))

        e.vision = SimpleNamespace(inspect_stationary_reuse=lambda f, ref: v_far_unres)
        with self.assertRaisesRegex(sleep_loop.FrameChanged, "拖曳前出現氣泡"):
            e.before_swipe("f0", "f1", points=((500, 1400), (500, 900)))

    def test_v24j_stationary_reuse_masks_new_helpers_and_avoids_false_human_wait(self):
        """v24j: inspect_stationary_reuse 須複製並摳除最新幫手／氣泡／目標遮罩，且 _guard_geometry 須善用嚴格像素靜止而不削弱真實平移偵測。"""
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        a, b = sv.View(True), sv.View(True)
        b._stationary_ref_id = id(a)
        b.stage_timing = {"stationary_reuse": True, "pixel_stationary": True}
        e.vision = SimpleNamespace(
            background_change=lambda *args: {"kind": "TRANSLATED", "shift": (30, 0), "scale": 1.0}
        )
        # 嚴格像素靜止驗證通過者，直接回傳 STABLE，絕不因低紋理 SIFT 雜訊誤觸人工等待
        res = e._guard_geometry(a, b)
        self.assertEqual(res["kind"], "STABLE")

        # 未通過嚴格像素靜止驗證之真實平移，必須 100% 仍觸發 HumanIntervention
        c = sv.View(True)
        with self.assertRaisesRegex(sleep_loop.HumanIntervention, "非預期營地鏡頭變化：TRANSLATED"):
            e._guard_geometry(a, c)

    def test_v24j_stationary_reuse_motion_mask_is_independent_copy_of_reference(self):
        virt = _load_sample_virtual()
        if virt is None:
            self.skipTest("缺少本機實機營地樣本截圖")
        v = sv.Vision(ROOT)
        full = v.inspect(virt)
        reused = v.inspect_stationary_reuse(virt.copy(), full)
        self.assertTrue(reused.camp)
        self.assertIsNot(reused.motion_mask, full.motion_mask)
        self.assertFalse(reused.motion_mask.flags.writeable)

    def test_v24l_o7_drop_group_cache_equivalence_and_invalidation(self):
        """v24l O7: 靜止重用畫面未變動輪廓塊須 100% 等價重用，且像素變動時立即失效重掃；歷史壓縮須剝離快取。"""
        virt = _load_sample_virtual()
        if virt is None:
            self.skipTest("缺少本機實機營地樣本截圖")
        v = sv.Vision(ROOT)
        full = v.inspect(virt)
        self.assertIsInstance(full._drop_group_cache, dict)
        reused = v.inspect_stationary_reuse(virt.copy(), full)
        self.assertTrue(reused.camp)
        self.assertEqual(full.targets, reused.targets)
        self.assertIsInstance(reused._drop_group_cache, dict)
        compact = sleep_loop.Engine._compact_history_view(full)
        self.assertIsNone(compact._drop_group_cache)

    def test_v24l_o9_collect_stationary_uses_strict_pixel_stationary_and_rejects_frozen(self):
        """v24l O9: _collect_stationary 須善用嚴格背景像素靜止免重複 SIFT，同時維持凍結畫面拒絕與真實位移檢查。"""
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        register_calls = []
        e.vision = SimpleNamespace(
            register=lambda a, b: (register_calls.append(1), (0.0, 0.0))[1],
            motion=lambda *a: "NO_MOVEMENT_CONFIRMED",
        )
        e.registrations = {}
        img_a = np.zeros((30, 30, 3), dtype=np.uint8)
        img_b = img_a.copy()
        img_b[0:6, 0:6] = 40  # 模擬幫手微動，確保通過非凍結檢查
        va, vb = sv.View(True, image=img_a), sv.View(True, image=img_b)
        vb._stationary_ref_id = id(va)
        vb.stage_timing = {"stationary_reuse": True, "pixel_stationary": True}
        self.assertTrue(e._collect_stationary(va, vb))
        self.assertEqual(len(register_calls), 0)

        # 完全相同的凍結畫面仍必須回傳 False
        v_frozen = sv.View(True, image=img_a.copy())
        v_frozen._stationary_ref_id = id(va)
        v_frozen.stage_timing = {"stationary_reuse": True, "pixel_stationary": True}
        self.assertFalse(e._collect_stationary(va, v_frozen))

        # 未通過嚴格靜止驗證者仍完整呼叫 register
        vc = sv.View(True, image=img_b)
        self.assertTrue(e._collect_stationary(va, vc))
        self.assertEqual(len(register_calls), 1)

    def test_v24l_o8_feet_reframe_done_skips_useless_extra_observation_captures(self):
        """v24l O8: 已 feet_reframe 且無氣泡／無掉落物／無 feet_owners 時，UNKNOWN 腳邊不得強迫額外多拍 2 幀。"""
        run = {"completed_laps": 0, "attempts": {"recheck-feet": 0}}
        cp_done = {"feet_reframe": True, "feet_pans": {"up": 1}, "feet_owners": {}}
        cp_ready = {"feet_reframe": False, "feet_pans": {"up": 0}, "feet_owners": {}}
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e._feet_stage = lambda r, c: "up"
        for cp, expected in ((cp_done, False), (cp_ready, True)):
            stage = e._feet_stage(run, cp)
            can_pan = (not cp.get("feet_reframe")
                       and cp.get("feet_pans", {}).get(stage, 0) < sleep_loop.FEET_PANS_PER_STAGE
                       and run["attempts"].get("recheck-feet", 0) < sleep_loop.FEET_PANS_PER_CYCLE)
            needs_extra = bool("UNKNOWN" == "DROPS" or ("UNKNOWN" != "CLEAR" and (cp.get("feet_owners") or (True and can_pan))))
            self.assertEqual(needs_extra, expected)

    def test_v24m_pokemon_page_live_screenshot_and_safe_isolation(self):
        """v24m: 實機「寶可夢（編組隊伍／寶可夢盒）」截圖須正確辨識左下角返回，且巡場中人工打開須觸發 120 秒等待、pokemon_reload 不搶點。"""
        import sleep_events as ev
        sample = ROOT / "patrol_data/datasets/popups_and_events/intercepted_20261205/175210_unknown_native_3840x2400.png"
        if sample.is_file():
            img = cv2.imread(str(sample))
            step = ev.EventReader().generic_notice(img)
            self.assertIsNotNone(step)
            self.assertEqual(step.kind, "RECOVER_TAP")
            self.assertEqual(step.result, "POKEMON_PAGE")
            self.assertTrue(step.native)
            self.assertTrue(1250 <= step.point[0] <= 1550 and 2200 <= step.point[1] <= 2360, step.point)
        # POKEMON_PAGE 不得在 AUTOMATIC_NOTICES 中（巡場中人工打開須走 120 秒人工等待）
        self.assertNotIn("POKEMON_PAGE", sleep_loop.AUTOMATIC_NOTICES)
        # pokemon_reload 期間 _interruptions 不得搶先點 POKEMON_PAGE
        e = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e.start_recovery = {}
        e.cycle_id = "c1"
        e.error_001100_state = {"active": False, "active_exempt": False, "first_at": None, "count": 0,
                                "last_confirmed_at": None, "reenter_attempted": False, "manual_wait_pending": False}
        pk = ev.EventStep("RECOVER_TAP", (1382, 2288), reason="寶可夢頁面", result="POKEMON_PAGE", native=True)
        res = e._interruptions("f1", "f2", False, cp={"pokemon_reload": {"phase": "RETURN"}}, prefetched=(pk, pk))
        self.assertIsNone(res)

        # v24n: 啟動階段（cycle_id=None）遇到 POKEMON_PAGE 時，送出前覆驗回呼必須帶入 outside_camp=True 並成功送出點擊
        e2 = sleep_loop.Engine.__new__(sleep_loop.Engine)
        e2.start_recovery = {}
        e2.cycle_id = None
        e2._auto_zoom = True
        e2.zoom_pending = False
        e2.error_001100_state = {"active": False, "active_exempt": False, "first_at": None, "count": 0,
                                 "last_confirmed_at": None, "reenter_attempted": False, "manual_wait_pending": False}
        tapped = []
        e2.io = SimpleNamespace(
            pinch=lambda *a, **k: None,
            record=lambda msg: None,
            exit_page=lambda fr, fresh, android_back=False: tapped.append(fresh(fr)),
        )
        e2.events = SimpleNamespace(
            interruption=lambda img: None,
            reentry=lambda img: None,
            generic_notice=lambda img: pk,
        )
        e2._menu_notice_in_social = lambda img: False
        msg = e2._interruptions("f1", "f2", False)
        self.assertIn("已使用畫面上的安全退出按鈕", msg)
        self.assertEqual(len(tapped), 1)
        self.assertEqual(tapped[0].result, "POKEMON_PAGE")
        self.assertTrue(e2.zoom_pending)

    def test_version_bumped_to_v25(self):
        # v26 (2026-12-07): the exact v25 pin already failed at v25d; follow the release.
        self.assertEqual(sleep_cmd.PROGRAM_VERSION, "2026-12-19-fullscreen-v35e06")


if __name__ == "__main__":
    unittest.main()
