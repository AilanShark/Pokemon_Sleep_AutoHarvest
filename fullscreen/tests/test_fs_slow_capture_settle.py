"""FullScreen v24o (O10) 慢截圖／低幀率模式下拖曳停穩保護離線回歸測試。"""

from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from sleep_loop import (
    Engine,
    HumanIntervention,
    SLOW_CAPTURE_SECONDS,
    SWIPE_SETTLE_MAX_CHECKS,
    VERTICAL_SWIPE_SETTLE_SLOW,
)


def _make_view(y, *, x=0.0, camp=True, scale=1.0):
    return NS(
        camp=camp,
        x=float(x),
        y=float(y),
        scale=float(scale),
        ground_mask=None,
        stage_timing={},
        reframe_bubbles=(),
        offscreen_drops=(),
        bubbles=(),
        drops=(),
        helpers=(),
    )


class SlowCaptureSwipeSettleTests(TestCase):
    def _build_engine(self, capture_plan, *, initial_duration=0.95):
        """建立可逐幀模擬截圖耗時與座標變化的精簡 Engine。"""
        e = Engine.__new__(Engine)
        waits = []
        records = []
        swipes = []
        plan = list(capture_plan)

        def wait(sec):
            waits.append(sec)

        def capture():
            if not plan:
                raise AssertionError("截圖次數超出預期")
            frame_name, view, dur = plan.pop(0)
            e.io.last_capture_duration = dur
            return frame_name, view

        def swipe(frame, x1, y1, x2, y2, duration_ms):
            swipes.append(((x1, y1), (x2, y2), duration_ms))
            e.io.input_serial += 1

        def bg_change(before, after):
            if not before.camp or not after.camp:
                return {"kind": "UNKNOWN", "shift": None, "scale": None}
            scale = after.scale / before.scale
            dx = after.x - before.x
            dy = after.y - before.y
            if abs(scale - 1.0) > 0.035:
                return {"kind": "SCALE_CHANGED", "shift": (dx, dy), "scale": scale}
            if abs(dx) <= 1.0 and abs(dy) <= 1.0:
                return {"kind": "STABLE", "shift": (0.0, 0.0), "scale": scale}
            return {"kind": "TRANSLATED", "shift": (dx, dy), "scale": scale}

        def motion(before, after, direction):
            ch = bg_change(before, after)
            if ch["kind"] == "STABLE":
                e.vision.last_shift = (0.0, 0.0)
                return "NO_MOVEMENT_CONFIRMED"
            if ch["kind"] != "TRANSLATED":
                e.vision.last_shift = None
                return "UNKNOWN"
            dx, dy = ch["shift"]
            vy = 1.0 if direction == "up" else -1.0
            along = dy * vy
            if along >= 10.0 and abs(dx) <= 30.0:
                e.vision.last_shift = (dx, dy)
                return "MOVED"
            e.vision.last_shift = None
            return "UNKNOWN"

        e.io = NS(
            adapter=NS(landscape=True),
            input_serial=10,
            last_capture_duration=initial_duration,
            wait=wait,
            swipe=swipe,
            evidence=lambda frame, label: f"ev:{label}:{frame}",
            record=records.append,
        )
        e.vision = NS(
            motion=motion,
            last_shift=None,
            edge_rebound=None,
            drag=lambda v, d, alt=0: ((665, 2058), (665, 1308)),
        )
        self._clear_patch = patch("sleep_loop.clear_path", return_value=True)
        self._clear_patch.start()
        self.addCleanup(self._clear_patch.stop)
        e._capture = capture
        e._background_change = bg_change
        e._record_screen = records.append
        e._remember_drops = lambda *a, **kw: None
        e._boundary_view_matches = lambda *a, **kw: False
        e._crossed_from_opposite = lambda *a, **kw: False
        e._distinct_vertical_edge = lambda *a, **kw: False
        e._verified_edge = lambda *a, **kw: False
        e._record_boundary_view = lambda *a, **kw: None
        e._path = lambda *a, **kw: ((547, 1694), (547, 1077))
        e.captured_at = 100.0
        e.recent_view = None
        e.camera_settles = 0
        e.latest_observation = None

        run = {"trigger_count": 143, "completed_laps": 1, "attempts": {}}
        cp = {
            "position": [0.0, 640.0],
            "still": 0,
            "unknown": 0,
            "edges": {"up": 640.0, "down": 0.0},
            "seek": None,
            "tracks": [],
            "pending_drops": [],
            "feet_owners": {},
            "bubble_reframe": {},
        }

        @contextmanager
        def update():
            yield run, cp, {}, {}

        e._update = update
        return e, run, cp, waits, records, swipes

    def test_fast_capture_keeps_zero_extra_overhead(self):
        """正常亮螢幕高速截圖（< 1.6s）維持 0.65s 等待且不增加任何停穩截圖。"""
        v0 = _make_view(640.0)
        v1 = _make_view(300.0)
        e, run, cp, waits, records, _ = self._build_engine(
            [("f_after", v1, 0.95)], initial_duration=0.92
        )
        msg = e._move(v0, "f0", v0, run, cp, "patrol:lap-2-down", "down")
        self.assertIn("MOVED", msg)
        self.assertEqual(waits, [0.65])
        self.assertAlmostEqual(cp["position"][1], 300.0, places=1)
        self.assertEqual(records, [])

    def test_slow_capture_transition_catches_residual_inertia(self):
        """重現 18:51:19：拖曳前快、拖曳後變慢且拍到半路，自動續等並以停穩終點定案。"""
        v0 = _make_view(640.0)
        v_mid = _make_view(374.0)   # 0.65s 半路畫面
        v_end = _make_view(120.0)   # 慣性煞停終點
        v_end2 = _make_view(120.0)  # 二次確認靜止
        e, run, cp, waits, records, _ = self._build_engine(
            [
                ("f_mid", v_mid, 2.58),
                ("f_end", v_end, 2.31),
                ("f_end2", v_end2, 2.25),
            ],
            initial_duration=1.05,
        )
        msg = e._move(v0, "f0", v0, run, cp, "patrol:lap-2-down", "down")
        self.assertIn("MOVED", msg)
        # 最終位移必須涵蓋完整行程 640 -> 120（非半路 374），避免下一步誤觸 TRANSLATED
        self.assertAlmostEqual(cp["position"][1], 120.0, places=1)
        self.assertEqual(e.recent_view[1], "f_end2")
        self.assertTrue(any("拖曳殘餘慣性滑移" in r for r in records))

    def test_slow_capture_delayed_start_avoids_false_no_movement(self):
        """重現 18:59:33：慢截圖下首幀尚未開始滑動（shift=0），停穩確認捕獲完整滑移。"""
        v0 = _make_view(640.0)
        v_still = _make_view(640.0)  # 首幀尚未啟動
        v_done = _make_view(0.0)     # 次幀滑完到底
        v_done2 = _make_view(0.0)    # 再次確認已靜止
        e, run, cp, waits, records, _ = self._build_engine(
            [
                ("f_still", v_still, 2.34),
                ("f_done", v_done, 2.30),
                ("f_done2", v_done2, 2.28),
            ],
            initial_duration=2.40,
        )
        msg = e._move(v0, "f0", v0, run, cp, "patrol:lap-2-down", "down")
        self.assertIn("MOVED", msg)
        self.assertEqual(waits[0], VERTICAL_SWIPE_SETTLE_SLOW)
        self.assertAlmostEqual(cp["position"][1], 0.0, places=1)
        self.assertEqual(e.recent_view[1], "f_done2")

    def test_slow_capture_already_settled_takes_single_confirm(self):
        """已知慢截圖時先等 1.6s，若首張已停穩則僅做 1 次快速確認即通過。"""
        v0 = _make_view(0.0)
        v_top = _make_view(640.0)
        v_top2 = _make_view(640.0)
        e, run, cp, waits, records, _ = self._build_engine(
            [("f_top", v_top, 2.25), ("f_top2", v_top2, 2.20)],
            initial_duration=2.30,
        )
        cp["position"] = [0.0, 0.0]
        msg = e._move(v0, "f0", v0, run, cp, "patrol:lap-2-up", "up")
        self.assertIn("MOVED", msg)
        self.assertEqual(waits[0], VERTICAL_SWIPE_SETTLE_SLOW)
        self.assertEqual(len(waits), 2)
        self.assertAlmostEqual(cp["position"][1], 640.0, places=1)
        self.assertEqual(records, [])

    def test_manual_zoom_during_settle_raises_human_intervention(self):
        """停穩確認期間若出現真實人工縮放（SCALE_CHANGED），立即觸發人工操作保護。"""
        v0 = _make_view(640.0)
        v_after = _make_view(400.0)
        v_zoomed = _make_view(400.0, scale=1.25)
        e, run, cp, _, _, _ = self._build_engine(
            [("f_after", v_after, 2.30), ("f_zoom", v_zoomed, 2.25)],
            initial_duration=2.30,
        )
        with self.assertRaises(HumanIntervention):
            e._move(v0, "f0", v0, run, cp, "patrol:lap-2-down", "down")

    def test_manual_horizontal_or_opposite_pan_raises_human_intervention(self):
        """停穩確認期間若出現橫向滑動或大幅反方向滑動，立即判定人工操作。"""
        # 情況 A：橫向人工拉動
        v0 = _make_view(640.0)
        v_after = _make_view(400.0)
        v_horiz = _make_view(400.0, x=140.0)
        e, run, cp, _, _, _ = self._build_engine(
            [("f_after", v_after, 2.30), ("f_horiz", v_horiz, 2.25)],
            initial_duration=2.30,
        )
        with self.assertRaises(HumanIntervention):
            e._move(v0, "f0", v0, run, cp, "patrol:lap-2-down", "down")

        # 情況 B：向下拖曳卻大幅向上拉動（> 25 虛擬 px 反方向）
        v_opp = _make_view(520.0)  # dy = +120（與 down 相反）
        e2, run2, cp2, _, _, _ = self._build_engine(
            [("f_after", v_after, 2.30), ("f_opp", v_opp, 2.25)],
            initial_duration=2.30,
        )
        with self.assertRaises(HumanIntervention):
            e2._move(v0, "f0", v0, run2, cp2, "patrol:lap-2-down", "down")

    def test_settle_is_strictly_bounded_by_max_checks(self):
        """若超過 SWIPE_SETTLE_MAX_CHECKS 次仍在移動，絕不無限等待。"""
        v0 = _make_view(640.0)
        plan = [("f0", _make_view(500.0), 2.3)]
        for i in range(1, SWIPE_SETTLE_MAX_CHECKS + 1):
            plan.append((f"f{i}", _make_view(500.0 - 80.0 * i), 2.3))
        e, run, cp, waits, records, _ = self._build_engine(plan, initial_duration=2.3)
        msg = e._move(v0, "f_pre", v0, run, cp, "patrol:lap-2-down", "down")
        self.assertIn("MOVED", msg)
        # 初始等待 1 次 + 最多 SWIPE_SETTLE_MAX_CHECKS 次確認等待
        self.assertEqual(len(waits), 1 + SWIPE_SETTLE_MAX_CHECKS)

    def test_boundary_small_rebound_allowed_during_settle(self):
        """慢截圖下撞邊界之極微小反向回彈（<= 25 虛擬 px）不誤判為人工操作，停穩後正確收尾。"""
        v0 = _make_view(0.0)
        v_after = _make_view(-10.0)
        v_rebound = _make_view(8.0, x=6.0)   # dy = +18（與 down 相反但 <= 25 且 |dx|<=12）
        v_rebound2 = _make_view(8.0, x=6.0)  # 二次確認已靜止
        e, run, cp, waits, records, _ = self._build_engine(
            [
                ("f_after", v_after, 2.30),
                ("f_rb", v_rebound, 2.25),
                ("f_rb2", v_rebound2, 2.20),
            ],
            initial_duration=2.30,
        )
        cp["position"] = [0.0, 0.0]
        msg = e._move(v0, "f0", v0, run, cp, "patrol:lap-2-down", "down")
        self.assertIn("patrol:lap-2-down", msg)
        self.assertTrue(any("拖曳殘餘慣性滑移" in r for r in records))

    def test_leave_camp_during_settle_returns_non_camp_immediately(self):
        """停穩確認期間若畫面跳離營地（如彈窗或人工開頁），立即結束停穩交回非營地處理。"""
        v0 = _make_view(640.0)
        v_after = _make_view(420.0)
        v_menu = _make_view(420.0, camp=False)
        e, run, cp, waits, _, _ = self._build_engine(
            [("f_after", v_after, 2.30), ("f_menu", v_menu, 2.25)],
            initial_duration=2.30,
        )
        msg = e._move(v0, "f0", v0, run, cp, "patrol:lap-2-down", "down")
        self.assertIn("離開營地畫面", msg)
        self.assertEqual(len(waits), 2)
