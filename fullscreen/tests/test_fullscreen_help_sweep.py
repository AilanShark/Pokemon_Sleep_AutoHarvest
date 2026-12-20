"""FullScreen help tap obligations. Synthetic in-memory scenes only."""
from unittest.mock import patch
import numpy as np

import test_sleep_loop as base
from test_v13h_harvest_strategy import Strategy
import sleep_geometry as geo
from sleep_vision import Target, reduced


class TestFullscreenSweep(Strategy):
    def setUp(self):
        super().setUp()
        self.helper = Target("help", "helper", (620, 1200), (620, 980))

    def test_unknown_still_sweeps_once(self):
        message = self.tap_bubble(self.helper, base.scene(), cleared=False)
        self.assertIn("UNKNOWN", message)
        self.assertEqual(self.kinds(), ["tap", "sweep"])
        self.assertIsNone(self.engine.pending_sweep)

    def test_preflight_change_preserves_obligation_without_repeating_tap(self):
        with patch.object(self.phone, "sweep", side_effect=base.FrameChanged("camera")):
            self.tap_bubble(self.helper, base.scene())
        self.assertIsNotNone(self.engine.pending_sweep)
        self.assertEqual(self.kinds(), ["tap"])
        self.engine.step()
        self.assertEqual(self.kinds(), ["tap", "sweep"])
        self.assertIsNone(self.engine.pending_sweep)

    def test_popup_then_unstable_then_translated_skill_without_drops(self):
        self.tap_bubble(self.helper, base.scene(camp=False), cleared=False)
        self.assertTrue(self.engine.pending_sweep["view"].camp)
        camp, popup = base.scene(), base.scene(camp=False)
        self.engine._pending_sweep(camp, popup, popup)
        self.case.vision.motion_result = "MOVED"
        self.engine._pending_sweep(camp, camp, camp)
        self.assertEqual(self.kinds(), ["tap"])
        self.case.vision.motion_result = "NO_MOVEMENT_CONFIRMED"
        self.case.vision.background_change = lambda *args: {"kind": "TRANSLATED", "shift": (0, 125)}
        self.engine._pending_sweep(camp, camp, camp)
        self.assertEqual(self.kinds(), ["tap", "sweep"])
        self.assertEqual({p[1] for p in self.phone.sweeps[0]}, {1510, 1575})

    def test_full_protection_mask_exempts_sweep_with_record(self):
        after = base.scene()
        after.sweep_block = np.ones(geo.WORK[::-1], np.uint8)
        self.tap_bubble(self.helper, after)
        self.assertEqual(self.kinds(), ["tap"])
        self.assertIsNone(self.engine.pending_sweep)
        self.assertEqual(self.engine._state()[1]["sweeps"][-1]["result"], "UI_BLOCKED")

    def test_fresh_row_filters_mask_and_every_hud_panel(self):
        self.engine._sweep_view = base.scene()
        current = base.scene()
        current.sweep_block = np.zeros(geo.WORK[::-1], np.uint8)
        wx, wy = reduced((700, 1400))
        current.sweep_block[wy, wx] = 1
        panels = [geo.to_virtual(((l+r)//2, (t+b)//2)) for l,t,r,b in geo.HUD_NATIVE]
        candidates = panels + [(700, 1400), (620, 1400), (-1, 1300), (9999, 1400)]
        self.assertEqual(self.engine.before_sweep(current, candidates), [(620, 1400)])
        with self.assertRaises(base.FrameChanged):
            self.engine.before_sweep(base.scene(camp=False), candidates)

    def test_unconfirmed_translation_holds_until_relocated(self):
        self.tap_bubble(self.helper, base.scene(camp=False))
        camp = base.scene()
        self.case.vision.background_change = lambda *args: {"kind": "UNKNOWN"}
        self.engine._pending_sweep(camp, camp, camp)
        self.assertEqual(self.kinds(), ["tap"])
        self.assertIsNotNone(self.engine.pending_sweep)
        self.case.vision.background_change = lambda *args: {"kind": "STABLE"}
        self.engine._pending_sweep(camp, camp, camp)
        self.assertEqual(self.kinds(), ["tap", "sweep"])

    def test_adb_host_rechecks_each_row_stops_when_modal_appears(self):
        import sleep_cmd as cmd
        from unittest.mock import Mock
        phone = cmd.Phone.__new__(cmd.Phone)
        frame = np.zeros((110, 176, 3), np.uint8)
        phone.frames = [(frame, None)]
        phone.owns_input = True
        phone.manual_wait = False
        phone.rule_hash = "fixture"
        phone.profile = {"safe_zone_native": geo.SAFE_ZONE_NATIVE}
        phone.metrics = {"inputs": 0}
        phone.input_serial = 0
        phone.controls = Mock()
        phone.adapter = base.Obj(to_native=geo.to_native, input_args=lambda: ["-d", "dynamic"])
        def capture():
            phone.last_capture_at = cmd.time.monotonic()
            return frame.copy()

        phone.capture = Mock(side_effect=capture)
        phone.status = Mock()
        phone.before_sweep = Mock(side_effect=[[(620, 1400), (665, 1400)], base.FrameChanged("modal")])
        with patch.object(cmd.guard, "owner_paths", return_value=[]), \
                patch.object(cmd.guard, "rules", return_value={"sha256": "fixture"}), \
                patch.object(cmd.guard, "adb") as adb:
            result = phone.sweep(frame, [(620, 1400), (665, 1400), (620, 1450), (665, 1450)], 0.15)
        self.assertEqual(result, 2)
        self.assertEqual(adb.call_count, 2)
        self.assertEqual(phone.capture.call_count, 2)
        self.assertEqual(phone.controls.poll.call_count, 2)
        self.assertEqual(phone.metrics["inputs"], 2)
