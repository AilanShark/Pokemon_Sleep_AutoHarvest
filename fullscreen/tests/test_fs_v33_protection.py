"""Archived v32 incident. No device, control signals or account writes."""
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import sleep_cmd as cmd
import sleep_geometry as geo
from sleep_loop import Engine
import sleep_vision as sv
import test_fs_skill_sweep_redo as fixture


class ProtectionTests(unittest.TestCase):
    SENT = [(2294, 1584), (2339, 1584), (2383, 1584)]

    @classmethod
    def setUpClass(cls):
        cls.vision = sv.Vision(ROOT)
        cls.addClassCleanup(cls.vision._pool.shutdown)
        source = ROOT / "patrol_data/runs/2026-12-13/cmd-152222-0ef326ad/screenshots"
        frames = []
        for digest in (
            "1dad8ddc8e9aebc496b46ebccf852b4a6c2f03f4e9e0ff99f774e1a52401b6ef",
            "2986178e58e31ebce5f9d4fe46ce0f8ff9f8b8732281de2a84a027a4eff145c9",
        ):
            path = source / (digest + ".png")
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("changed incident evidence")
            frames.append(sv.read_image(path))
        cls.first, cls.before = (cls.vision.inspect(frame) for frame in frames)
        cls.quick = cls.vision.inspect_body_preflight(frames[1], cls.first)
        cls.stationary = cls.vision.inspect_stationary_reuse(frames[1], cls.first)

    def test_incident_body_remains_separate_from_dynamic_vetoes(self):
        self.assertTrue(self.quick.stage_timing["fast_preflight"])
        self.assertTrue(self.stationary.stage_timing["stationary_reuse"])
        for view in (self.before, self.quick, self.stationary):
            self.assertTrue(view.camp)
            self.assertIn(("heracross", (3026, 1716)), [(t.label, t.point) for t in view.targets])
            self.assertEqual(geo.to_native((3026, 1716)), (2490, 1412))
            for pt in self.SENT + [(1920, 1550), (1645, 1170), (1920, 869), (862, 980),
                                   (862, 1090), (2470, 2060), (3525, 2040)]:
                point = geo.to_virtual(pt)
                self.assertFalse(sv.clear_drop_point(view.sweep_block, point), pt)
                self.assertFalse(Engine._safe_sweep_points(view, [point]), pt)
            self.assertFalse(view.sweep_block.flags.writeable)

    def test_saved_model_keeps_two_safe_rows_and_removes_all_incident_taps(self):
        # Simulate post-help visibility with the recorded model, no invented
        # post-tap frame. The masks come from the saved pre-tap frame.
        e = fixture.engine(fixture.FakeIO(sent=18))
        del e._model_grid, e._safe_sweep_points, e._sweep_drops
        fixture.tap_pending(e)
        e.pending_sweep.update(point=(3026, 1716), owner_box=(2776, 1473, 3276, 1871))
        view = replace(self.stationary, targets=(), helpers=(("heracross", (3003, 1721)),))
        e._sweep("offline", view, "heracross", (3026, 1716), immediate=True)
        sent = [geo.to_native(p) for p in e.io.calls[0]]
        self.assertTrue(set(self.SENT).isdisjoint(sent))
        self.assertEqual({y for x, y in sent}, {1584, 1654})
        for y in (1584, 1654):
            self.assertGreaterEqual(len({x for x, py in sent if py == y}), 2)

    def test_day_and_vertically_clipped_night_have_their_own_protection(self):
        samples = (
            ("fullscreen_sale_20261203/sources/MuMu-20261204-155204-090.png",
             [(1920, 900), (2380, 1500), (1050, 693)]),
            ("fs_v26/target/edge_down.png", [(1920, 560), (2460, 945)]),
            ("fs_v26/target/edge_up.png", [(1920, 1500), (875, 1100)]),
        )
        for source, blocked in samples:
            view = self.vision.inspect(sv.read_image(ROOT / "patrol_data/datasets" / source))
            self.assertTrue(view.camp, source)
            for pt in blocked:
                self.assertFalse(sv.clear_drop_point(view.sweep_block, geo.to_virtual(pt)), (source, pt))
            self.assertTrue(sv.clear_drop_point(view.sweep_block, geo.to_virtual((3050, 1150))))

    def test_guard_follows_shift_and_scale_and_never_grants_home(self):
        # Synthetic geometry checks only. Not evidence of another live island.
        for size, cx, base in [(210, 450, 400), (310, 1100, 670)]:
            hsv = np.zeros((geo.WORK[1], geo.WORK[0], 3), np.uint8)
            hsv[:] = (67, 200, 180)
            l, r = cx - size // 2, cx + size // 2
            hsv[base-size:base, l:r] = (11, 35, 253)
            hsv[base-size:base, l-50:l] = (98, 248, 127)
            self.assertEqual(self.vision._snorlax_guards(hsv), [])
            hsv[base-size:base, r:r+50] = (98, 248, 127)
            boxes = self.vision._snorlax_guards(hsv)
            self.assertEqual({o.role for o in boxes}, {"protected"})
            arm = next(o for o in boxes if o.label == "snorlax_arms")
            self.assertTrue(arm.box[0] < cx + .8 * size < arm.box[2])
            self.assertTrue(arm.box[1] < base - .2 * size < arm.box[3])
            self.assertLess(arm.box[2], cx + size)

    def test_green_island_panoramas_keep_mat_guard_in_three_lighting_conditions(self):
        # Colour and proportions only. Panoramas are not game screenshots.
        folder = ROOT / "images/Research Area/萌綠之島"
        for light in ("白天", "黃昏", "夜晚"):
            path = folder / f"萌綠之島_{light}_遠拍.png"
            img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            size = geo.WORK[0], round(geo.WORK[0] * img.shape[0] / img.shape[1])
            sample = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            guards = self.vision._snorlax_guards(cv2.cvtColor(sample, cv2.COLOR_BGR2HSV))
            self.assertEqual({g.label for g in guards},
                             {"snorlax_body", "snorlax_arms", "snorlax_mat", "berry_box"}, light)
            mask = np.zeros(sample.shape[:2], np.uint8)
            self.vision._add_vetoes(guards, (mask,))
            self.assertTrue(mask[760, 745] and mask[760, 1120], light)
            self.assertFalse(mask[760, 1270], light)

    def test_greengrass_native_mat_edges_blocked_and_safe_helper_preserved(self):
        path = ROOT / "tests/fixtures/fs_v33a_greengrass.png"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "db794958a616959238cacc90b75e63af9ec30ccd803a781a51653a149c6ec952")
        frame = sv.read_image(path)
        full = self.vision.inspect(frame)
        quick = self.vision.inspect_body_preflight(frame, full)
        reused = self.vision.inspect_stationary_reuse(frame, full)
        self.assertTrue(quick.stage_timing["fast_preflight"])
        self.assertTrue(reused.stage_timing["stationary_reuse"])
        for view in (full, quick, reused):
            self.assertTrue(view.camp)
            self.assertEqual(view.scene_key, "greengrass_isle")
            self.assertIn(("help", (2648, 1274)),
                          [(t.kind, geo.to_native(t.point)) for t in view.targets])
            for pt in [(1606, 1350), (2220, 1370), (1920, 1546), (1920, 1210),
                       (2260, 1580), (1157, 777), (615, 970), (3167, 1990)]:
                self.assertFalse(sv.clear_drop_point(view.sweep_block, geo.to_virtual(pt)), pt)
                self.assertFalse(Engine._safe_sweep_points(view, [geo.to_virtual(pt)]), pt)
            for pt in [(2965, 1155), (2350, 1250)]:
                self.assertTrue(Engine._safe_sweep_points(view, [geo.to_virtual(pt)]), pt)

    def test_uniform_snow_and_detached_blue_patch_do_not_expand_the_mat(self):
        for floor in ((110, 90, 245), (62, 185, 180)):
            hsv = np.full((820, 1200, 3), floor, np.uint8)
            hsv[295:547, 330:704] = (110, 90, 245)  # one side, off-centre
            hsv[260:460, 500:700] = (11, 35, 253)
            hsv[260:460, 450:500] = hsv[260:460, 700:750] = (98, 248, 127)
            guards = self.vision._snorlax_guards(hsv)
            self.assertIn("snorlax_body", [g.label for g in guards])
            self.assertNotIn("snorlax_mat", [g.label for g in guards])

    def test_split_mat_and_pot_overlap_in_moving_patrol(self):
        for name, digest, edges in (
            ("split_mat", "5e62cd215e37ef25bccab2e92610f15e22a5e44159fc5ea5a5e6f6c7ccb22b02",
             [(1610, 845), (2220, 830), (2240, 820)]),
            ("mat_hud", "3ba2d2f782cb6cf4706abfeae51b8d6cc4a59b2851d0497d955d8aa665dd8cbb",
             [(1610, 685), (2220, 690), (1920, 855)]),
        ):
            path = ROOT / f"tests/fixtures/fs_v33b_{name}.png"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            frame = sv.read_image(path)
            full = self.vision.inspect(frame)
            for view in (full, self.vision.inspect_body_preflight(frame, full),
                         self.vision.inspect_stationary_reuse(frame, full)):
                self.assertTrue(view.camp)
                for pt in edges:
                    self.assertFalse(sv.clear_drop_point(view.sweep_block, geo.to_virtual(pt)), pt)
                    self.assertFalse(Engine._safe_sweep_points(view, [geo.to_virtual(pt)]), pt)
                if name == "split_mat":
                    # Same independently segmented owner as v32. Neither
                    # the overlapping cue nor the pot can be used as a tap.
                    self.assertIn(((1118, 317), (1101, 505)), [
                        (geo.to_native(t.bubble), geo.to_native(t.point))
                        for t in view.targets if t.kind == "help"])
                    for pt in [(1118, 317), (1157, 230), (1157, 73)]:
                        self.assertFalse(sv.clear_drop_point(view.sweep_block, geo.to_virtual(pt)), pt)
                        self.assertFalse(Engine._safe_sweep_points(view, [geo.to_virtual(pt)]), pt)

    def test_single_help_bubble_is_not_a_wide_facility(self):
        hsv = np.zeros((150, 210, 3), np.uint8)
        cv2.circle(hsv, (60, 70), 25, (0, 0, 255), -1)
        cv2.circle(hsv, (60, 70), 10, (15, 190, 250), 4)
        self.assertEqual(self.vision._facility_labels(hsv), [])

    def test_stationary_refresh_adds_no_permanent_or_shared_mask_changes(self):
        mask = np.zeros((geo.WORK[1], geo.WORK[0]), np.uint8)
        mask[15, 12] = 255
        mask.setflags(write=False)
        out = self.vision._refresh_guards(self.before.image, mask, mask, mask)
        for updated in out:
            self.assertEqual(updated[15, 12], 255)
            self.assertFalse(sv.clear_drop_point(updated, geo.to_virtual(self.SENT[0])))
            self.assertFalse(updated.flags.writeable)
        self.assertEqual(cv2.countNonZero(mask), 1)


class DitherTests(unittest.TestCase):
    def test_nearby_approval_does_not_release_a_rejected_native_point(self):
        frame = object()
        io = Mock(manual_wait=False, owns_input=True, frames=[(frame, None)], rule_hash="fixture",
                  input_serial=0, metrics={"inputs": 0}, last_capture_at=0.)
        io.adapter.native = geo.NATIVE_SCREEN
        io.adapter.input_args.return_value = []
        rejected, approved = (2294, 1584), (2314, 1584)
        with patch.object(cmd, "verify_snapshot"), patch.object(cmd.guard, "owner_paths", return_value=[]), \
             patch.object(cmd.guard, "rules", return_value={"sha256": "fixture"}), \
             patch.object(cmd, "send_frame_input") as send:
            sent = cmd.Phone.native_drop_taps(io, frame, [rejected, approved], lambda _: [approved])
        self.assertEqual(sent, 1)
        self.assertEqual(send.call_args.args[-2:], approved)

    def test_blob_alone_or_a_new_veto_cannot_confirm_the_original_point(self):
        pt = (2294, 1584)
        drop = sv.Target("berry", "dithered", geo.to_virtual(pt), native=pt)
        mask = np.zeros((geo.WORK[1], geo.WORK[0]), np.uint8)
        view = sv.View(True, sweep_block=mask, offscreen_drops=(drop,))
        denied = mask.copy()
        x, y = sv.reduced(drop.point)
        denied[y, x] = 255
        checked = []

        class Fake(fixture.FakeIO):
            def native_drop_taps(self, frame, points, verify):
                hits = verify(np.zeros((5, 5, 3), np.uint8))
                checked.append(hits)
                return len(hits)

        e = fixture.engine(Fake())
        e.vision = Mock(last_dither_boxes=[(2250, 1500, 2400, 1600)])
        e.vision.hidden_band_drops.return_value = []
        e.vision.dithered_drops.side_effect = [(), (drop,), (drop,), (drop,)]
        e.vision.inspect_stationary_reuse.side_effect = [replace(view, sweep_block=denied), view, view]
        e._collect_stationary = Mock(side_effect=[True, False, True])
        e._record_screen = Mock()
        e._offscreen_drops(None, "offline", replace(view, sweep_block=denied), {"position": [0, 0]})
        self.assertFalse(checked)
        for _ in range(4):
            e._offscreen_drops(None, "offline", view, {"position": [0, 0]})
        self.assertEqual(checked, [[], [], [], [pt]])
