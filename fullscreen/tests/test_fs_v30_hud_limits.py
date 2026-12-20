"""FullScreen HUD framing limits. All inputs are recorded in memory."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
import json
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import patrol_guard as guard
from sleep_loop import Engine, EngineBlocked, FrameChanged, HUD_OWNER_UNCERTAIN
from sleep_vision import Target, View


def helper(label, x=2000, y=2360):
    return Target("help", label, (x, y), (x + 90, y - 140), owner_box=(x - 60, y - 90, x + 60, y + 120))


class HudAccounting(unittest.TestCase):
    def setUp(self):
        self.run = dict(trigger_count=403, completed_laps=0, direction_stages=[], attempts={})
        self.cp = dict(position=[0, 0], edges={}, seek="down", tracks=[], pending_drops=[])
        self.engine()

    def engine(self):
        e = self.e = Engine.__new__(Engine)
        @contextmanager
        def edit():
            yield self.run, self.cp, {}, {}
        e._update = edit
        e.io = NS(adapter=NS(landscape=True), swipe=Mock(), evidence=Mock(return_value="image"), wait=Mock())
        e.vision = NS(ground=lambda *args: True, drag=lambda *args: ((940, 1500), (940, 900)),
                      motion=lambda *args: "MOVED", last_shift=(0, -10))
        e._capture = lambda: ("after", View(True))
        e._remember_drops = Mock()
        e.captured_at = 0
        e._hud_camera = lambda native: (None, {"reference": "calibration", "offset": [0, 0]})
        e._hud_row_side = lambda target: self.side
        self.side = "down"

    def pan(self, target, *nearby):
        view = View(True, (target, *nearby))
        self.e._hud_decoded_this_step = False
        return self.e._hud_reframe(view, "before", view, self.run, self.cp, target)

    def test_alternating_helpers_retain_caps_across_sides_and_process_restart(self):
        a, b = helper("heracross"), helper("pikachu", 2600)
        for t in (a, a, b):
            self.assertIsInstance(self.pan(t), str)
        self.cp = json.loads(json.dumps(self.cp))
        self.engine()
        self.side = "up"
        self.assertIsInstance(self.pan(a), str)
        self.assertIsNone(self.pan(a))
        self.assertIsInstance(self.pan(b), str)
        self.assertEqual(len(self.cp["hud_pan_receipts"]), 5)
        self.assertEqual(sum(self.run["attempts"].values()), 5)

    def test_stage_6_across_sides_and_return_to_previously_used_stage(self):
        for i in range(6):
            self.side = ("up", "down")[i % 2]
            self.assertIsInstance(self.pan(helper(str(i), 500 * i)), str)
        self.assertIsNone(self.pan(helper("new")))
        self.cp["seek"] = None
        self.assertIsInstance(self.pan(helper("new")), str)
        self.cp["seek"] = "down"
        self.assertIsNone(self.pan(helper("another")))
        self.assertEqual(self.e.io.swipe.call_count, 7)

    def test_cycle_18_combines_both_sides_and_retains_24_drag_limit(self):
        self.run["attempts"] = {"hud-reframe:up": 10, "hud-reframe:down": 8}
        self.assertIsNone(self.pan(helper("fresh")))
        self.e.io.swipe.assert_not_called()
        self.run["attempts"]["patrol:lap-1-up"] = 24
        self.e._restart_from_start = lambda *args: False
        self.e._limit_recovery = lambda key: "test"
        self.e._halt = Mock(side_effect=EngineBlocked("24"))
        with self.assertRaises(EngineBlocked):
            self.e._move(View(True), None, View(True), self.run, self.cp, "patrol:lap-1-up", "up")
        self.e.io.swipe.assert_not_called()

    def test_v28d_replay_identity_same_balloon_generic_and_specific_body_pose(self):
        generic = Target("help", "helper", (3186, 1140), (3338, 1005))
        named = Target("help", "heracross", (3286, 1148), (3338, 1006))
        for t in (generic, named, generic):
            self.assertIsInstance(self.pan(t), str)
        self.assertIsNone(self.pan(named))
        self.assertEqual(self.e.io.swipe.call_count, 3)

    def test_close_generic_label_change_is_uncertain_and_other_distinct_helper_can_pan(self):
        a, b, far = helper("helper"), helper("heracross", 2060), helper("pikachu", 2900)
        for _ in range(3):
            self.assertIsInstance(self.pan(a, b), str)
        self.assertIs(self.pan(b, a), HUD_OWNER_UNCERTAIN)
        self.assertIsInstance(self.pan(far, a, b), str)
        self.assertEqual(self.e.io.swipe.call_count, 4)

    def test_rejected_and_prepath_wait_charge_nothing_even_with_stale_edge_motion(self):
        t = helper("heracross")
        self.cp["last_motion"] = "CALIBRATED_LIMIT"
        drag = self.e.vision.drag
        self.e.vision.drag = lambda *args: None
        self.assertIn("未送出操作", self.pan(t))
        self.assertEqual(self.cp["hud_pan_receipts"], {})
        self.assertNotIn("hud_pan_edges", self.cp)
        self.e.vision.drag = drag
        self.e.io.swipe.side_effect = FrameChanged("stale")
        with self.assertRaises(FrameChanged):
            self.pan(t)
        self.assertFalse(self.cp["hud_pan_receipts"])
        self.assertEqual(self.cp["hud_pan_stage_counts"]["patrol:seek-down"], 0)
        self.assertEqual(self.run["attempts"]["hud-reframe:down"], 0)

    def test_uncertain_delivery_preserves_attempt_and_owner_on_disk_boundary(self):
        self.e.io.swipe.side_effect = OSError("lost acknowledgement")
        with self.assertRaises(OSError):
            self.pan(helper("heracross"))
        self.assertEqual(self.run["attempts"]["hud-reframe:down"], 1)
        cp = json.loads(json.dumps(self.cp))
        self.assertEqual(cp["hud_pan_receipts"]["down:1"]["owners"][0]["label"], "heracross")
        self.assertEqual(cp["hud_pan_stage_counts"]["patrol:seek-down"], 1)
        self.assertEqual(cp["intent"]["status"], "PLANNED")

    def test_only_this_edge_pose_allows_the_existing_legal_fallback(self):
        self.e.vision.motion = lambda *args: "NO_MOVEMENT_CONFIRMED"
        self.assertIsInstance(self.pan(helper("heracross")), str)
        self.assertIsNone(self.pan(helper("heracross")))
        self.e._hud_camera = lambda _: (None, {"reference": "calibration", "offset": [0, 200]})
        self.assertIsInstance(self.pan(helper("pikachu", 2800)), str)

    def test_unattributed_legacy_inputs_are_not_evidence_of_another_helper_reaching_cap(self):
        self.run["attempts"] = {"hud-reframe:up": 3}
        self.cp["hud_reframe_stage"] = {"stage": "previous", "count": 3}
        self.assertIs(self.pan(helper("heracross")), HUD_OWNER_UNCERTAIN)
        self.e.io.swipe.assert_not_called()
        self.cp["edges"]["down"] = 0
        self.assertIsNone(self.pan(helper("heracross")))

    def test_legacy_stage_count_is_inherited_and_proven_distinct_owners_can_continue(self):
        self.run["attempts"] = {"hud-reframe:up": 5}
        self.cp["hud_reframe_stage"] = {"stage": "patrol:seek-down", "count": 5}
        self.cp["hud_pan_receipts"] = {f"up:{n}": {"owners": [{"label": "pikachu"}]} for n in range(1, 6)}
        self.cp["hud_pan_stage_counts"] = {"patrol:seek-down": 5}
        self.assertIsInstance(self.pan(helper("heracross")), str)
        self.assertIsNone(self.pan(helper("different")))

    def test_legacy_images_use_separate_observer_with_bounded_work_and_persist_results(self):
        self.run["attempts"] = {"hud-reframe:up": 3}
        self.cp["hud_reframe_stage"] = {"stage": "patrol:seek-down", "count": 3}
        old = helper("pikachu", 500)
        self.e._legacy_hud_sources = lambda r, c: {f"up:{n}": {"source": str(n), "stage": "patrol:seek-down"} for n in range(1, 4)}
        self.e._hud_history = Mock(return_value=View(True, (old,)))
        self.e._hud_row_side = lambda target: "up" if target == old else "down"
        self.assertIsInstance(self.pan(helper("heracross")), str)
        self.assertEqual(self.e._hud_history.call_count, 1)
        self.assertIn("owners", self.cp["hud_pan_receipts"]["up:1"])
        self.assertNotIn("owners", self.cp["hud_pan_receipts"]["up:2"])
        self.assertEqual(self.cp["hud_pan_stage_counts"]["patrol:seek-down"], 4)

    def test_cycle_402_three_measured_pairs_use_registered_balloon_and_body_boxes(self):
        # Source summary lines 195, 206, 215 of cmd-162318-9ff484eb.
        examples = [
            (-371, (3186, 2351), (3338, 2216), (3091, 2278, 3531, 2586),
             (3336, 2196), (3338, 1846), (3091, 1953, 3586, 2343)),
            (-358, (3186, 2376), (3338, 2241), (3091, 2303, 3531, 2586),
             (3316, 2248), (3338, 1881), (3098, 1998, 3576, 2381)),
            (-268, (3186, 2361), (3338, 2226), (3091, 2288, 3531, 2586),
             (3318, 2333), (3338, 1958), (3106, 2078, 3573, 2456)),
        ]
        for dy, body, bubble, box, next_body, next_bubble, next_box in examples:
            a = Target("help", "helper", body, bubble, owner_box=box)
            b = Target("help", "heracross", next_body, next_bubble, owner_box=next_box)
            old = self.e._hud_owner(a, View(True, (a,)))
            fresh = self.e._hud_owner(b, View(True, (b,)))
            self.assertIs(self.e._hud_matches(old, fresh, (0, dy)), True)
            self.assertIsNone(self.e._hud_matches(old, dict(fresh, box=None), (0, dy)))
            self.assertIsNone(self.e._hud_matches(old, dict(fresh, box=(1, 2, 30, 40)), (0, dy)))
            neighbour = Target("help", "pikachu", (next_body[0] + 90, next_body[1]),
                               (next_bubble[0] + 75, next_bubble[1]))
            crowded = self.e._hud_owner(b, View(True, (b, neighbour)))
            self.assertIsNone(self.e._hud_matches(old, crowded, (0, dy)))
            self.assertIsNone(self.e._hud_matches(old, dict(fresh, bubble=(next_bubble[0]+30, next_bubble[1])), (0, dy)))

    def test_far_generic_alone_does_not_prove_a_new_helper(self):
        a = helper("helper")
        for _ in range(3):
            self.assertIsInstance(self.pan(a), str)
        self.assertIs(self.pan(helper("helper", 2900)), HUD_OWNER_UNCERTAIN)
        self.assertEqual(self.e.io.swipe.call_count, 3)

    def test_isolated_generic_gets_confirmed_species_and_frees_other_named_owner(self):
        generic, named = helper("helper"), helper("heracross")
        for target in (generic, named, named):
            self.assertIsInstance(self.pan(target), str)
        self.assertIsNone(self.pan(named))
        self.assertIsInstance(self.pan(helper("pikachu")), str)
        self.assertEqual(self.cp["hud_pan_receipts"]["down:1"]["owners"][0]["label"], "heracross")

    def test_two_helpers_visible_together_can_use_separate_budgets(self):
        a, b = helper("helper", 2000), helper("helper", 2800)
        for _ in range(3):
            self.assertIsInstance(self.pan(a, b), str)
        self.assertIsInstance(self.pan(b, a), str)
        self.assertEqual(self.e.io.swipe.call_count, 4)

    def test_legacy_reentry_and_unattributed_stage_do_not_release_a_budget(self):
        self.run["attempts"] = {"hud-reframe:up": 6}
        self.e._legacy_hud_sources = lambda *args: {f"up:{n}": {"stage": "patrol:seek-down"} for n in range(1, 7)}
        self.cp["seek"] = None
        self.assertIs(self.pan(helper("pikachu")), HUD_OWNER_UNCERTAIN)
        self.cp["seek"] = "down"
        self.assertIsNone(self.pan(helper("pikachu")))
        self.e.io.swipe.assert_not_called()

    def test_no_path_legacy_counter_does_not_grant_premature_fallback(self):
        self.run["attempts"] = {"hud-reframe:up": 1}
        self.e._legacy_hud_sources = lambda *args: {"up:1": {"stage": "patrol:seek-down"}}
        self.cp["hud_reframe_stage"] = {"stage": "patrol:seek-down", "count": 6}
        self.assertIsInstance(self.pan(helper("heracross")), str)
        self.assertEqual(self.cp["hud_pan_stage_counts"]["patrol:seek-down"], 2)

    def test_final_capture_rejects_single_different_nearby_named_owner(self):
        e = self.e
        e.cycle_id = "test"
        original = helper("heracross")
        nearby = helper("pikachu", 2020)
        e.planned_swipe_view = View(True, (original,))
        current = View(True, (nearby,))
        current._stationary_ref_id = id(e.planned_swipe_view)
        e.swipe_ignore_hud_target = original
        e.registrations = {}
        e._state = lambda: (self.run, self.cp, {})
        e.vision.inspect_stationary_reuse = lambda *args: current
        with self.assertRaisesRegex(FrameChanged, "幫手歸屬改變"):
            e.before_swipe("earlier", "fresh")
        e.io.swipe.assert_not_called()

    def test_stage_log_reconstructs_seek_turn_and_lap_stage_before_migration(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(guard, "DATA", Path(temp)):
            folder = Path(temp) / "runs" / "2026-12-11" / "cmd-stage"
            folder.mkdir(parents=True)
            prefix = "2026-12-11T17:42:00.000+08:00  "
            self.run["started_at"] = "2026-12-11T17:41:59.000+08:00"
            evidence = prefix + "垂直位移 hud-reframe:up 路徑=x 前後幀=['dir/" + "f" * 64 + ".png', 'after']"
            lines = [prefix + "循環 403，已完成 0/4 圈", evidence, prefix + "第 403 循環・hud-reframe:up・第 1 次",
                     prefix + "尋找起始邊界向下 雙幀核對垂直端點 down，換向（0/4 圈）", evidence,
                     prefix + "第 403 循環・hud-reframe:up・第 2 次"]
            (folder / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
            rows = Engine._legacy_hud_sources(self.run, self.cp)
            self.assertEqual([row["stage"] for row in rows.values()], ["patrol:seek-down", "patrol:lap-1-up"])

    def test_legacy_log_crosschecks_trigger_side_timestamp_and_preimage(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(guard, "DATA", Path(temp)):
            folder = Path(temp) / "runs" / "2026-12-11" / "cmd-test"
            images = folder / "screenshots"
            images.mkdir(parents=True)
            png = "c" * 64 + ".png"
            (images / png).touch()
            prefix = "2026-12-11T17:42:00.000+08:00  "
            evidence = prefix + "垂直位移 hud-reframe:up 路徑=x 前後幀=['dir/" + png + "', 'after']"
            good = prefix + "幫手位於上方：第 403 循環・hud-reframe:up・第 1 次"
            lines = [evidence, good, evidence, good.replace("403", "402").replace("第 1 次", "第 2 次"),
                     evidence, good.replace("up", "down").replace("第 1 次", "第 3 次")]
            (folder / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
            self.run["started_at"] = "2026-12-11T17:40:00.000+08:00"
            result = Engine._legacy_hud_sources(self.run, self.cp)
            self.assertEqual(result, {"up:1": {"source": str(images / png), "stage": None}})

