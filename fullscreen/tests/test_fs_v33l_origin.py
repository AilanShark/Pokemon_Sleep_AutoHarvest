"""Exercise help -> row callbacks -> group A case creation with in-memory state."""
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sleep_loop as base
from test_v13h_harvest_strategy import Strategy
from sleep_events import EventStep
from sleep_vision import Target
import sleep_geometry as geo


class SweepCaseOrigin(Strategy):
    def setUp(self):
        super().setUp()
        self.phone.adapter = base.Obj(landscape=True)
        self.phone.native_for = lambda frame: frame
        self.phone.notify = lambda kind: "submitted"
        self.phone.evidence = lambda frame, label: "fixture/" + getattr(frame, "proof", label)
        self.phone.sweep = self._send_rows
        self.enterContext(patch.object(base.loop.guard, "run_image", return_value=None))
        self.enterContext(patch.object(base.loop, "bubble_patch_cleared", return_value=True))
        self.left = self._helper(1000)
        self.right = self._helper(3000)
        self.interrupt = False
        self.report_skill = False
        self.canvas_veto = False
        self.popup = False
        self.opened = []

    @staticmethod
    def _helper(x):
        return Target("help", "heracross", (x, 1200), (x, 950),
                      owner_box=(x - 240, 1040, x + 240, 1460))

    @staticmethod
    def _food(target):
        # A 480 px wide box yields a sample exactly at the centre of row two.
        y = geo.to_native((0, target.owner_box[3]))[1] + 110
        return Target("ingredient", "honey", (target.point[0], geo.to_virtual((0, y))[1]))

    def _harvest(self, target, *, blocked=True, skill=False):
        helper = ((target.label, target.point),)
        before = base.scene(target, helpers=helper)
        before.proof = "help-%s.png" % target.point[0]
        self.phone.frame = before
        drops = (self._food(target),) if blocked else ()
        self.phone.next_scene = base.scene(camp=False) if skill else base.scene(*drops, helpers=helper)
        return self.engine._harvest(before, target, before)

    def _send_rows(self, frame, points, interval):
        # Only the phone is synthetic. Use the engine's actual preflight, probe,
        # row callback, two settling captures (or prompt pair) and case opener.
        phone = self.phone
        phone.sweep_sent = []
        phone.sweep_interrupted = None
        rows = list(dict.fromkeys(y for _, y in points))
        self.assertEqual(len(rows), 2)
        for y in rows:
            row = self.engine.before_sweep(frame, [p for p in points if p[1] == y])
            self.assertGreaterEqual(len(row), 2)
            phone.sweep_sent.extend(row)
            phone.last_input_at = time.monotonic()
            if self.engine._sweep_probe:
                if self.popup:
                    frames = [base.scene(camp=False), base.scene(camp=False)]
                    self.engine.events.popup = lambda *_: EventStep("BAG_A", reason="ground full")
                    badge = None
                else:
                    frames = [base.scene(), base.scene(*frame.targets), base.scene(*frame.targets)]
                    badge = "red"
                for i, image in enumerate(frames):
                    image.proof = "sample-%s.png" % i
                with patch.object(phone, "capture", side_effect=frames), \
                        patch("sleep_full_hud.badge_state", return_value=badge):
                    self.assertTrue(phone.after_sweep_row(row))
                # Inspect the event as soon as it opens, before _harvest returns.
                _, cp, account = self.engine._state()
                case = account["bag_events"][account["cmd_ingredient_blocked"]]
                self.opened.append((cp["pending_sweep"], case))
                break
            self.assertFalse(phone.after_sweep_row(row))
            if self.interrupt:
                self.interrupt = False
                phone.sweep_interrupted = "skill animation"
                phone.sweep_invalidated = self.canvas_veto
                phone.sweep_canvas_veto = self.canvas_veto
                if self.report_skill:
                    # Only the later visual classifier can establish a skill.
                    phone.frame = base.scene(camp=False)
                    self.engine.events.popup = lambda *_: EventStep("WAIT", reason="等待幫手技能過場結束並重認營地")
                break
        phone.sweeps.append(list(phone.sweep_sent))
        return len(phone.sweep_sent)

    def _check_case(self, target, *, immediate=True):
        self.assertEqual(len(self.opened), 1)
        pending, case = self.opened[0]
        _, cp, account = self.engine._state()
        self.assertEqual(len(account["bag_events"]), 1)
        self.assertEqual(case, account["bag_events"][account["cmd_ingredient_blocked"]])
        self.assertEqual(case["kind"], "A")
        self.assertEqual(case["sale_submission_status"], "NOT_SUBMITTED")
        self.assertFalse(case["sale_budget_reserved"])
        self.assertTrue(case["failed_drop"])
        sweep = cp["sweeps"][-1]
        self.assertEqual(sweep["result"], "BAG_BLOCKED")
        self.assertEqual(sweep["immediate"], immediate)
        origin = case["original_target_evidence"]
        self.assertIsNotNone(origin)
        self.assertEqual((origin["kind"], origin["label"]), ("help", "heracross"))
        self.assertEqual(origin["track"], pending["track"])
        self.assertEqual(origin["track"], sweep["track"])
        self.assertTrue(origin["tap_ack"])
        self.assertEqual(origin["tap_ack"], sweep["tap_ack"])
        self.assertEqual(origin["before"], "fixture/help-%s.png" % target.point[0])
        self.assertEqual(origin["before"], pending["source"])
        self.assertEqual(tuple(origin["point"]), self.phone.taps[-1])
        self.assertEqual(tuple(origin["point"]), target.point)
        self.assertEqual(tuple(origin["bubble"]), target.bubble)
        track = next(t for t in cp["tracks"] if t["id"] == origin["track"])
        self.assertEqual(track["before"], origin["before"])
        food = self._food(target)
        self.assertIn(list(geo.to_native(food.point)), sweep["sent_native"])
        if not self.popup:
            block = case["collection_block_evidence"]
            self.assertEqual(block["virtual_point"], list(food.point))
            self.assertEqual(block["ingredient"], food.label)
            self.assertEqual((block["badge_evidence"], block["settled_first"], block["settled"]),
                             tuple("fixture/sample-%s.png" % i for i in range(3)))
        return origin

    def test_first_help_has_no_previous_target(self):
        self.assertIsNone(self.engine._state()[1].get("last_target"))
        self._harvest(self.right)
        self._check_case(self.right)

    def test_red_badge_belongs_to_second_of_two_heracross(self):
        self._harvest(self.left, blocked=False)
        previous = self.engine._state()[1]["last_target"]
        self._harvest(self.right)
        origin = self._check_case(self.right)
        self.assertEqual(self.phone.taps, [self.left.point, self.right.point])
        self.assertEqual(previous["label"], origin["label"])
        for field in ("track", "point", "before"):
            self.assertNotEqual(origin[field], previous[field])

    def test_two_matching_ground_prompts_also_use_current_help(self):
        self._harvest(self.left, blocked=False)
        previous = self.engine._state()[1]["last_target"]
        self.popup = True
        self._harvest(self.right)
        origin = self._check_case(self.right)
        self.assertNotEqual(origin["track"], previous["track"])

    def test_rejected_body_tap_preserves_previous_target_and_opens_nothing(self):
        self._harvest(self.left, blocked=False)
        previous = self.engine._state()[1]["last_target"]
        self.phone.rejections = 1
        with self.assertRaises(base.FrameChanged) as caught:
            self._harvest(self.right)
        self.assertTrue(caught.exception.input_not_sent)
        _, cp, account = self.engine._state()
        self.assertEqual(cp["last_target"], previous)
        self.assertIsNone(cp["intent"])
        self.assertFalse(cp.get("pending_sweep"))
        self.assertFalse(account.get("bag_events"))
        self.assertEqual(self.phone.taps, [self.left.point])
        self.assertEqual(len(self.phone.sweeps), 1)

    def _settle(self):
        self.engine.skill_return = False
        camp = base.scene(self._food(self.right), helpers=((self.right.label, self.right.point),))
        self.phone.frame = camp
        self.engine._pending_sweep(camp, camp, camp)
        self.assertEqual(self.phone.taps, [self.right.point])
        return self._check_case(self.right, immediate=False)

    def test_skill_delays_sweep_without_losing_origin(self):
        self._harvest(self.right, skill=True)
        self.assertFalse(self.phone.sweeps)
        self.assertFalse(self.opened)
        self.assertTrue(self.engine.pending_sweep["skill"])
        self._settle()

    def test_interrupted_then_reissued_rows_keep_original_tap(self):
        self.report_skill = True
        self.interrupt = True
        self._harvest(self.right)
        first = self.engine._state()[1]["sweeps"][-1]
        self.assertEqual(first["result"], "INTERRUPTED")
        self.assertFalse(self.opened)
        origin = self._settle()
        self.assertEqual((origin["track"], origin["tap_ack"]), (first["track"], first["tap_ack"]))
        self.assertEqual(self.engine._state()[1]["sweeps"][-1]["redo_count"], 1)

    def test_ambiguous_interruption_is_not_skill_even_if_text_says_skill(self):
        self.interrupt = True
        self._harvest(self.right)
        p = self.engine.pending_sweep
        self.assertFalse(p["skill"])
        self.assertTrue(p["needs_new_owner"])
        camp = base.scene(self._food(self.right), helpers=((self.right.label, self.right.point),))
        # No second independent frame or fresh identity proof.
        self.assertIn("逐一檢查殘留", self.engine._pending_sweep(camp, camp, camp))
        _, cp, account = self.engine._state()
        self.assertEqual(cp["sweeps"][-1]["result"], "INTERRUPTED")
        self.assertFalse(account.get("bag_events"))
        self.assertIsNone(self.engine.pending_sweep)
        self.assertEqual(len(self.phone.sweeps), 1)
        self.assertEqual(self.phone.taps, [self.right.point])
        self.assertEqual(cp["deferred_collection"][-1]["tap_ack"], p["tap_ack"])

    def test_late_skill_popup_uses_same_tap_and_keeps_budget(self):
        self.interrupt = True
        self._harvest(self.right)
        p = self.engine.pending_sweep
        ack, started = p["tap_ack"], p["at"]
        self.engine.events.popup = lambda *_: EventStep("WAIT", result="INGREDIENT_SKILL_CONFIRMED",
                                                        reason="等待回營地")
        self.engine._popup(base.scene(camp=False), base.scene(camp=False))
        self.assertTrue(p["skill_observed"])
        self.assertFalse(p.get("needs_new_owner"))
        self.assertTrue(self.engine.skill_return)
        self.assertEqual((p["tap_ack"], p["at"], p["redo_count"]), (ack, started, 1))
        self.assertEqual(self._settle()["tap_ack"], ack)

    def test_confirmed_skill_cannot_clear_real_canvas_veto(self):
        self.interrupt = self.canvas_veto = self.report_skill = True
        self._harvest(self.right)
        p = self.engine.pending_sweep
        self.assertTrue(p["skill_observed"] and p["skill"])
        self.assertTrue(p["needs_new_owner"] and p["canvas_veto"])
        self.assertEqual(set(p["completed_native"]), {tuple(geo.to_native(pt)) for pt in self.phone.sweeps[0]})
        self.engine.skill_return = False
        camp = base.scene(self._food(self.right), helpers=((self.right.label, self.right.point),))
        self.assertIn("待補發", self.engine._pending_sweep(camp, camp, camp))
        self.assertIs(self.engine.pending_sweep, p)
        self.assertEqual(len(self.phone.sweeps), 1)
        self.assertFalse(self.opened)
        self.assertFalse(self.engine._state()[1].get("deferred_collection"))
