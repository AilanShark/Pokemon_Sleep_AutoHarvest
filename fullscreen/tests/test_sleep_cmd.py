import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import sleep_cmd as cmd


class DisplayTest(unittest.TestCase):
    def test_lists_the_item_and_observed_result(self):
        self.assertEqual(cmd.display_step("ingredient fieryherb 已送出單次點擊；結果 DEPARTED"),
                         "已點取食材「火辣香草」一次，物件已離開原位")
        self.assertEqual(cmd.display_step("berry lumberry 已送出單次點擊；結果 UNKNOWN"),
                         "已點取樹果「木子果」一次，結果待確認")


class HotkeysTest(unittest.TestCase):
    def press(self, controls, keys):
        keys = list(keys)
        with (patch.object(sys.stdin, "isatty", return_value=True),
              patch.object(cmd.msvcrt, "kbhit", side_effect=lambda: bool(keys)),
              patch.object(cmd.msvcrt, "getwch", side_effect=lambda: keys.pop(0))):
            controls.poll()

    def test_pause_resume_and_stop_without_enter(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = cmd.Controls()
            c.control_dir = Path(tmp)
            with self.assertRaises(cmd.Paused):
                self.press(c, "P")
            self.press(c, "p")
            with self.assertRaises(cmd.Stopped):
                self.press(c, "Q")

    def test_keyboard_does_not_clear_external_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = cmd.Controls()
            c.control_dir = Path(tmp)
            flag = c.control_dir / "PAUSE"
            flag.touch()
            with self.assertRaises(cmd.Paused):
                self.press(c, "")
            self.assertTrue(flag.exists())
            flag.unlink()
            self.press(c, "\xe0P")  # down arrow, not a request to pause


class InputTest(unittest.TestCase):
    def setUp(self):
        self.controls = cmd.Controls()
        self.phone = cmd.Phone(self.controls, {}, {"sha256": "1"})
        self.frame = np.full((440, 200, 3), 40, np.uint8)

    def test_capture_retries_only_the_read_after_corrupt_packet(self):
        self.phone.profile["screen_geometry"] = {"width":200, "height":440}
        encoded = cmd.cv2.imencode(".png", self.frame)[1].tobytes()
        with (patch.object(self.phone,"status"), patch.object(self.controls,"wait"),
              patch.object(self.controls,"poll"), patch.object(cmd.guard,"adb",side_effect=[b"bad",encoded]) as adb):
            np.testing.assert_array_equal(self.phone.capture(), self.frame)
        self.assertEqual([call.args[0] for call in adb.call_args_list], ["exec-out","exec-out"])
        self.assertEqual(len(self.phone.frames), 1)

    def test_black_game_loading_waits_and_returns_only_the_first_visible_frame(self):
        self.phone.profile["screen_geometry"] = {"width":200, "height":440}
        self.phone.raw_capture = False
        black = cmd.cv2.imencode(".png", np.zeros_like(self.frame))[1].tobytes()
        visible = cmd.cv2.imencode(".png", self.frame)[1].tobytes()
        with (patch.object(self.phone,"status"), patch.object(self.controls,"poll"),
              patch.object(self.controls,"wait") as wait,
              patch.object(cmd.guard,"adb",side_effect=[black]*5+[visible]) as reads):
            np.testing.assert_array_equal(self.phone.capture(), self.frame)
        self.assertEqual(len(self.phone.frames), 1)
        self.assertEqual([c.args[0] for c in wait.call_args_list], [0.3,0.6,1.2,2,3])
        self.assertTrue(all(c.args[0]=="exec-out" for c in reads.call_args_list))

    def test_persistent_black_frame_preserves_evidence_and_blocks_input(self):
        self.phone.profile["screen_geometry"] = {"width":200, "height":440}
        self.phone.raw_capture = False
        black = cmd.cv2.imencode(".png", np.zeros_like(self.frame))[1].tobytes()
        with (patch.object(self.phone,"status"), patch.object(self.controls,"wait"),
              patch.object(self.phone,"evidence",return_value="offline") as evidence,
              patch.object(self.phone,"record"), patch.object(cmd.guard,"adb",return_value=black) as reads,
              self.assertRaisesRegex(cmd.guard.GuardError,"CAPTURE_INVALID")):
            self.phone.capture()
        self.assertFalse(self.phone.frames)
        self.assertEqual(reads.call_count, 9)
        evidence.assert_called_once()

    def test_foreign_lock_forbids_input(self):
        with patch.object(cmd.guard, "adb") as adb, self.assertRaisesRegex(cmd.guard.GuardError,"LOCK_HELD"):
            self.phone.tap(self.frame, 5, 5)
        adb.assert_not_called()

    def test_rejects_camp_tap_and_pan_into_green_only_ring_before_dispatch(self):
        self.frame=np.zeros((2712,1220,3),np.uint8)
        self.phone.owns_input=True
        self.phone.frames.append((self.frame,b""))
        self.phone.last_capture_at=cmd.time.monotonic()
        with (patch.object(cmd.guard,"owner_paths",return_value=[]),
              patch.object(cmd.guard,"rules",return_value={"sha256":"1"}),
              patch.object(cmd.guard,"adb") as adb):
            self.phone.camp_harvest=True
            with self.assertRaises(cmd.FrameChanged):
                self.phone.tap(self.frame,610,589)
            self.phone.camp_harvest=False
            with self.assertRaises(cmd.guard.GuardError):
                self.phone.swipe(self.frame,610,1800,610,1940,300)
            adb.assert_not_called()

    def test_exit_page_always_revalidates_and_does_not_tap_a_changed_button(self):
        self.phone.owns_input=True
        self.phone.frames.append((self.frame,b""))
        changed=self.frame.copy()
        self.phone.last_capture_at=cmd.time.monotonic()
        def verify(image):
            self.assertIs(image,changed)
            raise cmd.FrameChanged("取消已變成購買")
        with (patch.object(cmd.guard,"owner_paths",return_value=[]),
              patch.object(cmd.guard,"rules",return_value={"sha256":"1"}),
              patch.object(self.phone,"capture",return_value=changed),
              patch.object(cmd.guard,"adb") as adb,self.assertRaises(cmd.FrameChanged)):
            self.phone.exit_page(self.frame,verify)
        adb.assert_not_called()

    def test_android_back_is_only_sent_after_positive_check_and_foreground_validation(self):
        self.phone.owns_input=True
        self.phone.last_capture_at=cmd.time.monotonic()
        self.phone.frames.append((self.frame,b""))
        checked=[]
        def verify(image):
            checked.append(image is self.frame)
            from sleep_events import EventStep
            return EventStep("RECOVER_BACK",reason="好露營組合",result="CAMP_SET")
        with (patch.object(cmd.guard,"owner_paths",return_value=[]),
              patch.object(cmd.guard,"rules",return_value={"sha256":"1"}),
              patch.object(self.phone,"capture",return_value=self.frame),
              patch.object(self.phone,"status") as status,patch.object(cmd.guard,"adb") as adb):
            self.phone.exit_page(self.frame,verify,android_back=True)
        self.assertEqual(checked,[True])
        status.assert_called_once()
        adb.assert_called_once_with("shell","input","keyevent","4",timeout=5)

    def test_reject_stale_target_even_if_overall_camp_unchanged(self):
        changed = self.frame.copy()
        changed[185:215,85:115] = 215
        for points in ([(100,200)], [(40,200),(160,200)]):
            with self.assertRaisesRegex(cmd.guard.GuardError, "STALE_FRAME"):
                cmd.validate_fresh(self.frame, changed, points)

    def test_stable_target_tolerates_animation_outside_target(self):
        changed = self.frame.copy()
        changed[0:20,10:20] = 255
        cmd.validate_fresh(self.frame, changed, [(100,200)])

    def test_raw_screencap_preserves_pixels_and_checks_geometry(self):
        header = cmd.struct.pack("<IIII", 2, 1, 1, 2)
        packet = cmd.gzip.compress(header + bytes((255, 20, 1, 255, 10, 50, 100, 255)))
        self.assertEqual(cmd.decode_screencap(packet, 2, 1).tolist(), [[[1, 20, 255], [100, 50, 10]]])
        with self.assertRaises(ValueError):
            cmd.decode_screencap(packet, 1, 2)

    def test_stop_between_capture_and_input_never_submits(self):
        self.phone.owns_input = True
        self.phone.frames.append((self.frame, b""))
        self.phone.last_capture_at = cmd.time.monotonic()
        with (patch.object(cmd.guard, "owner_paths", return_value=[]),
              patch.object(cmd.guard, "rules", return_value={"sha256":"1"}),
              patch.object(self.phone, "capture", return_value=self.frame),
              patch.object(self.controls, "poll", side_effect=cmd.Stopped),
              patch.object(cmd.guard, "adb") as adb,
              self.assertRaises(cmd.Stopped)):
            self.phone.tap(self.frame, 100,200)
        adb.assert_not_called()

    def test_relocated_harvest_uses_fresh_safe_point_after_a_lighting_change(self):
        self.frame = np.zeros((2712,1220,3),np.uint8)
        self.phone.camp_harvest = True
        self.phone.owns_input = True
        self.phone.frames.append((self.frame,b""))
        self.phone.last_capture_at = cmd.time.monotonic()-9
        current = np.full_like(self.frame,190)
        def capture():
            self.phone.last_capture_at = cmd.time.monotonic()
            return current
        def identify(old,new):
            self.assertIs(old,self.frame)
            self.assertIs(new,current)
            return (407,1202)
        self.phone.before_harvest = identify
        with (patch.object(cmd.guard,"owner_paths",return_value=[]),patch.object(cmd.guard,"rules",return_value={"sha256":"1"}),
              patch.object(self.phone,"capture",side_effect=capture),patch.object(self.phone,"status"),patch.object(cmd.guard,"adb") as adb):
            self.phone.tap(self.frame,400,1200)
        adb.assert_called_once_with("shell","input","tap",407,1202,timeout=5)


class PinchPreflightTest(unittest.TestCase):
    """Run the actual Phone capture/preflight/dispatch, replacing only ADB and vision."""

    def setUp(self):
        self.controls = cmd.Controls()
        self.phone = cmd.Phone(self.controls, {"screen_geometry":{"width":1220,"height":2712}}, {"sha256":"1"})
        self.phone.owns_input = True
        self.phone.raw_capture = False
        self.frame = np.full((2712,1220,3),40,np.uint8)
        self.start = ((300,1400),(900,1400))
        self.end = ((480,1400),(720,1400))
        self.before, self.current = SimpleNamespace(camp=True), SimpleNamespace(camp=True)
        self.vision = SimpleNamespace(
            inspect=Mock(side_effect=[self.before,self.current]),
            background_change=Mock(return_value={"kind":"STABLE","shift":(0,0),"scale":1.0}),
            ground=Mock(return_value=True))

    @contextmanager
    def transport(self, current):
        packet = cmd.cv2.imencode(".png",current)[1].tobytes()
        def reply(*args, **kwargs):
            if args[0] == "exec-out":
                return packet
            if args[:2] == ("shell","monkey"):
                return "Events injected: 1\nMonkey finished"
            return ""
        with (patch.object(cmd.guard,"owner_paths",return_value=[]),
              patch.object(cmd.guard,"rules",return_value={"sha256":"1"}),
              patch.object(self.controls,"poll"), patch.object(self.phone,"status"),
              patch.object(self.phone,"record"),
              patch.object(cmd.guard,"adb",side_effect=reply) as adb):
            yield adb

    def assert_capture_only(self, adb):
        self.assertEqual(adb.call_count, 1)
        self.assertEqual(adb.call_args.args[0], "exec-out")
        self.assertEqual(self.phone.metrics["inputs"], 0)
        self.assertEqual(self.phone.input_serial, 0)
        self.assertIsNone(self.phone.last_input_at)

    def test_stable_geometry_tolerates_large_animation_and_lighting_change(self):
        for reason in ("animation", "lighting"):
            with self.subTest(reason=reason):
                self.setUp()
                current = self.frame.copy()
                if reason == "animation":
                    current[700:1100,100:1100] = 190  # away from both finger paths
                else:
                    current[:] = 95
                # This is a regression fixture: the former global pixel test
                # rejected both, despite a verified stationary safe corridor.
                with self.assertRaises(cmd.FrameChanged):
                    cmd.validate_fresh(self.frame,current,[])
                with self.transport(current) as adb:
                    self.phone.pinch(self.frame,self.start,self.end,self.vision)
                self.assertEqual(self.phone.metrics["captures"], 1)
                self.vision.background_change.assert_called_once_with(self.before,self.current)
                self.assertIs(self.vision.inspect.call_args_list[0].args[0],self.frame)
                np.testing.assert_array_equal(self.vision.inspect.call_args_list[1].args[0],current)
                commands = [call.args for call in adb.call_args_list]
                self.assertEqual(len(commands), 4)  # fresh capture, script, one gesture, cleanup
                self.assertIn("PinchZoom(300,1400,480,1400,900,1400,720,1400,16)",commands[1][1])
                self.assertEqual(commands[2][:2],("shell","monkey"))
                self.assertEqual(commands[3][:3],("shell","rm","-f"))
                self.assertEqual(commands[2][5],commands[3][3])
                self.assertEqual(self.phone.input_serial, 1)
                self.assertEqual(self.phone.metrics["inputs"], 1)
                self.assertIsNotNone(self.phone.last_input_at)
                self.assertFalse(self.phone.frames)

    def test_positive_camera_motion_requests_human_wait_without_input(self):
        for kind in ("TRANSLATED", "SCALE_CHANGED"):
            with self.subTest(kind=kind):
                self.setUp()
                self.vision.background_change.return_value = {"kind":kind,"shift":(80,0),"scale":1.2}
                with self.transport(self.frame) as adb, self.assertRaises(cmd.HumanIntervention) as error:
                    self.phone.pinch(self.frame,self.start,self.end,self.vision)
                self.assertTrue(error.exception.input_not_sent)
                self.assert_capture_only(adb)

    def test_unknown_geometry_reobserves_without_claiming_human_intervention(self):
        self.vision.background_change.return_value = {"kind":"UNKNOWN","shift":None,"scale":None}
        with self.transport(self.frame) as adb, self.assertRaises(cmd.FrameChanged) as error:
            self.phone.pinch(self.frame,self.start,self.end,self.vision)
        self.assertTrue(error.exception.input_not_sent)
        self.assertNotIsInstance(error.exception,cmd.HumanIntervention)
        self.assert_capture_only(adb)

    def test_fresh_object_on_corridor_or_second_finger_path_blocks_pinch(self):
        for obstacle_x in (600,810):
            with self.subTest(obstacle_x=obstacle_x):
                self.setUp()
                self.vision.ground.side_effect = lambda view,point: not (
                    view is self.current and abs(point[0]-obstacle_x)<=3 and abs(point[1]-1400)<=3)
                with self.transport(self.frame) as adb, self.assertRaisesRegex(cmd.FrameChanged,"新物件"):
                    self.phone.pinch(self.frame,self.start,self.end,self.vision)
                self.assertTrue(any(call.args[0] is self.before for call in self.vision.ground.call_args_list))
                self.assertTrue(any(call.args[0] is self.current and abs(call.args[1][0]-obstacle_x)<=3
                                    for call in self.vision.ground.call_args_list))
                self.assert_capture_only(adb)

    def test_unconfirmed_camp_cannot_be_overridden_by_stable_geometry(self):
        for which in ("before", "current"):
            with self.subTest(which=which):
                self.setUp()
                getattr(self,which).camp = False
                with self.transport(self.frame) as adb, self.assertRaises(cmd.FrameChanged):
                    self.phone.pinch(self.frame,self.start,self.end,self.vision)
                self.vision.background_change.assert_not_called()
                self.assert_capture_only(adb)

    def floor_for_replan(self):
        from sleep_vision import View, Vision
        masks = [np.zeros((1085,488),np.uint8) for _ in range(2)]
        for mask in masks:
            mask[550:571,80:401] = 255
        masks[1][550:571,230:251] = 0  # helper entered the original corridor
        masks[0][490:511,80:401] = 255
        masks[1][490:511,100:421] = 255
        self.before,self.current = [View(camp=True,ground_mask=mask) for mask in masks]
        self.vision.inspect.side_effect = [self.before,self.current]
        self.vision.ground.side_effect = Vision.ground
        self.vision.drag = Mock(side_effect=Vision.drag)
        return masks

    def test_replans_once_on_shared_floor_and_preserves_both_zoom_directions(self):
        for reverse in (False,True):
            with self.subTest(reverse=reverse):
                self.setUp()
                masks = self.floor_for_replan()
                originals = [mask.copy() for mask in masks]
                start,end = (self.end,self.start) if reverse else (self.start,self.end)
                with self.transport(self.frame) as adb:
                    self.phone.pinch(self.frame,start,end,self.vision)
                self.vision.drag.assert_called_once()
                replanning_view,direction = self.vision.drag.call_args.args
                self.assertEqual(direction,"left")  # drag names camera direction
                np.testing.assert_array_equal(replanning_view.ground_mask,cmd.cv2.bitwise_and(*masks))
                for actual,original in zip(masks,originals):
                    np.testing.assert_array_equal(actual,original)
                commands = [call.args for call in adb.call_args_list]
                self.assertEqual(len(commands),4)
                numbers = list(map(int,cmd.re.search(r"PinchZoom\(([0-9,]+)\)",commands[1][1])[1].split(",")))
                gesture = np.asarray(numbers[:-1]).reshape(2,4)
                new_start,new_end = gesture[:,:2],gesture[:,2:]
                self.assertFalse(np.array_equal(new_start,start))
                self.assertTrue(np.all(new_start[:,1]<1300))
                old_ratio = np.linalg.norm(np.subtract(end[1],end[0]))/np.linalg.norm(np.subtract(start[1],start[0]))
                new_ratio = np.linalg.norm(new_end[1]-new_end[0])/np.linalg.norm(new_start[1]-new_start[0])
                self.assertAlmostEqual(new_ratio,old_ratio,delta=.02)
                for old_a,old_b,new_a,new_b in zip(start,end,new_start,new_end):
                    self.assertGreater(np.dot(np.subtract(old_b,old_a),new_b-new_a),0)
                self.assertEqual(commands[2][:2],("shell","monkey"))
                self.assertEqual(self.phone.metrics["captures"],1)
                self.assertEqual(self.phone.metrics["inputs"],1)

    def test_replan_cannot_use_floor_visible_in_only_one_observation(self):
        masks = self.floor_for_replan()
        masks[1][550:571] = 0
        masks[1][490:511] = 0
        masks[1][520:541,100:421] = 255
        with self.transport(self.frame) as adb, self.assertRaisesRegex(cmd.FrameChanged,"共同安全走廊"):
            self.phone.pinch(self.frame,self.start,self.end,self.vision)
        self.vision.drag.assert_called_once()
        self.assert_capture_only(adb)

    def test_replanned_path_is_independently_checked_against_both_observations(self):
        for blocked_view in ("before","current"):
            with self.subTest(blocked_view=blocked_view):
                self.setUp()
                self.floor_for_replan()
                self.before.ground_mask[550:571,80:401] = 255
                self.current.ground_mask[550:571,80:401] = 255
                getattr(self,blocked_view).ground_mask[550:571,230:251] = 0
                self.vision.drag.side_effect = None
                self.vision.drag.return_value = self.start
                with self.transport(self.frame) as adb, self.assertRaisesRegex(cmd.FrameChanged,"前後畫面核對"):
                    self.phone.pinch(self.frame,self.start,self.end,self.vision)
                self.vision.drag.assert_called_once()
                self.assert_capture_only(adb)

    def test_replanned_path_cannot_outlive_the_five_second_observation_deadline(self):
        self.floor_for_replan()
        real_drag = self.vision.drag.side_effect
        def slow_drag(*args):
            result = real_drag(*args)
            self.phone.last_capture_at -= 6
            return result
        self.vision.drag.side_effect = slow_drag
        with self.transport(self.frame) as adb, self.assertRaisesRegex(cmd.FrameChanged,"核對逾時"):
            self.phone.pinch(self.frame,self.start,self.end,self.vision)
        self.assert_capture_only(adb)

    def test_slow_final_status_prevents_monkey_and_removes_the_unused_script(self):
        self.floor_for_replan()
        def slow_status():
            self.phone.last_capture_at -= 6
        with self.transport(self.frame) as adb:
            self.phone.status.side_effect = lambda **kwargs: slow_status() if not kwargs else None
            with self.assertRaisesRegex(cmd.FrameChanged,"送出前畫面已過期"):
                self.phone.pinch(self.frame,self.start,self.end,self.vision)
        commands = [call.args for call in adb.call_args_list]
        self.assertEqual(len(commands),3)
        self.assertIn("PinchZoom(",commands[1][1])
        self.assertEqual(commands[2][:3],("shell","rm","-f"))
        self.assertFalse(any(command[:2]==("shell","monkey") for command in commands))
        self.assertEqual(self.phone.metrics["inputs"],0)
        self.assertEqual(self.phone.input_serial,0)


if __name__ == "__main__":
    unittest.main()
