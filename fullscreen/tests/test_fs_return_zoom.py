"""FullScreen return interlock. Replay observations only, with an in-memory journal."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import test_sleep_loop as base
from sleep_loop import EngineBlocked
from sleep_events import EventStep


class ReturnZoomTests(unittest.TestCase):
    def setUp(self):
        self.case = base.EngineTests("test_reject_stale_frame_never_consumes_allowance")
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.engine = self.case.engine
        self.case.data["accounts"][self.engine.account] = {"identity_status": "VERIFIED"}
        self.case.data["devices"][self.engine.profile] = {"binding_status": "VERIFIED"}
        self.engine.start()
        self.phone = self.case.phone
        self.phone.frame.scene_key = "taupe_hollow"
        self.phone.profile = {}
        self.phone.native_for = lambda frame: frame
        self.engine._collect_stationary = lambda a,b: True
        self.phone.adapter = SimpleNamespace(landscape=True, virtual=True)

    def cp(self):
        return self.engine._state()[1]

    def test_video_menu_close_automatically_checks_before_patrol(self):
        video = cv2.VideoCapture(str(ROOT / "patrol_data/datasets/fullscreen_sale_20261203/sources/Pokémon Sleep(1).mp4"))
        self.addCleanup(video.release)
        for n in (570, 580):
            video.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, image = video.read()
            self.assertTrue(ok)
            with patch.object(self.phone, "capture", return_value=image), patch.object(
                    self.engine.vision, "inspect", return_value=base.scene(camp=False)):
                self.engine._capture()
        self.assertTrue(self.engine.away_page)
        with patch("sleep_camera.Camera.measure", return_value=dict(scale=1,dx=0,dy=0)) as far:
            self.assertIn("預設鏡頭", self.engine.step())
            far.assert_called_once()
        self.assertFalse(self.cp().get("zoom_required"))
        self.assertFalse(self.phone.taps or self.phone.swipes)
        self.assertIsNone(self.engine.away_page)

    def test_skill_overlay_and_single_frame_do_not_arm(self):
        frame = np.zeros((600, 960, 3), np.uint8)
        e = self.engine
        e.skill_return = True
        for _ in range(3):
            e._observe_camp_page(frame, base.scene(camp=False))
        e.skill_return = False
        e._observe_camp_page(frame, base.scene(camp=False))
        e._observe_camp_page(frame, base.scene())
        self.assertFalse(getattr(e, "away_page", None))
        self.assertFalse(e.zoom_pending)

    def test_recovery_requires_zoom_and_preserves_latch_on_failure(self):
        e = self.engine
        with e._update() as (_, cp, __, ___):
            cp["screen_recovery"] = {"page": "RECIPE_MENU"}
            cp["position"] = [300, 200]
            cp["tracks"].append({"kind":"berry", "state":"PRESENT"})
        e._interruptions(self.phone.frame, self.phone.frame, True, self.cp())
        self.assertTrue(self.cp()["zoom_required"])
        self.assertTrue(self.cp()["tracks"][-1]["unlocated"])
        self.assertEqual(self.cp()["position"], [0, 0])
        with patch("sleep_camera.Camera.measure", side_effect=EngineBlocked("ZOOM_UNCONFIRMED")):
            with self.assertRaises(EngineBlocked):
                e.step()
        self.assertTrue(self.cp()["zoom_required"])
        self.assertFalse(self.phone.taps or self.phone.swipes)

    def test_social_cleanup_and_normal_return(self):
        e, camp = self.engine, self.phone.frame
        e.events.social = lambda *a, **k: EventStep("DONE")
        for cleanup in (True, False):
            with e._update() as (run, cp, _, __):
                run.update(social_result={"result":"ok"}, social_due=True)
                cp.update(social_phase="RETURN_MENU", social_cleanup=cleanup)
            run, cp, _ = e._state()
            e._social(camp, camp, camp, camp, run, cp)
            self.assertTrue(self.cp()["zoom_required"])
            with patch("sleep_camera.Camera.measure", return_value=dict(scale=1,dx=0,dy=0)):
                e._confirm_camp_zoom(camp, camp, camp)
            self.assertFalse(self.cp().get("zoom_required"))


if __name__ == "__main__":
    unittest.main()

