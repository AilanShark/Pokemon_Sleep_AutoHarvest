"""F.46. Game-default vertical traversal with no page detour for position or loot."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"tests")]
import sleep_loop as loop
import sleep_camera as camera
import test_fs_v26_target as fx
import test_fs_v33f_reload as reload_fx


def match(scale=1.0, dx=0, dy=0):
    return dict(scale=scale,dx=dx,dy=dy,inliers=97)


class GreenStart(unittest.TestCase):
    def setUp(self):
        self.r = reload_fx.ReloadStart("test_disabled_and_empty_carried_drops_do_not_reserve")
        self.r.setUp()
        self.addCleanup(self.r.doCleanups)
        self.r.f.phone.adapter = NS(landscape=True)

    def test_previous_cycle_drops_in_green_remain_but_do_not_reload(self):
        r = self.r
        r.f.phone.frame.scene_key = "greengrass_isle"
        r.cp.update(pending_drops=[{"id":"p","state":"SEEN"}],
                    deferred_collection=[{"id":"rescan","kind":"sweep_residual"}])
        r.start(reload_fx.LATEST)
        self.assertEqual(r.cp["scene_verification"]["observed"],"greengrass_isle")
        self.assertNotIn("pokemon_reload",r.cp)
        self.assertEqual(r.cp["tracks"][0]["id"],"b")
        self.assertEqual(r.cp["pending_drops"][0]["id"],"p")
        self.assertEqual(r.cp["deferred_collection"][0]["id"],"rescan")
        self.assertIsNone(r.s[reload_fx.KEY])

    def test_unknown_scene_cannot_trigger_optional_reload(self):
        self.r.start(reload_fx.LATEST)
        self.assertNotIn("pokemon_reload",self.r.cp)

    def test_f59_other_landscape_needs_obstruction_not_just_carried_drops(self):
        # F.59 supersedes automatic page OPEN on an unverified residual alone.
        self.r.f.phone.frame.scene_key = "taupe_hollow"
        self.r.start(reload_fx.LATEST)
        self.assertNotIn("pokemon_reload",self.r.cp)
        self.assertIsNone(self.r.s[reload_fx.KEY])
        self.assertTrue(self.r.cp["tracks"])


class GreenCamera(unittest.TestCase):
    def setUp(self):
        self.flow = fx.Flow()
        e = self.e = self.flow.engine({"zoom_required":True})
        e.io.profile = {"model":"SM-A546E","game_version":{"name":"3.10.0"}}
        e._collect_stationary = Mock(return_value=True)
        e._release_camera = Mock(return_value="ready")
        self.scene("greengrass_isle")

    def scene(self,key):
        self.a = NS(camp=True,scene_key=key,image="old")
        self.b = NS(camp=True,scene_key=key,image="latest")
        self.e.camera = NS(env=camera.environment(key,self.e.io.profile),reference=True,path=Path("test.json"))

    def check(self,a,b,expect):
        e = self.e
        e._request_center.reset_mock()
        e.camera.measure = lambda image: a if image=="old" else b
        self.assertEqual(e._confirm_camp_zoom(self.a,"native",self.b),expect)
        self.assertEqual(e._request_center.call_count,int(expect=="center"))
        e.io.native_pinch.assert_not_called()

    def test_vertical_position_is_not_why_to_enter_pokemon(self):
        self.e.camp_return_reason="社群研究"
        for dy in (-1096, 384, 787):
            self.check(match(dy=dy),match(dy=dy),"ready")
        self.flow.cp["camera_return"]="from-page"
        self.check(match(dy=-784),match(dy=-785),"ready")

    def test_offset_only_or_missing_never_schedules_a_page(self):
        for a,b in [(match(dx=40),match(dx=42)), (None,None), (None,match(.857)),
                    (match(),match(.857)),(match(1.058),match(.857)),(match(.857),match(.92))]:
            self.check(a,b,"wait")

    def test_only_persistent_scale_change_allows_calibration(self):
        for a,b in [(.85705,.85695),(1.05888,1.05850)]:
            self.check(match(a,dy=440),match(b,dy=440),"center")
        self.e._collect_stationary.return_value = False
        self.check(match(.857),match(.857),"wait")

    def test_one_frame_cannot_prove_a_scale_change(self):
        self.a = self.b
        self.check(match(.857),match(.857),"wait")

    def test_missing_first_reference_keeps_bounded_calibration(self):
        self.e.camera.reference = None
        self.check(None,None,"center")

    def test_no_second_return_for_position_alone(self):
        self.flow.cp["camera_return"]="page"
        self.check(match(dx=44),match(dx=44),"wait")

    def test_different_scene_return_keeps_original_center_check(self):
        self.scene("cyan_grass")
        self.check(match(dy=-675),match(dy=-675),"center")

    def test_tolerance_and_inconsistent_fits(self):
        for a,b in [(.985,.985),(1.015,1.015),(1,1),(.85,1.15),(.85,.88),(0,0),(float("nan"),1.06)]:
            self.assertFalse(loop.green_scale_changed(match(a),match(b)))
