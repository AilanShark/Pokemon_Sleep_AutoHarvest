"""A new Greengrass cycle must bind its fresh edge without reloading the camp."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sleep_loop import Engine
from sleep_vision import View

SCENE = "greengrass_isle"


class CameraBinding(unittest.TestCase):
    def setUp(self):
        self.e = Engine.__new__(Engine)
        self.e.camera = NS(env={"scene": SCENE}, target=False, path=Path("verified.json"),
                           wide_reference=object(), boundary=Mock())
        self.cp = {"scene_key": SCENE, "position": [0, 19], "edges": {}}
        self.view = View(True, scene_key=SCENE)
        self.frame = object()
        self.view._source_frame = lambda: self.frame
        self.e.io = NS(native_for=Mock(return_value="current-native"))

    def bind(self):
        self.e._record_boundary_view(self.cp, "down", self.view, "fresh.png")

    def test_continuous_cycle_binds_the_current_camera_when_recording_fresh_edge(self):
        self.bind()
        self.assertEqual(self.cp["camera_key"], "verified.json")
        self.assertEqual(self.cp["edge_evidence"], {"down": "fresh.png"})
        self.e.camera.boundary.assert_called_once()
        with patch("sleep_camera.greengrass_edge_match", return_value=True) as check:
            self.assertTrue(self.e._green_edge_image(self.cp, "down", self.view))
            self.e.io.native_for.assert_called_once_with(self.frame)
            check.assert_called_once_with(self.e.camera, "fresh.png", "current-native", "down")

    def test_conflicting_binding_cannot_be_overwritten_or_used(self):
        self.cp["camera_key"] = "old.json"
        self.bind()
        self.assertEqual(self.cp["camera_key"], "old.json")
        self.assertFalse(self.e._green_edge_image(self.cp, "down", self.view))
        self.e.io.native_for.assert_not_called()

    def test_no_binding_without_environment_or_wide_features(self):
        for field, val in (("target",True), ("wide_reference",None), ("env",{"scene":"taupe_hollow"})):
            with self.subTest(field=field), patch.object(self.e.camera,field,val):
                self.bind()
                self.assertNotIn("camera_key", self.cp)

    def test_other_map_does_not_inherit_view(self):
        self.cp["scene_key"] = "taupe_hollow"
        self.bind()
        self.assertNotIn("camera_key", self.cp)

    def test_missing_source_or_reference_does_not_reuse_another_capture(self):
        self.bind()
        self.assertFalse(self.e._green_edge_image(self.cp, "up", self.view))
        self.view._source_frame = lambda: None
        self.assertFalse(self.e._green_edge_image(self.cp, "down", self.view))
        self.e.io.native_for.assert_not_called()


if __name__ == "__main__":
    unittest.main()
