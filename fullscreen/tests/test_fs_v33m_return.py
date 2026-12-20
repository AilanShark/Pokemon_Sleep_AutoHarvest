"""An earlier visit does not substitute for a new two-frame scale proof."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"tests")]
import test_fs_v33g_policy as policy


class PostReturn(unittest.TestCase):
    def setUp(self):
        self.fx = policy.GreenCamera()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.fx.flow.cp["camera_return"] = "earlier-page"

    def test_missing_support_after_return(self):
        self.fx.check(None, None, "wait")
        self.assertNotIn("camera_candidate", self.fx.flow.cp)
        self.assertEqual(self.fx.flow.cp["camera_return"], "earlier-page")

    def test_second_look_does_not_replace_two_frames(self):
        self.fx.check(None, policy.match(.857), "wait")
        self.fx.check(policy.match(1.058), policy.match(.857), "wait")
        self.fx.check(policy.match(), policy.match(.857), "wait")
        self.fx.a = self.fx.b
        self.fx.check(policy.match(.857), policy.match(.857), "wait")
        self.assertNotIn("camera_candidate", self.fx.flow.cp)

    def test_unchanged_vertical_position_needs_no_visit(self):
        self.fx.check(None, policy.match(dy=-990), "ready")
        self.fx.check(None, policy.match(dx=33), "wait")

    def test_real_confirmed_scale_drift_still_uses_return_pair(self):
        self.fx.check(policy.match(.8572),policy.match(.85737), "center")
        self.assertIn("camera_candidate", self.fx.flow.cp)

    def test_no_reference_still_requires_second_visit(self):
        self.fx.e.camera.reference = None
        self.fx.check(None, None, "center")
        self.assertIn("camera_candidate", self.fx.flow.cp)
