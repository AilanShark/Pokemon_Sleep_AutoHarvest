from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sleep_loop as fixture
from sleep_vision import Target
import sleep_loop as loop


class FullScreenBubbleTests(unittest.TestCase):
    def setUp(self):
        test = fixture.EngineTests('test_reject_stale_frame_never_consumes_allowance')
        test.setUp()
        self.addCleanup(test.doCleanups)
        self.case = test
        test.data['accounts'].setdefault(test.engine.account, {"identity_status":"VERIFIED"})
        test.engine.start()
        self.t = Target("help", "helper", (1408,768), (1408,598))

    def test_footprint_independent_of_canvas_width(self):
        before = np.zeros((850,4666,3), np.uint8)
        empty = before.copy()
        before[570:626,1380:1436] = 255
        before[588:608,1398:1418] = 0
        self.assertTrue(loop.bubble_patch_cleared(before, (empty, empty), self.t.bubble))
        self.assertFalse(loop.bubble_patch_cleared(before, (empty, before), self.t.bubble))
        self.assertFalse(loop.bubble_patch_cleared(before, (empty,), (8,598)))
        self.assertFalse(loop.bubble_patch_cleared(before, (), self.t.bubble))

    def test_generic_cleared_then_new_bubble_same_cycle(self):
        phone, engine = self.case.phone, self.case.engine
        with patch.object(loop, "bubble_patch_cleared", return_value=True):
            for i in range(2):
                phone.frame = fixture.scene(self.t)
                phone.next_scene = fixture.scene()
                engine.recent_view = None
                self.assertIn("BUBBLE_CLEARED", engine.step())
        self.assertEqual(len(phone.taps), 2)
        records = self.case.run_state()['cmd_checkpoint']['tracks']
        self.assertEqual([t["attempts"] for t in records], [1,1])
        self.assertNotEqual(records[0]['id'], records[1]['id'])

    def test_bobbing_balloon_still_present_keeps_retry_limit(self):
        phone, engine = self.case.phone, self.case.engine
        moved = Target('help','helper',(1448,778),(1448,598))
        phone.frame = fixture.scene(self.t)
        phone.next_scene = fixture.scene(moved)
        with patch.object(loop, 'bubble_patch_cleared', return_value=True):
            self.assertIn('PRESENT',engine.step())
            self.assertIn('PRESENT',engine.step())
        run = self.case.run_state()
        self.assertFalse(engine._eligible(moved, run, run['cmd_checkpoint'], {}, phone.frame))
        self.assertEqual(len(phone.taps),2)

    def test_generic_historical_clearance_needs_local_clear_site(self):
        engine = self.case.engine
        origin = fixture.scene(self.t)
        origin.image = np.zeros((1166,1866,3), np.uint8)
        origin.image[226:252,550:576] = 255
        other = Target('help','helper',(3400,1200),(3400,1000))
        after = fixture.scene(other)
        after.image = np.zeros_like(origin.image)
        with patch.object(engine,'_registered_shift',return_value=(0,0)):
            self.assertTrue(engine._owner_without_bubble(origin,self.t,after))
            after.targets = (self.t,)
            self.assertFalse(engine._owner_without_bubble(origin,self.t,after))
            after.targets = ()
            after.unresolved_bubbles = ('help',)
            self.assertFalse(engine._owner_without_bubble(origin,self.t,after))


if __name__ == '__main__':
    unittest.main()
