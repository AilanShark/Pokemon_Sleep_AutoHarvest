from unittest.mock import patch
from test_v13h_harvest_strategy import Strategy
from sleep_vision import Target
import test_sleep_loop as base
import sleep_geometry as geo


class ImmediateTests(Strategy):
    def setUp(self):
        super().setUp()
        self.phone.adapter = base.Obj(landscape=True)
        self.target = Target("help","helper",(1300,820),(1295,610),owner_box=(1050,700,1600,1340))
        self.events = []
        for name in ("tap","capture","sweep","wait"):
            method = getattr(self.phone,name)
            def record(*args, name=name, method=method, **kwargs):
                self.events.append(name)
                return method(*args, **kwargs)
            setattr(self.phone,name,record)

    def test_one_capture_no_wait_before_sweep_even_if_present(self):
        self.tap_bubble(self.target,base.scene(self.target))
        i = self.events.index("tap")
        self.assertEqual(self.events[i:i+4],["tap","capture","sweep","capture"])
        self.assertTrue(self.engine._state()[1]["sweeps"][-1]["immediate"])

    def test_only_residuals_after_dual_row(self):
        v=base.scene(Target("berry","berry",(1300,1510)))
        self.tap_bubble(self.target,v)
        self.assertEqual(len({p[1] for p in self.phone.sweeps[0]}),2)
        self.assertEqual(self.kinds(),["tap","sweep"])

    def test_skill_must_relocate_first(self):
        self.tap_bubble(self.target,base.scene(camp=False))
        self.assertEqual(self.kinds(),["tap"])
        self.assertTrue(self.engine.pending_sweep["skill"])
        self.engine.skill_return=False
        v=base.scene()
        self.engine._pending_sweep(v,v,v)
        self.assertEqual(self.kinds(),["tap","sweep"])
        self.assertFalse(self.engine._state()[1]["sweeps"][-1]["immediate"])

    def test_moving_camera_no_blind_sweep(self):
        self.case.vision.motion_result="MOVED"
        with patch.object(self.engine,"_collect_stationary",return_value=False):
            self.engine._harvest(self.phone.frame,self.target,self.phone.frame)
        self.assertEqual(self.kinds(),["tap"])
        self.assertIsNotNone(self.engine.pending_sweep)
