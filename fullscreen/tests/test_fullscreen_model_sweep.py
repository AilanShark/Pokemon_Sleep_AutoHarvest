"""FullScreen two-row model-foot sweeps and verified ingredient failures. No device required."""
from unittest.mock import patch
import time

import numpy as np
import test_sleep_loop as base
from test_v13h_harvest_strategy import Strategy
from sleep_events import EventStep
from sleep_vision import Target, Vision, Object, WORK
import sleep_geometry as geo


class ModelSweepTests(Strategy):
    def setUp(self):
        super().setUp()
        self.target = Target("help", "helper", (1300,820), (1295,610),
                             owner_box=(1050,700,1600,1340))

    def test_tall_model_below_feet_even_without_drops(self):
        self.tap_bubble(self.target, base.scene())
        self.assertEqual(self.kinds(), ["tap", "sweep"])
        points = self.phone.sweeps[0]
        self.assertGreater(len(points), 1)
        bottom = geo.to_native((1300,1340))[1]
        self.assertEqual({geo.to_native(p)[1]-bottom for p in points}, {40,110})
        for y in {p[1] for p in points}:
            xs = [x for x,py in points if py == y]
            self.assertGreaterEqual(len(xs), 2)
            self.assertGreaterEqual(max(xs)-min(xs), 470)
            self.assertLessEqual(max(b-a for a,b in zip(xs,xs[1:])),55)
        self.assertTrue(all(1050<=x<=1600 for x,y in points))

    def test_skill_translates_measured_bottom_not_balloon(self):
        self.tap_bubble(self.target, base.scene(camp=False))
        self.assertEqual(self.kinds(), ["tap"])
        self.case.vision.background_change = lambda *args: {"kind":"TRANSLATED", "shift":(30,215)}
        camp=base.scene()
        self.engine._pending_sweep(camp,camp,camp)
        self.assertEqual(self.kinds(), ["tap", "sweep"])
        bottom = geo.to_native((1330,1340+215))[1]
        self.assertEqual({geo.to_native(p)[1]-bottom for p in self.phone.sweeps[0]}, {40,110})

    def test_ui_avoidance_never_moves_row_into_model(self):
        view=base.scene()
        view.sweep_block=np.zeros(WORK[::-1], np.uint8)
        view.sweep_block[550:560,:]=255
        self.tap_bubble(self.target,view)
        bottom = geo.to_native((1300,1340))[1]
        self.assertEqual({geo.to_native(p)[1]-bottom for p in self.phone.sweeps[0]}, {20,110})

    def test_lone_safe_point_replaced_without_truncating_other_row(self):
        from sleep_vision import reduced
        view=base.scene()
        view.sweep_block=np.zeros(WORK[::-1],np.uint8)
        grid,_,_=self.engine._model_grid(view,"helper",self.target.point,
                       {"point":self.target.point,"owner_box":self.target.owner_box},[])
        x,y=reduced(grid[-1])
        view.sweep_block[y-5:y+6,:x-5]=255
        self.tap_bubble(self.target,view)
        pts=self.phone.sweeps[0]
        bottom=geo.to_native((1300,1340))[1]
        self.assertNotIn(grid[-1],pts)
        self.assertEqual({geo.to_native(p)[1]-bottom for p in pts},{40,90})
        self.assertTrue(all(sum(other[1]==p[1] for other in pts)>=2 for p in pts))

    def test_partial_mask_and_wide_extra_drops_keep_both_base_rows(self):
        from sleep_vision import reduced
        target=Target("help","helper",(1300,1200),(1300,980),owner_box=(1200,1090,1400,1340))
        view=base.scene(Target("berry","berry",(1550,1525)))
        view.sweep_block=np.zeros(WORK[::-1],np.uint8)
        x,y=reduced((1300,geo.to_virtual((0,geo.to_native((1300,1340))[1]+40))[1]))
        view.sweep_block[y-5:y+6,x-12:x+13]=255
        self.tap_bubble(target,view)
        pts=self.phone.sweeps[0]
        bottom=geo.to_native((1300,1340))[1]
        for offset in (40,110):
            xs=[x for x,y in pts if geo.to_native((x,y))[1]-bottom==offset]
            self.assertEqual((min(xs),max(xs)),(1040,1560))
            if offset==40:
                self.assertNotIn(1300,xs)
        self.assertLessEqual(len(pts),32)
        self.assertTrue(all(sum(other[1]==p[1] for other in pts)>=2 for p in pts))

    def test_one_safe_pixel_per_row_is_not_a_sweep(self):
        from sleep_vision import reduced
        view=base.scene()
        view.sweep_block=np.ones(WORK[::-1],np.uint8)
        grid,_,_=self.engine._model_grid(view,"helper",self.target.point,
                       {"point":self.target.point,"owner_box":self.target.owner_box},[])
        x,_=reduced(grid[0])
        view.sweep_block[:,x-4:x+5]=0
        self.tap_bubble(self.target,view)
        self.assertEqual(self.phone.sweeps,[])
        self.assertEqual(self.engine._state()[1]["sweeps"][-1]["result"],"UI_BLOCKED")

    def test_model_extends_beyond_tap_window_without_joining_rock(self):
        floor=np.full(WORK[::-1],255,np.uint8)
        floor[300:530,250:350]=0
        floor[545:566,285:310]=0
        obj=Object("helper",(300,370),(250,300,350,456),.9,"helper")
        box=Vision._sweep_owner_box(obj,floor,np.zeros_like(floor),(300,280),296,31)
        self.assertEqual(box[3],530)

    def prepare(self, returned=True):
        self.food=Target("ingredient","honey",(620,1450))
        self.phone.adapter=base.Obj(landscape=True)
        self.phone.native_for=lambda f:f
        self.phone.notify=lambda k:"submitted"
        self.phone.last_input_at=time.monotonic()
        self.phone.frame=base.scene(self.food) if returned else base.scene()
        self.engine._sweep_probe=(base.scene(self.food),[self.food],self.phone.frame)
        self.engine._sweep_blocked=False

    def test_full_and_bounced_opens_normal_event(self):
        self.prepare()
        with patch("sleep_full_hud.badge_state",return_value="red"):
            self.assertTrue(self.engine._after_sweep_row([self.food.point]))
        acct=self.engine._state()[2]
        row=acct["bag_events"][acct["cmd_ingredient_blocked"]]
        self.assertTrue(row["failed_drop"])
        self.assertEqual(row["sale_phase"],"DISMISS")
        self.assertFalse(row["sale_budget_reserved"])
        self.assertEqual(row["sale_budget_total"],11)

    def test_missed_or_collected_item_does_not_trigger_sale_with_full_badge(self):
        with patch("sleep_full_hud.badge_state", return_value="red"):
            self.prepare(returned=True)
            self.assertFalse(self.engine._after_sweep_row([(950, 1450)]))
            self.assertFalse(self.engine._state()[2].get("cmd_ingredient_blocked"))
            self.prepare(returned=False)
            self.assertFalse(self.engine._after_sweep_row([(620, 1450)]))
            self.assertFalse(self.engine._state()[2].get("cmd_ingredient_blocked"))

    def test_space_to_gray_with_overlapping_food_requires_another_attempt(self):
        self.prepare(returned=True)
        with patch("sleep_full_hud.badge_state", side_effect=["gray", "space"]):
            self.assertFalse(self.engine._after_sweep_row([self.food.point]))
        self.assertFalse(self.engine._state()[2].get("cmd_ingredient_blocked"))

    def test_popup_must_be_ground_full_twice(self):
        for kind in ("BAG_B","BAG_A"):
            self.prepare()
            self.phone.frame=base.scene(camp=False)
            self.engine.events.popup=lambda *a:EventStep(kind, (100,110))
            with patch("sleep_full_hud.badge_state",return_value=None):
                self.assertTrue(self.engine._after_sweep_row([self.food.point]))
            self.assertEqual(bool(self.engine._state()[2].get("cmd_ingredient_blocked")),kind=="BAG_A")
