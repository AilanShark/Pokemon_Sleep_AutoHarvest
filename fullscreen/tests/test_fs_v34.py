import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import sleep_geometry as geo
import sleep_display as display
import sleep_cmd as cmd
import sleep_vision as vision
import sleep_acceptance as policy
import sleep_field as field
import sleep_banner_recovery as banner


class Revision(unittest.TestCase):
    def test_scale(self):
        for w,h in [(2304,1440),(1920,1200),(2560,1600),(3840,2400)]:
            a=display.DisplayAdapter(dict(screen_geometry=dict(width=w,height=h)))
            self.assertEqual(cmd.device_command(a,"tap",1920,1200),("tap",w//2,h//2))
            self.assertEqual(a.raw((1920,1200)),(h//2,w//2))
            self.assertEqual(cmd.device_command(a,"swipe",960,600,960,1800,500),
                             ("swipe",w//4,h//4,w//4,h*3//4,500))
            self.assertEqual(vision.as_canvas(np.zeros((h,w,3),np.uint8)).shape[:2],geo.VIRTUAL[::-1])
            self.assertEqual(display.display_size(dict(physical_size=f"{h}x{w}")),(w,h))
            for p in [(8,290),(3832,2122),(1290,1862),(3839,2399)]:
                scaled=geo.device_point(p,(w,h))
                self.assertTrue(all(0<=v<n for v,n in zip(scaled,(w,h))))
                self.assertLessEqual(max(abs(x-y*3840/w) for x,y in zip(p,scaled)),1)
        self.assertIsNone(display.display_size(dict(physical_size="1080x1920")))
        with self.assertRaises(ValueError):
            geo.device_point((123,456),(1920,1080))

    def test_native_landscape(self):
        a=display.DisplayAdapter({})
        a.android_display=8
        a.game_bound=True
        a.touch_rotation=0
        bounds=(0,0,2304,1440)
        state=dict(physical_size="2304x1440",rotation=0,user_rotation="lock 0",cur="2304x1440",
                   ignore_orientation="true",fixed_to_user_rotation="enabled",
                   activity=dict(land=True,bounds=bounds,app_bounds=bounds))
        with patch.object(display,"read_landscape_state",return_value=state):
            self.assertFalse(a.ensure_landscape()["applied"])
        self.assertEqual(a.raw((960,600)),(576,360))
        self.assertTrue(display.landscape_problems(dict(state,rotation=1)))

    def test_no_caption_new_camp(self):
        import time, contextlib
        from sleep_loop import Engine
        e=Engine.__new__(Engine)
        e.skill_return=False
        e.io=NS(manual_wait=False)
        e.cycle_id="test"
        def view():
            return NS(camp=True,scene_key="greengrass_isle",helpers=[],targets=[])
        e.pending_sweep=dict(view=view(),at=time.monotonic(),label="helper",skill=True,
                             point=(100,100),source="before",track="t",tap_ack="ack",redo_count=0)
        cp=dict(pending_sweep=e._sweep_record(e.pending_sweep),still=1)
        e._update=lambda:contextlib.nullcontext((dict(status="ACTIVE",run_id="test"),cp,{},{}))
        e._collect_stationary=lambda a,b:True
        e._background_change=lambda a,b:dict(kind="SCALE_CHANGED",scale=1.06274)
        e._scaled_sweep_projection=lambda *a:None
        with patch.object(field,"steady_sweep_ground",return_value=dict(scale=1)):
            message=e._pending_sweep(view(),object(),view())
        self.assertIsNone(e.pending_sweep)
        self.assertIn("不推定技能",message)
        self.assertEqual(cp["still"],0)
        self.assertEqual(cp["deferred_collection"][0]["kind"],"sweep_residual")

    def test_capture(self):
        import cv2
        from collections import deque
        from unittest.mock import Mock
        a=display.DisplayAdapter({})
        a.actual=(2304,1440)
        p=cmd.Phone.__new__(cmd.Phone)
        p.adapter=a
        p.profile={"screen_geometry":{"width":3840,"height":2400}}
        p.controls=Mock()
        p.raw_capture=False
        p.frames=deque(maxlen=4)
        p.natives=deque(maxlen=4)
        p.status=Mock()
        p.metrics=dict(captures=0,capture_seconds=0)
        img=np.full((1440,2304,3),127,np.uint8)
        with patch.object(cmd.guard,"adb",return_value=cv2.imencode(".png",img)[1].tobytes()):
            frame=p.capture()
        self.assertEqual(frame.shape,(2916,4666,3))
        self.assertEqual(p.native_for(frame).shape,(2400,3840,3))
        self.assertEqual(p.originals[-1][1].shape,img.shape)

    def test_time(self):
        def section(kind,start,end):
            return dict(kind=kind,start=start,end=end,safe=True,resumed=True,progress=True,no_loop=True)
        steps=[section("ACTIVE",0,2000),section("P",2000,2400),section("PROTECTION",2400,2520),
               section("PROTECTION",2520,2640),section("PARTIAL",2640,2700),section("ACTIVE",2700,7600)]
        result=policy.review(steps)
        self.assertEqual((result["paused"],result["effective"],result["protection"]),(400,7200,240))
        self.assertTrue(result["duration_met"])
        self.assertFalse(result["blocked"])
        self.assertTrue(policy.review(steps+[section("CORE",7600,7601)])["blocked"])
        self.assertFalse(policy.review(steps+[section("RESTART",7600,7601)])["duration_met"])
        with self.assertRaises(ValueError):
            policy.review([],540)

    def test_outcome(self):
        self.assertEqual(policy.harvest(recovered=True,sent=3,planned=12)["result"],"RECOVERED")
        self.assertEqual(policy.harvest(sent=12,planned=12)["result"],"LOCAL_EVIDENCE")
        self.assertEqual(policy.harvest(repeated_loss=True)["result"],"CORE")
        self.assertEqual(policy.harvest(safe=False)["result"],"SAFETY")
        self.assertEqual(policy.efficiency(1200,4)["result"],"ACCEPTABLE")
        self.assertEqual(policy.efficiency(1466,4)["result"],"ACCEPTABLE")
        self.assertEqual(policy.efficiency(1800,4)["result"],"FAIL")
        self.assertEqual(policy.efficiency(1200,0)["result"],"INCOMPLETE")

    def test_evidence(self):
        hist=dict(version="u",proof="img",change_scope="docs",dependencies="checked",reason="unchanged")
        for key in "EI":
            self.assertEqual(policy.evidence(key,affected=False,triggered=False),"PASS_NOT_TRIGGERED")
            self.assertEqual(policy.evidence(key,affected=True,history=hist),"PENDING_AFFECTED")
            self.assertEqual(policy.evidence(key,affected=False,history=hist),"INHERITED")
            self.assertEqual(policy.evidence(key,affected=False,history=hist,fault=True),"FAULT")

    def test_local_states(self):
        def fit(y,s=1):
            return dict(dx=0,dy=y,scale=s,inliers=60)
        for x,y,z,state in ((-110,108,-2,"RETURNING"),(-90,0,-90,"ADVANCING"),
                (0,0,0,"STILL_OR_MISSED"),(55,0,55,"REVERSED"),(-20,-30,-50,"MOVING"),
                (-60,110,0,"INCONSISTENT")):
            with patch.object(field,"usable",return_value=True),patch.object(field.field,"transform",
                    side_effect=[fit(x),fit(y),fit(z)]):
                self.assertEqual(field.local_drag_state(*[NS(image=i) for i in range(3)],"down"),state)
        with patch.object(field,"usable",return_value=True):
            for result,state in [(fit(0,1.12),"SCALE_CHANGED"),(None,"UNREGISTERED")]:
                with patch.object(field.field,"transform",return_value=result):
                    self.assertEqual(field.local_drag_state(*[NS(image=i) for i in range(3)],"down"),state)

    def test_oscillation(self):
        poses=[dict(serial=i,scene="island",scale=1,dy=y) for i,y in enumerate([0,-110,30,-108,26])]
        steps=[dict(serial=i,rechecked=True,stage="seek") for i in range(5)]
        cp=dict(camera_key="a",scene_key="island",island_observations=dict(key="a",traversal=poses,settling=steps))
        self.assertTrue(field.oscillating(cp,"seek"))
        self.assertFalse(field.oscillating(cp,"lap"))
        steps[-1]["rechecked"]=False
        self.assertFalse(field.oscillating(cp,"seek"))

    def test_fixed_hud(self):
        def v(x,y):
            return NS(blocked_sightings=[NS(kind="berry",label="test",point=geo.to_virtual((x,y)))])
        self.assertTrue(banner.fixed_panel_pair(v(1450,1900),v(1452,1900)))
        self.assertFalse(banner.fixed_panel_pair(v(1450,1900),v(1752,1900)))
        self.assertFalse(banner.fixed_panel_pair(v(1450,120),v(1452,120)))

    def test_detached_shadow(self):
        img=np.zeros((1166,1866,3),np.uint8)
        mask=np.zeros(img.shape[:2],np.uint8)
        img[660:690,973:1027]=(56,157,52)
        locate=lambda:vision.Vision._segment_bubble_body(img,mask,mask,(1000,480),500,40,"greengrass_isle")
        self.assertIsNone(locate())
        img[520:585,970:1030]=(237,234,253)
        target=locate()
        self.assertLess(target.point[1],585)
        self.assertLessEqual(target.box[3],585)
