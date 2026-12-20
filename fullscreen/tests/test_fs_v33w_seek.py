"""F.59. Seek recovery shares the visit lock but cannot write a skill receipt."""
import copy
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch

import sleep_skill_zoom as z
import test_fs_v33t_zoom as prior


class Seek(unittest.TestCase):
    def setUp(self):
        self.f=f=prior.VisitTests("test_normal_return_two_nav_actions_no_old_targets_or_lap")
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.e,self.io,self.r,self.c,self.a,self.s=f.e,f.io,f.run,f.cp,f.owner,f.session
        self.e._skill_zoom_token=None
        self.c.pop("skill_zoom")
        self.c.pop("target_origin")
        self.io.directory=Path(z.guard.DATA)/"runs"/"2026-12-15"/"cmd-offline"
        self.e.camera=NS(target=False,data=dict(source="live-observed"),path=Path("local.json"))
        self.io.input_serial=10
        self.r.update(attempts={z._SEEK:10},stage_recovery_history=[dict(at=f.stamp(-210),stage=z._SEEK,
                       reason="BOUNDARY_UNCONFIRMED：patrol:seek-down 已達 24 次拖曳",attempts={z._SEEK:24})])
        poses=[];steps=[]
        for i,y in enumerate((2,-193,-38,-183,-74,8,-162,-92,28,-117),1):
            poses.append(dict(serial=i,at=f.stamp(-180+i*16),dy=y,scale=1.,scene=z._GREEN))
            paths=[str(self.io.directory/"screenshots"/("%064x.png"%(i*2+j)))for j in (1,2)]
            steps.append(dict(stage=z._SEEK,serial=i,rechecked=True,before_after=paths))
        self.c.update(seek="down",last_stage=z._SEEK,camera_key="local.json",
              field_binding=dict(at=f.stamp(-300),base=f.env,mode="observed",key="local.json"),
              island_observations=dict(scene=z._GREEN,key="local.json",traversal=poses,settling=steps))
        self.base=dict(hashes=["r1","r2"],key="default")
        self.fakefit=[prior.fit(1.125,-120,-1387)]*8
        self.selected=[(dict(serial=i,dy=y,path=str(i),fits=self.fakefit[:2]),i)for i,y in ((2,4),(4,-30))]
        for method,answer in (("_seek_landmarks",(self.base,self.selected)),("_seek_scale",self.fakefit),("_live",True)):
            w=patch.object(z,method,return_value=answer)
            setattr(self,method,w.start())
            self.addCleanup(w.stop)

    def reserve(self,name="stable"):
        _,a,f,b=self.f.frames(name)
        return z.propose_seek(self.e,self.r,self.c,self.a,a,f,b)

    def test_no_oscillation_or_no_protection_or_old_proof(self):
        for values in ((0,)*10,range(0,700,70),(0,-300,90,-190,-90,0,-100,0,-100,-180)):
            c=copy.deepcopy(self.c)
            for t,y in zip(c["island_observations"]["traversal"],values):
                t["dy"]=y
            self.assertFalse(z._seek_window(self.r,c,10,self.f.stamp(),self.io.directory))
        self.r["stage_recovery_history"]=[]
        self.assertTrue(z._seek_window(self.r,self.c,10,self.f.stamp(),self.io.directory))
        for key,value in (("attempts",{z._SEEK:9}),):
            run=dict(self.r,**{key:value})
            self.assertFalse(z._seek_window(run,self.c,10,self.f.stamp(),self.io.directory))
        for i,t,d in ((9,0,self.io.directory),(10,90,self.io.directory),(10,0,Path("other"))):
            self.assertFalse(z._seek_window(self.r,self.c,i,self.f.stamp(t),d))

    def test_attempts_survive_rebinding_but_poses_do_not(self):
        laps=self.r["completed_laps"]
        self.r["attempts"][z._SEEK]=24
        self.r["stage_recovery_history"]=[]
        self.assertTrue(self.reserve())
        self.assertNotIn("skill_zoom",self.c)
        self.assertEqual(self.r["completed_laps"],laps)

    def test_distinct_same_stage_same_camera_required(self):
        for field,index,key,value in (("traversal",2,"serial",4),("traversal",6,"dy",float("nan")),
                ("traversal",3,"scale",1.08),("settling",2,"rechecked",False),
                ("settling",4,"stage","patrol:lap-1-up"),("settling",5,"before_after",None)):
            c=copy.deepcopy(self.c)
            c["island_observations"][field][index][key]=value
            self.assertFalse(z._seek_window(self.r,c,10,self.f.stamp(),self.io.directory))
        for key,value in (("seek",None),("camera_key","other"),("scene_key","taupe_hollow")):
            self.assertFalse(z._seek_window(self.r,dict(self.c,**{key:value}),10,self.f.stamp(),self.io.directory))

    def test_no_opening_under_priority_or_control(self):
        for obj,k,v in ((self.r,"social_due",True),(self.a,"social_schedule",{"pending_slot":"slot"}),
                (self.r,"status","PAUSED"),(self.a,"active_bag_event_id","missing"),
                (self.c,"pending_sweep",{"actor":"any"}),(self.c,"station_reset",{"status":"RESERVED"}),
                (self.c,"deferred_collection",[{"kind":"sweep_residual"}]),
                (self.c,"target_origin",{"key":"a"}),(self.c,"skill_zoom",{"state":"WAIT_PROTECTION"}),
                (self.s,"skill_zoom_visit",{"state":"RETURNED","run":"old"}),
                (self.s,"drop_reload_reserved_at",self.f.stamp(-300))):
            with self.subTest(k=k),patch.dict(obj,{k:v}):
                self.assertFalse(self.reserve())
        for key,value in (("manual_wait",True),("owns_input",False),("pokemon_reload_enabled",False)):
            with patch.object(self.io,key,value):
                self.assertFalse(self.reserve())
        self._seek_landmarks.assert_not_called()
        self.io.tap_native.assert_not_called()

    def test_evidence_and_button_must_be_fresh(self):
        self._seek_scale.return_value=None
        self.assertFalse(self.reserve())
        self._seek_scale.return_value=self.fakefit
        self.e._seek_probe=None
        self.assertTrue(self.reserve())
        self.e._pokemon_reload(*self.f.frames("stable"))
        self.assertEqual(self.c["seek_zoom"]["state"],"CANCELLED")
        self.assertNotIn("pokemon_reload",self.c)
        self.io.tap_native.assert_not_called()
        self.assertFalse(self.reserve())

    def test_no_replay_after_new_input(self):
        self.assertTrue(self.reserve())
        self.io.input_serial+=1
        self.e._pokemon_reload(*self.f.frames("open"))
        self.io.tap_native.assert_not_called()
        self.assertEqual(self.s["skill_zoom_visit"]["state"],"CANCELLED")

    def test_ownership_and_foreground_delivery(self):
        self.assertTrue(self.reserve())
        self.e._seek_token=None
        self.e._pokemon_reload(*self.f.frames("open"))
        self.assertNotIn("pokemon_reload",self.c)
        self.io.tap_native.assert_not_called()

    def test_no_expired_reservation(self):
        self.assertTrue(self.reserve())
        self.f.tick+=36
        self.e._pokemon_reload(*self.f.frames("open"))
        self.io.tap_native.assert_not_called()

    def test_new_bubble_cancels_page(self):
        self.assertTrue(self.reserve())
        frames=self.f.frames("open")
        frames[3].targets=[object()]
        self.e._pokemon_reload(*frames)
        self.io.tap_native.assert_not_called()

    def test_changed_scale_does_not_open(self):
        self.assertTrue(self.reserve())
        self._seek_scale.return_value=[prior.fit()]*8
        self.e._pokemon_reload(*self.f.frames("open"))
        self.io.tap_native.assert_not_called()

    def test_one_visit_then_no_repeat_no_lap_or_skill(self):
        self.assertTrue(self.reserve())
        self.assertFalse(self.reserve())
        self.io.tap_native.assert_not_called()
        for k,s in (("open","SENT_UNKNOWN"),("page","SENT_UNKNOWN"),("camp","RETURNED")):
            self.e._pokemon_reload(*self.f.frames(k,k!="page"))
            self.assertEqual(self.s["skill_zoom_visit"]["state"],s)
        self.assertEqual(2,self.io.tap_native.call_count)
        self.assertNotIn("skill_zoom",self.c)
        self.assertNotIn("pending_sweep",self.c)
        self.assertTrue(self.c['zoom_required'])
        self.assertTrue(all(t["unlocated"]for t in self.c["tracks"]+self.c["pending_drops"]))
        self.assertEqual([0,0],self.c["position"])
        self.assertEqual(2,self.r["completed_laps"])
        self.assertEqual([1,2,3,4],self.r["direction_stages"])
        self.assertEqual(10,self.r["attempts"][z._SEEK])
        self.assertEqual({},self.a["bag_events"])
        self.assertTrue(z.locked(self.s,self.r,self.f.stamp()))
        _,a,p,b=self.f.frames("after")
        a.image=b.image=None
        cam=NS(path=Path("default"),measure=lambda _:prior.fit())
        with patch.object(z,"_references",return_value=(self.base,(1,2))),patch.object(z.ident,"_sites",return_value=True):
            with patch.object(z,"_fits",return_value=None):
                self.assertEqual("UNVERIFIED",z.seek_outcome(self.e,cam,(a,p,b,self.f.env))["state"])
            with patch.object(z,"_fits",return_value=[prior.fit(),prior.fit()]):
                out=z.seek_outcome(self.e,cam,(a,p,b,self.f.env))
        z.seek_finish(self.e,self.c,self.s,out)
        self.assertEqual("VERIFIED",self.c["seek_zoom"]["state"])
        self.assertTrue(z.locked(self.s,self.r,self.f.stamp(1900)))
        self.assertTrue(z.locked(self.s,dict(run_id="other"),self.f.stamp(1799)))
        self.assertFalse(self.reserve())
