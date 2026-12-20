"""F.68. Route and receipt proofs, guards and negative controls. No game input."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch,Mock
import copy
import hashlib
import json
import sys
import unittest
import weakref

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'tests')]
import sleep_acceptance as review
import sleep_loop as sl
import sleep_station_route as sr
import sleep_geometry as geo
import sleep_rebound as rb
import sleep_vision as sv
import sleep_skill_zoom as zoom

def image(i):
    return hashlib.sha256(str(i).encode()).hexdigest()+".png"


def make(lap=0,partial=False):
    stamps=[dict(lap=n,direction=d,evidence=[image(500+n),image(600+n)],help_checked=True,
                 candy_checked=True) for n in range(1,lap+1)for d in ("up","down")]
    if partial:
        stamps.append(dict(lap=lap+1,direction="up"))
    cp=dict(scene_key="greengrass_isle",camera_key="camera-a",seek="down" if not lap else None,
            tracks=[dict(id="known",state="PENDING")],pending_drops=[dict(id="retain",state="SEEN")],
            position=[0.,0.],deferred_collection=[dict(kind="keep")],social_phase="START",
            active_bag_event_id="untouched",edges={},intent=None)
    run=dict(completed_laps=lap,lap_evidence=[dict(lap=n,evidence=image(600+n))for n in range(1,lap+1)],
             direction_stages=stamps,run_id="run1",trigger_count=528,status="ACTIVE",attempts={},
             cmd_checkpoint=cp,cmd_owner="owner",social_due=False)
    model=dict(y=dict(TOP=678.,BOTTOM=-1098.,CENTER=-210.),labels=dict(TOP=image(700),BOTTOM=image(701)),
               camera=cp["camera_key"],scene=cp["scene_key"])
    return run,cp,model


def proof(model,goal):
    pos=model["y"][goal]
    def fit(v):return dict(dx=0,dy=v,scale=1.,inliers=90)
    common=dict(views=[fit(pos),fit(pos+1.)])
    if goal=="CENTER":
        return dict(**common,type="vertical_midpoint",mid=pos,edges=model["labels"])
    return dict(**common,type="current_pair_at_recorded_edge",anchor=model["labels"][goal],
                registered=[fit(0),fit(1)])


def record(m,r,index,prev,goal,serial):
    start,end=m["y"][prev],m["y"][goal]
    qty=end-start
    d="up" if qty>0 else "down"
    return dict(camera=m["camera"],target=index,key=sr._station_key(index,d,goal,False),
        direction=d,at="stamp",serial=serial,paths=[image(400+index*2),image(401+index*2)],
        gesture=[[300,500],[300,2500]] if d=="up" else [[300,2500],[300,500]],
        discovery=False,adjustment=False,expected=end,remaining=abs(qty),origin=start,
        goal=goal,motion="MOVED",displacement=dict(dy=qty,end=end),finger_reference=1740.,
        finger_device=1044.,background_device=round(qty*.6,2))


def walk(run,cp,model,through=17):
    if not cp.get("station_route"):
        sr.initial(run,cp)
    for i in range(cp["station_route"]["next"],through):
        r=cp["station_route"]
        goal=sr.ROUTE[i]
        if r["visits"]:
            prev=sr.ROUTE[i-1]
            row=record(model,r,i,prev,goal,i)
            sr._record_motion(cp,r,row,[0,row["displacement"]["dy"]*geo.VIRTUAL_SCALE[1]])
        sr.accept(run,cp,model["y"][goal],goal,[image(i*2),image(i*2+1)],proof(model,goal),model,i)
    if through==17:
        run["status"]="COMPLETED"
    return run


class StationReceipts(unittest.TestCase):
    def test_verified_17(self):
        x,c,m=make()
        walk(x,c,m)
        r=c["station_route"]
        self.assertEqual(len(r["moves"]),16)
        expected=["CENTER"]+["TOP","CENTER","BOTTOM","CENTER"]*4
        self.assertEqual([v["stop"]for v in r["visits"]],expected)
        self.assertEqual(x["completed_laps"],4)
        self.assertTrue(sl.Engine._home_route_ready(dict(x,status="ACTIVE",purpose="patrol"),"home:up","up",False))
        a=review.station_cycle(x,verify_image=lambda p:p.endswith(".png"))
        self.assertEqual(a["stops"],dict(CENTER=9,TOP=4,BOTTOM=4))
        self.assertEqual(a["result"],"VERIFIED_ROUTE",a["errors"])
        self.assertEqual(review.station_cycle(x)["result"],"UNVERIFIED_IMAGES")
        self.assertEqual(review.station_cycle(x,verify_image=lambda _:False)["result"],"INVALID")
        self.assertEqual(len(x["direction_stages"]),8)
        self.assertEqual([v["lap"]for v in x["lap_evidence"]],[1,2,3,4])

    def test_no_credit_before_center(self):
        for n in range(1,18):
            x,c,m=make()
            walk(x,c,m,n)
            self.assertEqual(x["completed_laps"],(n-1)//4)
            self.assertEqual(c["station_route"]["next"],n)
            if n<17:
                self.assertEqual(review.station_cycle(x)["result"],"INCOMPLETE")

    def test_migration_three_complete_plus_partial(self):
        x,c,m=make(3,True)
        x["attempts"][rb.KEY]=12
        keep=copy.deepcopy(c)
        r=sr.initial(x,c)
        self.assertEqual(r["next"],12)
        self.assertEqual(r["legacy_attempts"][rb.KEY],12)
        self.assertEqual(r["legacy_unfinished"],[dict(lap=4,direction="up")])
        self.assertEqual(len(x["direction_stages"]),6)
        self.assertEqual(x["completed_laps"],3)
        for key in ("social_phase","tracks","pending_drops","deferred_collection","active_bag_event_id"):
            self.assertEqual(keep[key],c[key])
        walk(x,c,m,16)
        self.assertEqual(x["completed_laps"],3)
        walk(x,c,m)
        self.assertEqual(review.station_cycle(x,verify_image=lambda _:True)["result"],"MIGRATED_SUFFIX")

    def test_restore_at_every_stop(self):
        for n in range(1,17):
            x,c,m=make()
            walk(x,c,m,n)
            run=json.loads(json.dumps(x))
            c=run["cmd_checkpoint"]
            sr.validate(run,c)
            sr.discard_positions(c)
            self.assertTrue(c["tracks"][0]["unlocated"])
            self.assertTrue(c["pending_drops"][0]["unlocated"])
            self.assertEqual(c["station_route"]["next"],n)
            walk(run,c,m)
            self.assertEqual(run["completed_laps"],4)
            self.assertEqual(len(c["station_route"]["visits"]),17)

    def test_wrong_order_stale_or_motionless(self):
        x,c,m=make()
        walk(x,c,m,1)
        for goal in ("TOP","BOTTOM","CENTER"):
            with self.assertRaises(ValueError):
                sr.accept(x,c,m["y"][goal],goal,[image(97),image(98)],proof(m,goal),m,99)
        r=c["station_route"]
        r["traversed"]=dict(camera="old",target=1,actual=123.)
        with self.assertRaises(ValueError):
            sr.accept(x,c,m["y"]["TOP"],"TOP",[image(3),image(4)],proof(m,"TOP"),m,3)
        r["traversed"]["camera"]=m["camera"]
        for pics in ((image(3),image(3)),(image(1),image(4)),("bad",image(4))):
            with self.assertRaises(ValueError):
                sr.accept(x,c,m["y"]["TOP"],"TOP",list(pics),proof(m,"TOP"),m,3)

    def test_no_stop_with_unresolved_input(self):
        for k in ("intent","pending_sweep","zoom_required","game_reentry","pokemon_reload"):
            x,c,m=make()
            sr.initial(x,c)
            c[k]=True
            with self.assertRaises(ValueError):
                sr.accept(x,c,-210,"CENTER",[image(1),image(2)],proof(m,"CENTER"),m,0)

    def test_damaged_progress_or_wrong_run_refused(self):
        x,c,m=make(3)
        x["direction_stages"].pop()
        with self.assertRaises(ValueError):sr.initial(x,c)
        for k,v in (("version",2),("cycle",0),("next",6),("base",4),("run","different")):
            x,c,m=make()
            walk(x,c,m,4)
            c["station_route"][k]=v
            with self.assertRaises(ValueError):sr.validate(x,c)

    def test_duplicate_photo_breaks_review(self):
        x,c,m=make()
        walk(x,c,m)
        visits=c["station_route"]["visits"]
        visits[9]["proof"]=visits[1]["proof"]
        self.assertEqual(review.station_cycle(x,verify_image=lambda _:True)["result"],"INVALID")

    def test_movement_loss_breaks_review(self):
        x,c,m=make()
        walk(x,c,m)
        c["station_route"]["moves"].pop()
        self.assertEqual(review.station_cycle(x,verify_image=lambda _:True)["result"],"INVALID")

    def test_clock_separate(self):
        self.assertEqual(review.efficiency(1800,4)["result"],"FAIL")
        self.assertEqual(review.efficiency(1200,3)["result"],"INCOMPLETE")
        segments=[dict(kind="ACTIVE",start=0,end=1800),dict(kind="P",start=1800,end=1820),
                  dict(kind="ACTIVE",start=1820,end=3620)]
        self.assertTrue(review.review(segments,60)["duration_met"])
        segments[1]["kind"]="GAP"
        self.assertFalse(review.review(segments,60)["duration_met"])


class StationPath(unittest.TestCase):
    @staticmethod
    def view():
        floor=np.full(geo.WORK[::-1],255,np.uint8)
        mask=sr.ground_buffer(floor)
        old=floor.copy()
        old[:sv.ACTION_WORK[1]+2]=0
        old[sv.ACTION_WORK[3]-2:]=0
        return NS(camp=True,hud_verified=True,ground_mask=old,station_ground=mask,scene_key="greengrass_isle")

    def test_big_path_two_masks_four_viewports(self):
        x,c,m=make()
        r=sr.initial(x,c)
        plan=sr.distance(r,m,"TOP",-210.,1.)
        a,b=self.view(),self.view()
        path=sr.corridor(sv.Vision,a,b,plan,0)
        self.assertTrue(sr.permitted(path))
        self.assertGreater(path[1][1]-path[0][1],2000)
        self.assertEqual(path[0][0],path[1][0])
        for size in ((1920,1200),(2304,1440),(2560,1600),(3840,2400)):
            p,q=[geo.device_point(geo.to_native(z),size)for z in path]
            self.assertGreater((q[1]-p[1])/size[1],.70)
            self.assertEqual(p[0],q[0])
        with self.assertRaises(ValueError):geo.device_point((1,1),(1920,1080))
        self.assertTrue(sr.secure(sv.Vision,a,path))
        x,_=sv.reduced(path[0])
        b.station_ground=b.station_ground.copy()
        b.station_ground[450,x]=0
        self.assertFalse(sr.secure(sv.Vision,b,path))
        replacement=sr.corridor(sv.Vision,a,b,plan,0)
        self.assertNotEqual(path,replacement)
        self.assertTrue(sr.secure(sv.Vision,b,replacement))

    def test_short_only_when_justified(self):
        x,c,m=make()
        r=sr.initial(x,c)
        short=sr.distance(r,m,"CENTER",-150.,1.)
        self.assertTrue(short["adjustment"])
        self.assertLess(short["wanted"],200)
        plan=sr.distance(r,m,"BOTTOM",-210.,1.)
        self.assertFalse(plan["adjustment"])
        a,b=self.view(),self.view()
        b.station_ground=np.zeros_like(a.ground_mask)
        b.station_ground[450:530,:]=255
        self.assertIsNone(sr.corridor(sv.Vision,a,b,plan,0))
        self.assertIsNotNone(sr.corridor(sv.Vision,a,b,short,0))

    def test_no_lateral_or_hud(self):
        for p in [((420,600),(430,1500)),((200,600),(200,600)),
                  ((400,12),(400,1200)),((2000,800),(2000,2200)),
                  ((1800,400),(1800,2500)),((1100,1900),(1100,2700))]:
            self.assertFalse(sr.permitted(p))

    def test_taupe_does_not_inherit_green_drag_gain_or_right_flank(self):
        x,c,m=make()
        r=sr.initial(x,c)
        m.update(camera="taupe",scene="taupe_hollow")
        plan=sr.distance(r,m,"BOTTOM",-210.,.87)
        self.assertEqual(plan["basis"],"first_view_safe_span")
        a,b=self.view(),self.view()
        a.scene_key=b.scene_key=m["scene"]
        path=sr.corridor(sv.Vision,a,b,plan,1)
        self.assertLess(path[0][0],geo.VIRTUAL[0]/2)
        self.assertLess(path[1][1],path[0][1])

    def test_measured_gains_direction_and_camera_bound(self):
        x,c,m=make()
        r=sr.initial(x,c)
        p=record(m,r,2,"TOP","CENTER",2)
        sr._learn(r,p)
        self.assertEqual(sr.gain(r,m,"down",1.)[1],"local_registered")
        self.assertEqual(sr.gain(r,m,"up",1.)[1],"527_greengrass")
        self.assertEqual(sr.gain(r,dict(m,camera="unrelated"),"down",None)[0],None)
        p=record(m,r,1,"CENTER","TOP",1)
        sr._learn(r,p)
        self.assertNotIn("up",r["gains"][m["camera"]])

    def test_different_direction_still_or_recoil_never_progress(self):
        plan=dict(direction="down")
        self.assertEqual(sr._classify(plan,None,"REVERSED","MOVED",None),"UNKNOWN")
        for status in ("MOVING","REVERSED","INCONSISTENT","SCALE_CHANGED","RETURNING"):
            self.assertEqual(sr._classify(plan,dict(dy=-620.),status,"MOVED",None),"UNKNOWN")
        self.assertEqual(sr._classify(plan,dict(dy=-400.),"ADVANCING","MOVED",(0,3)),"UNKNOWN")
        self.assertEqual(sr._classify(plan,dict(dy=410.),"ADVANCING","MOVED",None),"UNKNOWN")
        self.assertEqual(sr._classify(plan,dict(dy=-410.),"ADVANCING","MOVED",None),"MOVED")
        self.assertEqual(sr._classify(plan,dict(dy=.6),"STILL_OR_MISSED","NO_MOVEMENT_CONFIRMED",None),"NO_MOVEMENT_CONFIRMED")

    def test_default_zoom_and_horizontal_center_do_not_certify_vertical_center(self):
        _,_,m=make()
        fit=dict(dx=0.,dy=0.,scale=1.,inliers=500)
        self.assertIsNone(sr.confirmed(None,None,m,"CENTER",(0.,[fit,fit])))
        v=dict(fit,dy=m["y"]["CENTER"])
        self.assertIsNotNone(sr.confirmed(None,None,m,"CENTER",(-210.,[v,v])))
        self.assertIsNone(sr.confirmed(None,None,m,"CENTER",(-210.,[fit,v])))


class Rebound(unittest.TestCase):
    def setUp(self):
        self.run,self.cp,_=make(3)
        self.cp["seek"]="down"
        self.e=NS(token="owner",io=NS(input_serial=69,directory=Path("run")))
        self.cp["last_stage"]=rb.KEY

    def observe(self,serial,dy=40.,state="REVERSED",motion="UNKNOWN"):
        fit=dict(dx=0.,scale=1.,inliers=110,p80=1.5,closure=0.,sites=[24,43])
        geom=[dict(fit,dy=d)for d in (dy,0.,dy)]
        files=[str(Path("run")/"screenshots"/image(n))for n in (serial*2,serial*2+1)]
        self.run["attempts"][rb.KEY]=serial-57
        with patch.object(rb.guard,"now",return_value=f"2026-12-16T19:54:{serial-57:02}.100+08:00"):
            return rb.observe(self.e,self.run,self.cp,rb.KEY,serial-57,state,geom,motion,(0.,dy),
                              ((900,1600),(900,800)),files,serial)

    def test_527_two_failures_after_rebind(self):
        for i in (65,66):
            self.observe(i)
        self.assertFalse(rb.recovery(self.run,self.cp,rb.KEY,1,2))
        self.cp["camera_key"]="local2"
        self.observe(67,-45.,"ADVANCING","MOVED")
        for i in (68,69):
            self.observe(i)
        self.assertTrue(rb.recovery(self.run,self.cp,rb.KEY,2,2))
        self.assertTrue(rb.due(self.run,self.cp))
        self.assertEqual(self.cp[rb.EVENT]["binds"],2)
        self.assertEqual(self.cp[rb.EVENT]["reversals"],4)
        good="2026-12-16T19:54:20.100+08:00"
        self.assertEqual(len(rb.rows(self.e,self.run,self.cp,good)),4)
        self.assertIsNone(rb.rows(self.e,self.run,self.cp,"2026-12-16T19:58:22.100+08:00"))
        self.e.token="different"
        self.assertIsNone(rb.rows(self.e,self.run,self.cp,good))
        self.assertEqual(self.run["completed_laps"],3)
        self.assertEqual(len(self.run["direction_stages"]),6)

    def test_one_bounce_is_not_a_trigger(self):
        self.observe(65)
        self.assertFalse(rb.due(self.run,self.cp))
        self.observe(66,-500.,"ADVANCING","MOVED")
        self.observe(67,-450.,"ADVANCING","MOVED")
        self.assertNotIn(rb.EVENT,self.cp)

    def test_other_direction_and_wrong_island_rejected(self):
        self.assertFalse(rb.scope(self.run,self.cp,"patrol:lap-1-up"))
        self.cp["scene_key"]="taupe_hollow"
        self.assertFalse(rb.scope(self.run,self.cp,rb.KEY))
        self.observe(65)
        self.assertNotIn(rb.EVENT,self.cp)

    def test_resume_preserves_history_without_authorizing_open(self):
        self.test_527_two_failures_after_rebind()
        prior=self.cp[rb.EVENT]
        prior["protected"]=True
        r=sr.initial(self.run,self.cp)
        sr.cooldown(self.cp,{})
        self.assertFalse(rb.due(self.run,self.cp))
        self.assertEqual(prior["failures"],4)
        self.assertEqual(r["next"],12)
        self.assertEqual(len(prior["history"]),5)



class ThroughEngine(unittest.TestCase):
    """Replace capture geometry and phone only. Exercise real engine movement,
    receipt commits, handover checkpoint and station-order decisions."""
    def setUp(self):
        x,c,m=make()
        self.run,self.cp,self.model=x,c,m
        self.y=m["y"]["CENTER"]
        self.inputs=[]
        self.messages=[]
        self.photos=[]
        self.cam=NS(path=Path(m["camera"]),env=dict(scene=m["scene"],version="3.10.0"),
                    data=dict(sha256="test",source="pokemon-return"),wide_reference=("bound",))
        self.model["support"]={sr.TOP:1,sr.BOTTOM:2}
        e=self.engine=sl.Engine.__new__(sl.Engine)
        self.session={}
        self.account={}
        self.view1=sv.View(True)
        self.view2=sv.View(True)
        for view in (self.view1,self.view2):
            for k,v in vars(StationPath.view()).items():
                setattr(view,k,v)
        e.vision=NS(ground=sv.Vision.ground,motion=lambda *a:"MOVED",last_shift=(0,500))
        e.io=NS(input_serial=0,manual_wait=False,owns_input=True,adapter=NS(landscape=True,
                actual=(2304,1440)),record=self.messages.append,wait=lambda t:None,
                swipe=self.swipe,native_for=lambda q:q,evidence=self.evidence,frames=[1])
        e._state=lambda:(x,c,self.account)
        e._update=self.commit
        e.camera=self.cam
        e.cycle_id=x["run_id"]
        e.captured_at=5.
        e.observations=NS()
        e._capture=lambda:(self.b,self.view1)
        e._settle_after_swipe=lambda *a:(self.b,self.view2,True)
        e._remember_drops=Mock()
        e.pending_sweep=None
        e.token=x["cmd_owner"]
        e._collect_stationary=lambda *a:True
        self.enterContext(patch.object(sr,"reference",return_value=self.model))
        self.enterContext(patch.object(sr,"_location",side_effect=self.location))
        self.enterContext(patch.object(sr,"_displacement",side_effect=self.displacement))
        self.enterContext(patch.object(sr.field,"local_drag_state",return_value="ADVANCING"))
        self.enterContext(patch.object(sr.field,"usable",return_value=True))
        self.enterContext(patch.object(sr.field,"note_view"))
        self.enterContext(patch.object(sr.field,"motion_record"))
        self.enterContext(patch("sleep_skill_identity._sites",return_value=("fixed",)))
        self.enterContext(patch.object(sr.field,"_fixed_link",return_value=dict(dx=0.,dy=0.,inliers=76,scale=1.)))
        self.enterContext(patch.object(sl,"gc"))

    @contextmanager
    def commit(self):
        yield self.run,self.cp,self.account,self.session

    def evidence(self,q,label):
        self.photos.append(label)
        return image(len(self.photos))

    def location(self,*unused):
        fit=dict(dx=0.,dy=self.y,inliers=66,scale=1.)
        return self.y,[dict(fit),dict(fit)],()

    def displacement(self,*unused):
        return dict(end=self.y,dy=self.dy,dx=0.,support=50)

    def swipe(self,frame,x,y,u,v,ms):
        e=self.engine
        self.assertEqual(e._station_dispatch,(id(frame),((x,y),(u,v)),ms))
        self.assertIn(ms,(700,1050))
        self.assertTrue(sr.permitted(((x,y),(u,v))))
        self.assertEqual(self.cp["intent"]["path"],((x,y),(u,v)))
        self.assertEqual(self.cp["intent"]["status"],"PLANNED")
        n=self.cp["station_route"]["next"]
        self.assertEqual(self.cp["station_route"]["visits"][-1]["index"],n-1)
        self.assertEqual(self.cp["station_route"]["visits"][-1]["harvest"],"post_harvest_gate")
        goal=sr.ROUTE[n]
        self.dy=self.model["y"][goal]-self.y
        self.assertGreater(self.dy*(v-y),0)
        self.y+=self.dy
        self.inputs.append((n,x,y,u,v))
        e.io.input_serial+=1
        return 1.,self.a

    def step(self):
        self.a,self.b=np.array([1]),np.array([2])
        self.view1._source_frame=weakref.ref(self.a)
        self.view2._source_frame=weakref.ref(self.b)
        return self.engine._patrol_move(self.view1,self.b,self.view2,self.run,self.cp)

    def test_engine_dispatch_sixteen(self):
        for i in range(16):
            result=self.step()
            self.assertIsNone(self.engine._station_dispatch)
            self.assertIn("待新畫面",result)
            self.assertEqual(self.run["completed_laps"],i//4)
            self.assertEqual(len(self.inputs),i+1)
            self.assertIsNone(self.cp["intent"])
        self.assertIn("COMPLETED",self.step())
        self.assertEqual(self.engine._remember_drops.call_count,16)
        self.assertEqual(len(self.inputs),16)
        self.assertEqual(self.y,self.model["y"][sr.CENTER])
        self.assertEqual(review.station_cycle(self.run,verify_image=lambda _:True)["result"],"VERIFIED_ROUTE")

    def test_no_dispatch_with_pending_sweep(self):
        self.cp["pending_sweep"]=dict(track="keep")
        self.engine._bounded_wait=Mock(return_value="waiting")
        self.assertEqual(self.step(),"waiting")
        self.assertEqual(self.inputs,[])
        self.assertEqual(self.cp["station_route"]["next"],0)

    def test_changed_preflight_does_not_repeat_arrival(self):
        self.engine.io.swipe=Mock(side_effect=sl.FrameChanged("changed"))
        with self.assertRaises(sl.FrameChanged):self.step()
        self.assertIsNone(self.engine._station_dispatch)
        self.assertIsNone(self.cp["intent"])
        self.assertEqual(len(self.cp["station_route"]["visits"]),1)
        self.assertFalse(self.cp["station_route"]["moves"])
        self.engine.io.swipe=self.swipe
        self.step()
        self.assertEqual(len(self.cp["station_route"]["visits"]),1)
        self.assertEqual(len(self.inputs),1)

    def test_return_cannot_substitute_travel(self):
        self.step()
        sr.discard_positions(self.cp)
        self.assertIn("未具該段有效移動",self.step())
        self.assertEqual(self.cp["station_route"]["next"],1)
        self.assertEqual(len(self.inputs),1)



class ReturnGate(unittest.TestCase):
    def setUp(self):
        self.x,self.c,model=make(3)
        self.env=dict(scene="greengrass_isle")
        self.pair=NS(image=1),2,NS(image=2)
        z=dict(ack="A1",run="run1",state="RETURNED",basis="repeated_blockage",env=self.env,
               trigger_laps=3,return_image=image(590),binding=dict(key="verified.json"))
        self.c.update(seek_zoom=z,zoom_required=True)
        self.s=dict(skill_zoom_visit=dict(ack="A1",basis="seek",state="RETURNED",run="run1"))
        self.e=NS(cycle_id="run1",read=lambda:dict(sessions={"s":self.s}),session_id="s",
                  io=NS(owns_input=True,manual_wait=False,native_for=lambda _:2),
                  _release_camera=Mock(return_value="verified"),_update=self.edit)
        self.base=NS(path=Path("verified.json"))
        self.anchor=dict(scale=1.,dx=0.,dy=0.)
        self.enterContext(patch.object(rb.field,"usable",return_value=True))
        self.enterContext(patch.object(rb.field,"steady_sweep_ground",return_value=True))
        self.enterContext(patch.object(rb.camera,"Camera",return_value=NS()))
        self.match=self.enterContext(patch("sleep_island.select_alternate",return_value=(self.base,self.anchor)))

    @contextmanager
    def edit(self):
        yield self.x,self.c,{},self.s

    def test_returned_receipt_resumes_observation_only(self):
        self.assertTrue(rb.return_required(self.c))
        self.assertEqual(rb.verify_return(self.e,self.x,self.c,*self.pair,self.env),"verified")
        self.assertEqual(self.e._confirm_seek_zoom,"A1")
        self.e._release_camera.assert_called_once()
        self.assertEqual(self.x['completed_laps'],3)
        self.assertNotIn("pokemon_reload",self.c)

    def test_different_ticket_after_restart_veto(self):
        self.s["skill_zoom_visit"]["ack"]="different"
        rb.verify_return(self.e,self.x,self.c,*self.pair,self.env)
        self.match.assert_not_called()
        self.e._release_camera.assert_not_called()

    def test_wrong_zoom_or_center_no_repeat(self):
        self.anchor["scale"]=1.127
        rb.verify_return(self.e,self.x,self.c,*self.pair,self.env)
        self.anchor.update(scale=1.,dx=49)
        rb.verify_return(self.e,self.x,self.c,*self.pair,self.env)
        self.e._release_camera.assert_not_called()
        self.e._record_screen=Mock()
        self.e._halt=Mock(side_effect=sl.EngineBlocked)
        with self.assertRaises(sl.EngineBlocked):
            rb.verify_return(self.e,self.x,self.c,*self.pair,self.env)
        self.assertNotIn("pokemon_reload",self.c)
        self.assertEqual(self.c["seek_zoom"]["return_checks"],3)

    def test_drift_cannot_supply_progress(self):
        self.c.update(seek=sr.DOWN)
        ticket=self.c["seek_zoom"]
        ticket["state"]="VERIFIED"
        e=self.e
        e.io.input_serial=11
        e._record_screen=Mock()
        rb.record_progress(e,self.c,self.x,rb.KEY)
        self.assertNotIn("progress",ticket)
        self.c["seek"]=None
        rb.record_progress(e,self.c,self.x,rb.KEY)
        self.assertEqual(ticket["progress"]["kind"],"separately_verified_lower_edge")
        self.assertEqual(self.x["completed_laps"],3)

    def test_page_flag_not_an_arrival(self):
        self.c["seek_zoom"]["state"]="RESERVED"
        self.assertFalse(rb.return_required(self.c))
        self.c["seek_zoom"]["state"]="SENT_UNKNOWN"
        self.assertFalse(rb.return_required(self.c))
        self.assertEqual(self.x["completed_laps"],3)


class Recheck(unittest.TestCase):
    def test_resolve_only_with_a_real_displacement(self):
        run,c,m=make()
        walk(run,c,m,1)
        r=c["station_route"]
        row=record(m,r,1,"CENTER","TOP",1)
        row.update(motion="UNKNOWN",valid_dispatch=True,owner="test",displacement=None,
                   reacquire=False,screen=(2304,1440))
        sr._record_motion(c,r,row,None)
        before=dict(inliers=168,scale=1.,dx=0.,dy=-210.)
        after=dict(before,dy=678.)
        match=dict(before,dy=888.)
        e=NS(token="test",io=NS(input_serial=1),camera=NS(measure=lambda v:v))
        args=e,r,m,"TOP",(678.,[after,dict(after)],())
        with patch.object(sr.field,"image_record",side_effect=lambda p:(p,before if p==row["paths"][0]else after)), \
             patch.object(sr,"_features",side_effect=lambda q:q),patch.object(sr.field,"_fixed_link",return_value=match):
            e.io.input_serial=2
            self.assertIsNone(sr._settled_motion(*args))
            e.io.input_serial=1
            match["dy"]=0.
            self.assertIsNone(sr._settled_motion(*args))
            match["dy"]=888.
            restored=sr._settled_motion(*args)
        self.assertIsNotNone(restored)
        self.assertEqual(r["next"],1)
        self.assertNotIn("traversed",r)
        sr._append_settled(c,restored)
        sr.accept(run,c,678.,"TOP",[image(7),image(8)],proof(m,"TOP"),m,1)
        self.assertEqual(run["completed_laps"],0)
        self.assertEqual(r["next"],2)
        self.assertEqual(len(r["moves"]),1)
        self.assertTrue(c["pending_drops"][0]["unlocated"])
        r["moves"].clear()
        with self.assertRaises(ValueError):sr.validate(run,c)


class Airborne(unittest.TestCase):
    def test_same_mask_required_for_central_contact(self):
        from sleep_skill_float import _torso
        full=np.full((100,100),255,np.uint8)
        h=dict(mask=full,box=(120,70,220,170),point=(170,84))
        found=_torso(h)
        self.assertLess(abs(found[1]-120),2)
        full[24:28]=0
        self.assertIsNone(_torso(h))
        full[14,50]=0
        self.assertIsNone(_torso(h))

    def test_flying_ingredients_never_condition_berry_rows(self):
        import sleep_skill_float as sky
        import sleep_skill_identity as identity
        model=identity.Actor("mew",(1530,141,1631,260),(1575,201),(101,"floating_body"))
        sightings=[(model,dict(ground=(1576,286)))]*2
        source=NS(targets=[],observed_drops=[])
        first=NS(observed_drops=[],targets=[NS(kind="berry",label="magoberry",point=q)for q in ((3853,925),(4018,938))])
        last=copy.deepcopy(first)
        self.assertEqual(sky._landing(source,first,last,sightings,model),(791,932))
        last.targets[1].kind="ingredient"
        self.assertIsNone(sky._landing(source,first,last,sightings,model))
        last.targets[1].kind="berry"
        last.targets[1].point=(4018,958)
        self.assertIsNone(sky._landing(source,first,last,sightings,model))
        source.targets=[first.targets[0]]
        self.assertIsNone(sky._landing(source,first,first,sightings,model))

if __name__=="__main__":
    unittest.main()
