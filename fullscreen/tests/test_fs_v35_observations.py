"""Photo-based observation, model, planner and in-memory harvest integration."""
import copy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
FIX=ROOT/"tests/v35"
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"tests")]
import sleep_observations as ob
import sleep_drop_model as drop
import sleep_species as sp
import sleep_geometry as geo
import sleep_reference as ref
import sleep_vision as sv
import sleep_cmd as cmd
import sleep_loop as sl
import test_sleep_loop as base
from test_v13h_harvest_strategy import Strategy


def photo(n,viewport=None):
    row=json.loads((FIX/"records.json").read_bytes())["records"][str(n)]
    table=row["workview"]
    relative=Path(row["frame"])
    assert relative.parts[:2]==("patrol_data","runs") and ".." not in relative.parts
    official=ROOT.parents[1] if ROOT.parent.name=="backup" else ROOT
    path=official/relative
    if not path.exists():
        path=official/"patrol_data/runs_archive"/Path(*relative.parts[2:])
    assert path.resolve().is_relative_to(official)
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==path.stem==table["sha"]
    pic=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
    assert pic.shape[1::-1]==geo.NATIVE_SCREEN
    if viewport:
        raw_actual=cv2.resize(pic,viewport,interpolation=cv2.INTER_AREA)
        pic=geo.reference_frame(raw_actual)
    image=cv2.resize(sv.as_canvas(pic),geo.WORK,interpolation=cv2.INTER_AREA)
    raw=(FIX/row["mask"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row["mask_sha"]
    mask=cv2.imdecode(np.frombuffer(raw,np.uint8),0)
    targets=tuple(sv.Target(x['kind'],x['label'],tuple(x['point']),
                        owner_box=tuple(x['box']) if x.get('box') else None)for x in table["targets"])
    v=sv.View(True,targets=targets,image=image,scene_key=table["scene"],hud_verified=True,
              scene_status="CAMP_READY",helpers=tuple((l,tuple(p))for l,p in table["helpers"]),sweep_block=mask)
    v._field_camera=(row["zoom"],"measured")
    t=sv.Target("help",row["label"],tuple(row["point"]),owner_box=tuple(row["owner"]))
    return row,v,t


def host(tmp,size=(2304,1440)):
    return NS(directory=Path(tmp),adapter=NS(landscape=True,actual=size,android_display=4),
              input_serial=123,manual_wait=False,owns_input=True)


def proposal(book,v,t,r):
    book.bind(v,v,t,r["track"],None)
    a=book.bound_actor(v,r["track"])
    pending=dict(_actor=a,track=r["track"],tap_ack=r["ack"],view=v,point=list(t.point),
                 label=t.label,owner_box=t.owner_box,source=r['frame'])
    grid,b=book.start_rows(v,t.point,t.owner_box,pending,[],None,True)
    return pending,a,b,grid


class Observation(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.io=host(tmp.name)
        self.book=ob.Observations(self.io)

    def test_two_independent_same_species_without_team_or_shared_history(self):
        r,v,t=photo(244)
        cam=NS(env={"scene":v.scene_key},data={"source":"pokemon-return"},target=False,
               measure=lambda frame:dict(inliers=44,scale=1.,dx=0,dy=0))
        prior=copy.deepcopy(v.targets)
        self.book.field(v,cam,"old")
        seen=v._field_actors
        named=[a for a in seen if a['species_id']=="214"]
        self.assertEqual(len(named),2)
        self.assertEqual(len({a['target_id']for a in named}),2)
        self.assertEqual({a["species_id"] for a in seen},{"214","213","151","282"})
        self.assertTrue(all("赫拉克羅斯" in a["display_name"] for a in named))
        self.assertEqual(sum(1 for a in named if a["safe_body_virtual"]),1)
        self.assertEqual(prior,v.targets)
        self.assertEqual(named[0]["bbox_reference"]==named[1]["bbox_reference"],False)
        b=copy.deepcopy(seen)
        self.book._link(b,v.scene_key,"old",self.book.recent[2]+.50)
        self.assertEqual([a["target_id"]for a in b],[a["target_id"]for a in seen])
        b=copy.deepcopy(seen)
        self.book._link(b,'taupe_hollow',"old",self.book.recent[2]+.50)
        self.assertFalse({a["target_id"] for a in b} & {a["target_id"]for a in seen})
        self.assertTrue((self.io.directory/"helper_observations.jsonl").is_file())

    def test_model_area_contour_and_device_area_distinct(self):
        _,v,_=photo(243)
        h=next(h for h in sp.find(v.image,1166/36)if h["species_id"]=="214")
        a=sp._measurement(h,1.,(1920,1200))
        self.assertTrue(a['geometry_verified'])
        self.assertGreater(a['bbox_area'],a['contour_reference_est'])
        self.assertAlmostEqual(a['contour_native_est']*4,a['contour_reference_est'],delta=.04)
        self.assertAlmostEqual(a['predicted_native']['width']*2,a['predicted_reference']['width'],delta=.03)
        self.assertLess(a['predicted_native']['contour'],a['predicted_reference']['contour'])
        h["form_id"]=None
        a=sp._measurement(h,1.,(2304,1440))
        self.assertEqual(a["predicted_reference"]["source"],"form_envelope")
        self.assertIsNone(a["form_id"])
        self.assertEqual(sp.name(a),"赫拉克羅斯")

    def test_catalog_taxonomy_and_missing_world_dimensions(self):
        entries=ref.index()
        self.assertEqual(len(entries),297)
        self.assertEqual(sum(bool(r['assets'].get('normal'))for r in entries.values()),296)
        self.assertEqual(len(set(r['species_id']for r in entries.values())),238)
        unknown=[k for k in entries if ref.prediction(k,'front',1) is None]
        self.assertEqual(len(unknown),18)
        self.assertIsNone(ref.prediction("214|standard_female",'front',1,(1920,1080)))
        self.assertIsNone(ref.prediction("214|standard_female",'front',float("nan")))
        self.assertIsNone(ref.prediction("214|standard_female",'front',True))

    def test_four_viewports_with_actual_pixels_and_native_coordinate_mapping(self):
        for size in ((1920,1200),(2304,1440),(2560,1600),(3840,2400)):
            with self.subTest(size=size):
                self.io.adapter.actual=size
                r,v,t=photo(243,size)
                pending,a,b,suggestion=proposal(self.book,v,t,r)
                self.assertEqual((a['species_id'],b['form_id']),("214","standard_female"))
                self.assertEqual(suggestion.details['source'],"form")
                self.assertIs(b["geometry_verified"],True)
                raw=[geo.device_point(geo.to_native(p),size) for p in suggestion.points]
                self.assertEqual(len(set(raw)),len(raw))
                self.assertEqual(len(set(y for x,y in raw)),2)
                self.assertLessEqual(abs(min(y for x,y in raw)-(b["model_bottom_y"]+73)*size[1]/2400),1.5)
                for x,y in raw:self.assertTrue(0<=x<size[0] and 0<=y<size[1])
        with self.assertRaises(ValueError):photo(243,(1920,1080))

    def test_anonymous_safe_binding_preserves_existing_tap_and_falls_back(self):
        r,v,t=photo(243)
        v.image=np.zeros_like(v.image)
        p,a,m,grid=proposal(self.book,v,t,r)
        self.assertIsNone(a['species_id'])
        self.assertEqual(a["safe_body_virtual"],list(t.point))
        self.assertEqual(a["target_id"],r["track"])
        self.assertIsNone(m)
        self.assertEqual(grid.details["source"],"v34")
        self.assertFalse(grid.points)
        self.assertIsNone(self.book.bound_actor(v,"unrelated"))
        self.assertEqual(t.label,"heracross")
        self.assertNotIn("_actor",sl.Engine._sweep_record(p))

    def test_airborne_core_and_floor_are_two_different_objects(self):
        r,v,t=photo(255)
        p,a,b,g=proposal(self.book,v,t,r)
        self.assertEqual((b["species_id"],b["floating"]),("151",True))
        self.assertEqual(g.details["source"],"geometry")
        self.assertGreater(b["ground_reference"][1],b["model_bottom_y"])
        self.assertLess(b["model_bottom_y"],geo.to_native(t.owner_box[2:])[1])
        self.assertGreater(g.details["floor_gap"],0)
        self.assertTrue(all(geo.to_native(q)[1]>b["model_bottom_y"] for q in g.points))
        self.assertIn("夢幻",sp.name(a))

    def test_generic_when_zoom_unknown_and_no_foreign_location_after_a_change(self):
        r,v,t=photo(243)
        cam=NS(env={'scene':"taupe_hollow"},data={},target=False)
        self.assertIsNone(ob._camera(cam,v)[0])
        cam.env['scene']=v.scene_key
        cam.data['source']='live-observed'
        self.assertIsNone(ob._camera(cam,v)[0])
        cam.data['source']='pokemon-return'
        cam.measure=lambda _:dict(inliers=16,scale=.99)
        self.assertIsNone(ob._camera(cam,v)[0])
        v._field_camera=(None,None)
        p,a,b,g=proposal(self.book,v,t,r)
        self.assertEqual(a['species_id'],"214")
        self.assertFalse(g.points)
        self.assertEqual(g.details['reason'],'unknown_absolute_scale')

    def test_skill_no_form_fit_and_guarded_reissue_remains_pinned(self):
        r,v,t=photo(243);p,a,b,g=proposal(self.book,v,t,r)
        p["skill"]=True
        plan=drop.propose(ref.drop_rules(),a,a["zoom"],skill=True)
        self.assertEqual(plan.details['source'],"geometry")
        p["needs_new_owner"]=True
        q,fresh=self.book.start_rows(v,t.point,t.owner_box,p,[],None,False)
        self.assertFalse(q.points)
        self.assertEqual(q.details['reason'],"pinned_two_view_proof")
        self.assertIsNone(fresh)

    def test_recheck_rejects_different_actor_scene_pose_and_intrusion(self):
        r,v,t=photo(244);p,a,b,g=proposal(self.book,v,t,r)
        active=dict(track=a['target_id'],view=v,actor=b,scene=v.scene_key,body=t.point,box=t.owner_box)
        self.assertIsNone(self.book.verify_rows(v,active,g.points))
        self.assertTrue(self.book.verify_rows(v,active,[t.point]))
        self.assertTrue(self.book.verify_rows(replace(v,image=v.image.copy(),scene_key="other"),active,g.points))
        self.assertTrue(self.book.verify_rows(replace(v,image=np.zeros_like(v.image)),active,g.points))
        self.assertTrue(self.book.verify_rows(replace(v,image=v.image.copy()),dict(active,actor=dict(b,pose="other")),g.points))
        self.assertTrue(self.book.verify_rows(replace(v,image=v.image.copy()),dict(active,actor=dict(b,species_id="151")),g.points))

    def test_species_and_geometry_priority_on_eligible_domains(self):
        rules=ref.drop_rules()
        for sid,q in rules['common']['eligible'].items():
            z=sum(q["zoom"])/2
            a=dict(bbox_reference=[700,600,700+z*sum(q['width'])/2,600+z*sum(q['height'])/2],
                form_id=None if sid=='214' else 'standard',pose=q["poses"][0],geometry_verified=True,species_id=sid)
            plan=drop.propose(rules,a,z)
            self.assertEqual(plan.details["source"],"common")
            when=drop.propose(rules,dict(a,pose="unproven"),z)
            self.assertEqual(when.details["source"],"geometry")
            self.assertFalse(drop.propose(rules,dict(a,occluded=True),z).points)
            self.assertFalse(drop.propose(rules,a,float('nan')).points)
            if sid=="214":
                self.assertEqual(drop.propose(rules,dict(a,form_id='standard_female'),z).details["source"],"form")

    def test_ineligible_none_and_clipped_boxes_never_generate_input(self):
        for box in (None,[0,234,300,567],[1,2,50,65],[20,30,float("nan"),800],[5,5,4000,1200]):
            self.assertFalse(drop.propose(ref.drop_rules(),dict(geometry_verified=True,bbox_reference=box),1).points)

    def test_display_text_preserves_known_names_and_sex_marks(self):
        s="help 赫拉克羅斯（雌性） 已送出單次點擊；結果 BUBBLE_CLEARED"
        self.assertIn("赫拉克羅斯（雌性）",cmd.display_step(s))
        self.assertNotIn("helper",cmd.display_step(s))


class BodyToRows(Strategy):
    """Exercise the actual Engine method, using a private ledger and a fake device."""
    def setUp(self):
        super().setUp()
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.phone.__dict__.update(vars(host(tmp.name)))
        self.phone.natives=[]
        self.phone.native_for=lambda f: None
        self.phone.frames=[]
        self.engine.observations=ob.Observations(self.phone)
        self.engine.vision.inspect_stationary_reuse=lambda frame, prior:frame
        self.engine._collect_stationary=lambda a,b:True
        self.engine._remember_drops=lambda *a,**k:None
        self.engine._cache_source_view=lambda *args:None
        self.phone.sweep=self.deliver
        self.rows=[]
        self.first_captured=None

    def deliver(self,frame,points,interval):
        self.assertEqual(interval,.15)
        self.assertTrue(self.engine.pending_sweep["tap_ack"])
        self.assertEqual(self.kinds(),["tap"])
        self.assertEqual(self.phone.capture_count,self.first_captured+1)
        self.assertEqual(len({x for x,y in points}),len({(x,y)for x,y in points})//2)
        self.phone.log.append(("sweep",len(points)))
        for y in dict.fromkeys(y for x,y in points):
            row=[p for p in points if p[1]==y]
            self.assertEqual(row,self.engine.before_sweep(frame,row))
            self.rows.append(row)
        self.phone.sweep_sent=list(points)
        self.phone.sweep_device=[(*geo.device_point(geo.to_native(p),self.phone.adapter.actual),100.+i*.15)
                                 for i,p in enumerate(points)]
        return len(points)

    def execute(self,kind="help",covered=False,unknown=False):
        r,v,t=photo(243)
        t=replace(t,kind=kind,bubble=(3456,620))
        v.targets=(t,)
        if unknown:v.image=np.zeros_like(v.image)
        next_view=replace(v,image=v.image.copy(),targets=())
        if covered:next_view.sweep_block=np.full_like(v.sweep_block,255)
        self.phone.frame=v;self.phone.next_scene=next_view
        self.first_captured=self.phone.capture_count
        self.phone.last_capture_at=time.monotonic()
        with patch.object(sl,"bubble_patch_cleared",return_value=True),patch.object(sl,"bubble_gone_after",return_value=True):
            msg=self.engine._harvest(v,t,v,t)
        log=[json.loads(line)for line in (self.phone.directory/"helper_observations.jsonl").read_bytes().splitlines()]
        return msg,self.engine._state()[1],log

    def test_fresh_no_extra_preflight_keeps_track_and_audits_current_geometry(self):
        msg,cp,log=self.execute()
        self.assertIn("赫拉克羅斯（雌性）",msg)
        self.assertEqual(self.kinds(),["tap","sweep"])
        self.assertEqual(len(self.rows),2)
        self.assertFalse(cp.get("pending_sweep"))
        sw=cp["sweeps"][-1]
        self.assertEqual(sw["row_strategy"]["source"],"form")
        self.assertEqual(sw["row_strategy"]["row_offsets"],[73,132])
        dispatched=sw["row_strategy"]["device_dispatch"]
        self.assertTrue(dispatched["reference_match"])
        self.assertEqual(dispatched["viewport"],[2304,1440])
        self.assertEqual(len(dispatched["device_xy"]),sw["sent"])
        self.assertEqual(dispatched,log[0]["plan"]["device_dispatch"])
        self.assertIn("實送原生列",msg)
        self.assertEqual(sw["track"],cp["last_target"]["track"])
        self.assertEqual(sw["track"],cp["tracks"][-1]["recognition"]["target_id"])
        self.assertEqual(cp["tracks"][-1]["attempts"],1)
        self.assertNotIn("_actor",cp["tracks"][-1])
        self.assertEqual([x["event"]for x in log],["rows","harvest"])
        self.assertEqual([x["target_id"]for x in log],[sw["track"]]*2)

    def test_unconfirmed_name_keeps_original_eligibility(self):
        msg,cp,log=self.execute(unknown=True)
        self.assertEqual(self.kinds(),["tap","sweep"])
        self.assertEqual(cp["sweeps"][-1]["row_strategy"]["source"],"v34")
        self.assertIsNone(log[-1]["actor"]["species_id"])
        self.assertTrue(log[-1]["actor"]["reason"])

    def test_candy_has_no_row_and_cannot_gain_an_extra_tap(self):
        msg,cp,log=self.execute("candy")
        self.assertEqual(self.kinds(),["tap"])
        self.assertFalse(cp.get("sweeps"))
        self.assertEqual(log[-1]["actor"]["bubble_owner"],"candy")

    def test_masked_rows_leave_a_residual_obligation(self):
        msg,cp,log=self.execute(covered=True)
        self.assertEqual(self.kinds(),["tap"])
        self.assertEqual(cp["sweeps"][-1]["sent"],0)
        self.assertEqual(cp["sweeps"][-1]["result"],"UI_BLOCKED")
        self.assertEqual(cp['deferred_collection'][-1]['kind'],'sweep_residual')

    def test_missing_ack_rejected_and_no_rebinding_to_another_target(self):
        r,v,t=photo(243)
        self.engine.pending_sweep=dict(label=t.label,point=t.point,view=v,owner_box=t.owner_box,track="new")
        with self.assertRaises(sl.FrameChanged):
            self.engine._sweep(v,v,t.label,t.point,immediate=True)
        self.assertEqual(self.kinds(),[])
