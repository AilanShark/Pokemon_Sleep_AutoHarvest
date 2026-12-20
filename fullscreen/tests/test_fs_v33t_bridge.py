"""DEC-42, F.60. Rebuild an existing height only. Never supply an input."""
import contextlib, copy, sys, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import sleep_loop as sl, sleep_field as sf
E=sl.Engine
ISLE="greengrass_isle"
AT="2026-12-14T21:49:27.533+08:00"


def blocked(*a, **kw):
    raise AssertionError("unexpected device input")


def fit(y=0., s=1., dx=0.):
    return dict(scale=s, dx=dx, dy=y, inliers=129)


class SameScale(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sl.guard, "adb", blocked))
        self.io=NS(manual_wait=False, input_serial=99, adapter=NS(landscape=True),
                   evidence=lambda im,why:im, native_for=lambda x:x,
                   tap=blocked, swipe=blocked, native_pinch=blocked, sweep=blocked)
        self.e=e=E.__new__(E)
        e.io=self.io
        e.skill_return=e.zoom_pending=False
        e.pending_sweep=None
        e.cycle_id="current"
        e._update=self.edit
        e._collect_stationary=lambda a,b:True
        e._scene_key=lambda f:ISLE
        self.a=NS(_source_frame=lambda:"A")
        self.b=NS(_source_frame=lambda:"B")
        self.src=Path("segment/screenshots/start.png")
        self.bind=dict(key="cam", base="env", source="reference", mode="observed")
        self.images={name:str(self.src.with_name(name+".png"))for name in ("mid1","mid2","reference","end1","end2")}
        self.env=dict(scene=ISLE)
        self.fault={}
        self.enterContext(patch.object(sf, "binding", return_value=self.bind))
        self.enterContext(patch.object(sf, "observed_environment", return_value=self.env))
        self.audit=self.enterContext(patch.object(sf, "audit_local", return_value=True))
        self.enterContext(patch.object(sf, "image_record", side_effect=self.load))
        self.enterContext(patch.object(sf.camera, "features", side_effect=lambda data,wide:data))
        self.enterContext(patch.object(sf.camera, "register", side_effect=self.register))
        self.enterContext(patch.object(sf, "_fixed_link", side_effect=self.link))
        self.setup_leg("up")

    def setup_leg(self,direction):
        self.dir=direction
        d=1 if direction=="up" else -1
        self.side="down" if d==1 else "up"
        self.stage="patrol:lap-1-"+direction
        self.pos=dict(reference=0,start=-1231*d,mid1=-698*d,mid2=170*d,A=643*d,B=643*d)
        self.run=dict(status="ACTIVE", completed_laps=0, run_id="current", lap_evidence=[], direction_stages=[])
        if d<0:
            self.run["direction_stages"].append(dict(lap=1, direction="up", evidence=["first",str(self.src)],
                candy_checked=True, help_checked=True))
        at="2026-12-14T21:48:00.000+08:00"
        vert={self.side:dict(at=at,camera_key="cam",gesture=[[1,2],[1,3]],evidence=str(self.src))}
        self.e.camera=NS(env=self.env, path=Path("cam"), wide_reference="reference",
            data=dict(center=self.images["reference"], vertical=copy.deepcopy(vert),at=at))
        tab=dict(scene=ISLE,key="cam",traversal=[],settling=[])
        for i in (1,2):
            name="mid"+str(i)
            tab["traversal"].append(dict(scene=ISLE,scale=1.,serial=i,dy=self.pos[name],
                at=f"2026-12-14T21:5{i}:16.000+08:00"))
            tab["settling"].append(dict(stage=self.stage,serial=i,
                before_after=[self.images[name],self.images["end"+str(i)]]))
        self.tab=tab
        self.q=dict(seek=None, edges={}, position=[0,0], camera_key="cam", scene_key=ISLE,
            vertical_calibration=vert, first_boundary_evidence="first",last_motion="MOVED",
            target_origin=dict(stage=self.stage,evidence=str(self.src),side=self.side,at=AT),
            edge_evidence={self.side:str(self.src)}, island_observations=tab,field_binding=copy.deepcopy(self.bind))
        self.current=copy.deepcopy(self.q)

    @contextlib.contextmanager
    def edit(self):
        yield self.run,self.current,{},{}

    def load(self,p):
        return (Path(p),Path(p).stem) if p in self.images.values() else None

    def link(self,a,b):
        return self.fault.get((a,b),fit(self.pos[b]-self.pos[a]))

    def register(self,a,b,wide):
        self.assertTrue(wide)
        if a in ("A","B") and b=="start":
            return self.fault.get((a,b))
        return self.link(a,b)

    def routes(self):
        return sf._same_scale_paths(self.e,self.run,self.q,self.side,self.src,"start",
            self.link("start","reference"),"A","B",fit())

    def test_independent_heights_for_both_directions(self):
        for direction in ("up","down"):
            self.setup_leg(direction)
            keep=copy.deepcopy((self.run,self.q))
            s=self.routes()
            self.assertEqual(s["origin_at"],AT)
            self.assertEqual([r["serial"]for r in s["via"]],[1,2])
            self.assertEqual([r["sha"]for r in s["via"]],["mid1","mid2"])
            self.assertEqual(len(s["fits"]),2)
            self.assertTrue(all(v["dy"]==self.pos["B"] for leg in s["fits"] for v in leg))
            self.assertEqual(keep,(self.run,self.q))

    def test_wrong_stage_order_age_or_reused_height(self):
        a,b=self.tab["traversal"]
        x,y=self.tab["settling"]
        for obj,key,value in ((self.tab,"scene","taupe_hollow"),(self.tab,"key","prior"),
                (a,"scene","other"),(a,"at",AT),(b,"at",a["at"]),
                (x,"stage","patrol:seek-down"),(y,"serial",1),(b,"serial",55),
                (b,"dy",a["dy"]+119),(a,"dy",self.pos["start"]+65),
                (b,"dy",0.),(a,"scale",1.011),(a,"scale",float("nan")),(a,"dy",float("inf")),
                (x,"before_after",[]),(x,"before_after",y["before_after"]),
                (x,"before_after",["elsewhere/a.png",self.images["end1"]]),
                (self.tab,"traversal",[b])):
            with self.subTest(key=key,v=value),patch.dict(obj,{key:value}):
                self.assertIsNone(self.routes())

    def test_veto_any_conflict_without_choosing_another_height(self):
        for key,value in ((("A","start"),fit(-1874)),(("B","start"),fit(-1810)),
                          (("reference","B"),None),(("mid1","A"),None),
                          (("start","mid1"),fit(541)),(("mid1","mid2"),fit(875)),
                          (("mid2","B"),fit(480)),(("mid1","B"),fit(1341,1.009)),
                          (("reference","start"),fit(-1215)),(("reference","mid2"),fit(177))):
            with self.subTest(leg=key),patch.dict(self.fault,{key:value}):
                self.assertIsNone(self.routes())
        self.audit.return_value=False
        self.assertIsNone(self.routes())

    def test_foreign_motion_binding_and_inflight_activity(self):
        for label,val in (("field_binding",{}),("last_motion","UNKNOWN"),("green_motion_debt",{"stage":"old"}),
                          ("green_edge_link",{"run":"old"}),("vertical_calibration",{"down":{"at":"bad"}})):
            with patch.dict(self.q,{label:val}):
                self.assertIsNone(self.routes())
        for label,val in (("skill_return",True),("zoom_pending",True),("pending_sweep",{"id":"a"}),("cycle_id","prior")):
            with patch.object(self.e,label,val):
                self.assertIsNone(self.routes())
        with patch.dict(self.run,status="PAUSED"):
            self.assertIsNone(self.routes())
        self.setup_leg("down")
        for key,val in (("direction","down"),("evidence",["wrong"]),("help_checked",False),("candy_checked",False)):
            with patch.dict(self.run["direction_stages"][-1],{key:val}):
                self.assertIsNone(self.routes())

    def test_source_independence(self):
        step=self.tab["settling"][0]
        for name in ("reference","start","mid2","unknown"):
            with patch.dict(step,before_after=[str(self.src.with_name(name+".png")),self.images["end1"]]):
                self.assertIsNone(self.routes())
        with patch.dict(self.q["target_origin"],evidence="prior"):
            self.assertIsNone(self.routes())

    def restore(self,verified=True):
        route=self.routes()
        test=dict(method="green_same_scale_origin",dy=1874.,key="cam",route=route)
        with patch.object(sf.camera,"greengrass_offset",return_value=None),patch.object(
                sf,"local_edge_pair",return_value=test),patch.object(sf,"verify_origin_pair",return_value=verified):
            return self.e._restore_green_origin(self.a,"B",self.b,self.run,self.q,self.stage,"up")

    def test_commit_rechecks_owner_key_motion_and_manual_state(self):
        self.assertIsNone(self.restore(False))
        for key,val in (("camera_key","other"),("island_observations",{}),("field_binding",{}),
                ("edge_evidence",{}),("scene_key","taupe_hollow"),("last_motion","OTHER"),
                ("position",[0,1]),("intent",{"kind":"swipe"}),("pending_sweep",{"track":"a"}),
                ("unknown",1),("green_motion_debt",{"stage":"other"}),("zoom_required",True),
                ("game_reentry",1),("pokemon_reload",True),("manual_recovery",{"phase":"WAITING"})):
            with self.subTest(key=key),patch.dict(self.current,{key:val}):
                self.assertIsNone(self.restore())
                self.assertFalse(self.current["edges"])
        self.io.manual_wait=True
        self.assertIsNone(self.restore())
        self.assertNotIn("green_motion_debt",self.current)

    def test_origin_never_awards_lap_or_removes_motion_requirement(self):
        self.assertIn("未送操作",self.restore())
        q=self.current
        self.assertEqual(set(q["edges"]),{"down"})
        self.assertEqual(self.run["completed_laps"],0)
        self.assertEqual(self.run["direction_stages"],[])
        self.assertFalse(E._distinct_vertical_edge(q,"up"))
        for key,dy in ((self.stage,-650),(self.stage,0),("other",650)):
            E._confirm_green_motion(q,key,"up",(0,dy))
            self.assertFalse(E._crossed_from_opposite(q,"up"))
        E._confirm_green_motion(q,self.stage,"up",(0,420))
        self.assertTrue(E._crossed_from_opposite(q,"up"))
        E._advance(self.run,q,"up","new-edge")
        self.assertEqual(set(q["edges"]),{"up"})
        self.assertEqual(self.run["completed_laps"],0)
        self.assertEqual(len(self.run["direction_stages"]),1)
