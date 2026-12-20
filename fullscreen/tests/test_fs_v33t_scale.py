"""DEC-40. Crossing scales never authorizes a gesture, an edge or a lap."""
import contextlib,copy,sys,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch,Mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import sleep_loop as sl, sleep_field as sf
E=sl.Engine

def wrong(*a,**k):
    raise AssertionError("device access from a terrain proof")

def transform(s,y,x=0.,n=200):
    return dict(dx=x,dy=y,scale=s,inliers=n)

class Cross(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sl.guard,"adb",wrong))
        self.stage="patrol:lap-2-up"
        self.r=dict(run_id="active",direction_stages=[],completed_laps=1)
        self.q=dict(seek=None,camera_key="old",scene_key="greengrass_isle",
          target_origin=dict(stage=self.stage,side="down",at="now",evidence="oldproof"),
          vertical_calibration={"down":dict(evidence="oldproof",camera_key="old",at="stamp",
                                           gesture=[[740,1353],[740,732]])},
          edge_evidence={"down":"oldproof"})
        self.seed=sf.green_origin_seed(self.r,self.q,self.stage,"up","new")
        self.io=NS(manual_wait=False,adapter=NS(landscape=True),evidence=Mock(side_effect=["a","b"]),
                   tap=wrong,swipe=wrong)
        self.e=E.__new__(E)
        self.e.io=self.io
        self.e.zoom_pending=False
        self.e._update=self.edits
        self.old="A"
        self.before=NS(_source_frame=lambda:self.old)
        self.late=NS(_source_frame=lambda:"B")
        self.now=dict(position=[0,0],camera_key="new",scene_key="greengrass_isle",
                      edges={},green_edge_link=self.seed,seek=None,first_boundary_evidence="init")

    @contextlib.contextmanager
    def edits(self):
        yield self.r,self.now,{},{}

    def restore(self,dy=780.,verified=True):
        fit=dict(method="green_cross_scale_origin",dy=dy)
        with patch.object(sf,"cross_scale_origin",return_value=fit),patch.object(sf,"verify_origin_pair",return_value=verified):
            return self.e._restore_cross_scale(self.before,"B",self.late,self.r,self.now,self.stage,"up")

    def test_serializes_only_the_provenance(self):
        self.assertEqual(self.seed["source"],"oldproof")
        self.assertEqual(self.seed["run"],"active")
        self.assertFalse(any(k in self.seed for k in ("gesture","position","edges","point")))
        for k,v in (("intent",{"kind":"swipe"}),("seek","down"),("scene_key","taupe_hollow"),
                    ("camera_key","bad"),("game_reentry",{"stage":1}),
                    ("edge_evidence",{"down":"wrong"}),("manual_recovery",{"phase":"WAITING"}),
                    ("pending_sweep",{"track":"subject"}),("pokemon_reload",{"target":"old"})):
            with patch.dict(self.q,{k:v}):
                self.assertIsNone(sf.green_origin_seed(self.r,self.q,self.stage,"up","new"),k)
        self.assertIsNone(sf.green_origin_seed(self.r,self.q,self.stage,"up","old"))
        self.assertIsNone(sf.green_origin_seed(self.r,self.q,"patrol:lap-3-up","up","new"))

    def test_closed_manual_state_is_not_a_live_pause(self):
        for p in ("RESUMED","COMPLETED","EXPLICIT_RESUME"):
            self.assertTrue(sf._green_stage_open(dict(manual_recovery=dict(phase=p))))
        for p in ("WAITING","BLOCKED","REWAIT","open",None):
            self.assertFalse(sf._green_stage_open(dict(manual_recovery=dict(phase=p))))

    def test_directional_sign_is_not_centre_offset(self):
        # Actual independent measurements in the upper and lower terminal poses.
        for side,s,dy in [("up",.94494,-66.6),("down",.94445,66.7)]:
            with patch.object(sf,"_fixed_link",return_value=transform(1.,0.)),patch.object(
                    sf,"_zoom_link",return_value=transform(s,dy)):
                good=sf._zoom_origin_fit(side,1,2,3,4)
                self.assertLess(abs(good["dy"]),1.)
                bad=sf._zoom_origin_fit("up" if side=="down" else "down",1,2,3,4)
                self.assertGreater(abs(bad["dy"]),120.)

    def test_reciprocal_support_and_vertical_scope(self):
        a=transform(.9,900.)
        b=transform(1/.9,-1000.)
        for u,v in ((a,dict(b,dy=-990.)),(a,None),(dict(a,dx=11.),b),
                    (dict(a,inliers=23),b),(a,dict(b,scale=.88)),(a,dict(b,dy=float("nan"))),
                    (transform(1.,0.),transform(1.,0.))):
            with patch.object(sf.camera,"register",side_effect=[u,v])as register:
                self.assertIsNone(sf._zoom_link("old","current"))
                self.assertTrue(all(k.kwargs==dict(wide=True,green_camera=True) for k in register.call_args_list))
        with patch.object(sf.camera,"register",side_effect=[a,b]):
            self.assertEqual(sf._zoom_link(1,2),a)


    def test_reference_mismatch_and_unsteady_pair(self):
        exact=transform(1.,0.)
        z=transform(.9,900.)
        for one,two in ((transform(1.,7.),[z]*3),(exact,[None,z,z]),(exact,[z,z,None]),
                        (exact,[z,z,dict(z,dy=910.)]),(exact,[z,z,dict(z,scale=.91)])):
            with patch.object(sf,"_fixed_link",return_value=one),patch.object(sf,"_zoom_link",side_effect=two):
                self.assertIsNone(sf._zoom_origin_fit("down",1,2,3,4))

    def test_crossing_cannot_award_a_stage_or_turn_without_real_motion(self):
        self.assertIn("不計圈",self.restore())
        self.assertFalse(E._crossed_from_opposite(self.now,"up"))
        self.assertFalse(E._distinct_vertical_edge(self.now,"up"))
        self.assertEqual(self.r["direction_stages"],[])
        self.assertEqual(self.r["completed_laps"],1)
        self.assertNotIn("target_origin",self.now)
        for stage,d,v in ((self.stage,"up",4),(self.stage,"up",-700),(self.stage,"down",400),
                          ("other","up",500)):
            E._confirm_green_motion(self.now,stage,d,(0,v))
            self.assertFalse(E._crossed_from_opposite(self.now,"up"))
        E._confirm_green_motion(self.now,self.stage,"up",(0,455))
        self.assertTrue(E._crossed_from_opposite(self.now,"up"))
        self.assertTrue(E._distinct_vertical_edge(self.now,"up"))
        E._advance(self.r,self.now,"up","top")
        self.assertEqual(len(self.r["direction_stages"]),1)
        self.assertEqual(self.r["completed_laps"],1)
        self.assertNotIn("down",self.now["edges"])

    def test_postcheck_rejects_stale_seed_and_bad_pair(self):
        self.assertIsNone(self.restore(verified=False))
        self.assertEqual(self.now["edges"],{})
        for k,v in (("camera_key","wrong"),("scene_key","bad"),("manual_recovery",{"phase":"WAITING"}),
                    ("intent",{"kind":"help"}),("pending_sweep",{"track":"new"}),("zoom_required",True)):
            self.io.evidence=Mock(side_effect=["x","y"])
            with patch.dict(self.now,{k:v}):
                self.assertIsNone(self.restore())
                self.assertEqual(self.now["edges"],{})
        self.assertEqual(self.r["direction_stages"],[])

    def test_no_reuse_of_decoded_pair_from_another_capture(self):
        a=np.zeros((8,8,3),np.uint8);b=a+1
        io=NS(native_for=lambda f: a if f=="a" else b)
        def sample(x):
            return Path("screenshots")/x, a if x=="one" else b
        with patch.object(sf,"image_record",side_effect=sample):
            self.assertTrue(sf.verify_origin_pair(io,("a","b"),["one","two"]))
            for ps in (["one","one"],["two","one"],[None,"one"],["one"]):
                self.assertFalse(sf.verify_origin_pair(io,("a","b"),ps))

    def test_wrong_axis_and_stale_camera_are_never_credited(self):
        self.assertIsNone(self.restore(dy=-200.))
        self.io.evidence.assert_not_called()
        for k in ("../layout.json","..","x.json","A"*16+".json","x"*16+".json"):
            self.assertIsNone(sf._green_record(k))
