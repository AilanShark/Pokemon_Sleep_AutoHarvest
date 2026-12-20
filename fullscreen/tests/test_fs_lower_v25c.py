"""Real v25b lower-edge failures, title conflict and bounded stage timing."""
import sys, json, unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace as NS
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import sleep_camera as cam
import sleep_loop as loop
import sleep_events as ev
D=ROOT/"patrol_data/datasets/fs_v25c"

def read(p):
    # The original traces include former absolute paths. Keep the traces
    # immutable and verify the same native bytes at the current location.
    if "runs" in Path(p).parts:
        original = cam.guard.run_image(p)
        if original is None or cam.guard.digest(original.read_bytes()) != original.stem:
            raise AssertionError(f"找不到可核實的巡場原圖 {p}")
        p = original
    return cv2.imdecode(np.fromfile(p,np.uint8),1)

class TestLower(unittest.TestCase):
    def test_real_lower_registration(self):
        frames=[ROOT/p for p in json.loads((D/"cases.json").read_text())]
        c=cam.Camera.__new__(cam.Camera)
        c._set_reference(read(frames[0]))
        for i,p in enumerate(frames):
            m=c.measure(read(p))
            self.assertIsNotNone(m,p)
            self.assertEqual(cam.aligned(m),i in (0,2,6),p)
            self.assertEqual(cam.aligned(m,True),i==0,p)
            if i in (2,4,6):
                self.assertEqual(m['method'],'wide')
            if i in (3,4,5,7):
                self.assertAlmostEqual(m["dx"],-310,delta=2)
        self.assertIsNone(c.measure(np.zeros((600,960,3),np.uint8)))

    def test_live_conflict(self):
        step=ev.EventReader().generic_notice(read(D/"before.png"))
        self.assertEqual((step.result,step.error_code,step.native,step.point),
                         ("GAME_NOTICE_TITLE","001100",True,(1922,1493)))

    def test_startup_time_renewed_only_after_real_input(self):
        for sent in (True,False):
            e=loop.Engine.__new__(loop.Engine)
            e.start_recovery={"game_reentry":{"phase":"LOADING"}}
            e.io=Mock(input_serial=0)
            e._record_screen=Mock()
            e._notice=lambda f,**kw: NS(result="GAME_TITLE") if f=="title" else None
            e._capture=Mock(side_effect=[("title",NS(camp=False)),("loading",NS(camp=False)),
                                         ("camp",NS(camp=True)),("camp",NS(camp=True))])
            def handle(a,b,*args,**kw):
                if b=="title" and sent:e.io.input_serial+=1
                return None if a==b=="camp" else "waiting"
            e._interruptions=handle
            with patch.object(loop.time,"monotonic",side_effect=[0,45,65,70,75]):
                if sent:
                    self.assertEqual(e._recover_before_cycle("title",NS(camp=False))[0],"camp")
                else:
                    with self.assertRaisesRegex(loop.EngineBlocked,"UNKNOWN_SCREEN"):
                        e._recover_before_cycle("title",NS(camp=False))

    def test_seek_clears_return_budget_without_counting_lap(self):
        cp=dict(seek="down",edge_realignments=2,position=[0,-1100])
        run=dict(completed_laps=0,direction_stages=[])
        loop.Engine._advance(run,cp,"down","frame")
        self.assertNotIn("edge_realignments",cp)
        self.assertIsNone(cp["seek"])
        self.assertEqual(run["completed_laps"],0)


    def test_centred_endpoints_and_rebound(self):
        spec=json.loads((D/"bounds.json").read_text())
        c=cam.Camera.__new__(cam.Camera)
        c.env=spec["environment"]
        c.data={"sha256":spec["center_sha256"]}
        c._set_reference(read(ROOT/json.loads((D/"cases.json").read_text())[0]))
        self.assertEqual(set(c.turns),{"up","down"})
        for name,side in [("limit1.png","up"),("edge_down.png","down"),
                          ("limit2.png",None),("limit0.png",None),("upper0.png",None)]:
            image=read(D/name)
            first=cv2.resize(image,(1866,1166),interpolation=cv2.INTER_AREA)
            for direction in ("up","down"):
                self.assertEqual(bool(c.turn_proof(direction,first,image,c.measure(image))),direction==side)
                self.assertFalse(c.turn_proof(direction,read(D/"upper0.png"),image,c.measure(image)))
        for row in json.loads((D/"trace.json").read_text()):
            n=read(row["before"])
            self.assertTrue(c.turn_proof("down",n,n,c.measure(n)))
            z=read(row["after"])
            self.assertFalse(c.turn_proof("down",z,z,c.measure(z)))
        c.env=dict(c.env,scene="other")
        c._set_reference(read(D/"upper0.png"))
        self.assertFalse(c.turns)
