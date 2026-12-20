"""Actual frames and first-row receipt. Offline in-memory control and ledger."""
from types import SimpleNamespace as NS
import contextlib
import copy
import hashlib
import json
import time
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import cv2
import numpy as np
import sleep_events as events
import sleep_rank_residual as rank
from test_fs_v35_environment import ROOT, REAL, sl, sv


def load_image(record):
    f = REAL/record["path"]
    if not f.is_file() and record["path"].startswith("patrol_data/runs/"):
        f = REAL/"PMSleep_runs_archive"/f.relative_to(REAL/"patrol_data/runs")
    raw = f.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==record["sha256"]
    image = cv2.imdecode(np.frombuffer(raw,np.uint8),1)
    return sv.as_canvas(sv.geo.reference_frame(image) if image.shape[1]==2304 else image)


class RankResidual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case=json.loads((ROOT/"tests/v35/rank526.json").read_bytes())
        cfg=json.loads((ROOT/"patrol_data/config/devices.json").read_bytes())["profiles"]["mumu-0-fs"]
        cfg["game_version"]["name"]="3.10.0"
        v=sv.Vision(ROOT)
        v._pool.shutdown()
        v._pool=ThreadPoolExecutor(max_workers=1)
        v.bind_scene_profile(cfg)
        try:
            cls.f={k:load_image(cls.case["raw"][k]) for k in
                   ("bright","dark","rank","real_skill","return1","return2")}
            cls.a,cls.first,cls.last=[v.inspect(cls.f[k]) for k in ("bright","return1","return2")]
            for k,view in zip(("bright","return1","return2"),(cls.a,cls.first,cls.last)):
                view._source_frame=weakref.ref(cls.f[k])
        finally:
            v._pool.shutdown()
        reader=events.EventReader(ocr=lambda frame:[])
        cls.blank=reader.popup(cls.f["dark"],"BODY")
        cls.banner=reader.interruption(cls.f["rank"])

    def setUp(self):
        self.e=e=sl.Engine.__new__(sl.Engine)
        e.io=NS(adapter=NS(landscape=True),input_serial=60,owns_input=True,manual_wait=False)
        e.observations=NS(viewport=lambda:(2304,1440))
        e.cycle_id="test";e.skill_return=False
        self.row=row=copy.deepcopy(self.case["row"])
        at=time.monotonic()-15
        self.p=p=e.pending_sweep=dict(actor=None,at=at,tap_started=at,skill=False,
             tap_ack=row["tap_ack"],source="rank526",track=row["track"],needs_new_owner=True,
             partial_sent=5,canvas_veto=True,invalid_view=self.a,redo_count=1,
             completed_native=tuple(map(tuple,row["sent_native"])))
        self.cp=dict(sweeps=[row],deferred_collection=[],pending_sweep=e._sweep_record(p))
        self.account={}
        @contextlib.contextmanager
        def update():
            yield dict(run_id="test",status="ACTIVE"),self.cp,self.account,None
        e._update=update
        self.recovery=dict(page="RANK_UP",action="RECOVER_TAP",attempts={"rank":1})

    def arm(self):
        self.assertTrue(self.blank.caption_blank)
        self.assertEqual(self.banner.kind,"RECOVER_TAP")
        marker=rank.begin(self.e,self.blank,self.a,self.f["dark"])
        self.assertIsNotNone(marker)
        self.e._confirm_interrupted_skill()
        self.p["_rank_review"]=marker
        rank.notice(self.p,self.banner,self.banner,False)

    def return_to_camp(self):
        self.arm()
        self.e.io.input_serial=61
        rank.exited(self.p,self.banner,self.banner,self.e.io,"verified_banner")
        rank.notice(self.p,None,None,True)
        rank.returned(self.p,self.recovery,True)
        self.assertEqual(self.p["_rank_review"]["phase"],"CAMP")

    def test_replay_transfers_only_the_receipted_debt(self):
        self.return_to_camp()
        self.e._collect_stationary=lambda a,b:True
        note=self.e._pending_sweep(self.first,self.f["return2"],self.last)
        self.assertIn("確認卡比獸升級",note)
        self.assertNotIn("pending_sweep",self.cp)
        self.assertIsNone(self.e.pending_sweep)
        deferred,=self.cp["deferred_collection"]
        self.assertEqual((deferred["partial_sent"],deferred["kind"],deferred["area"]),(5,"sweep_residual",[]))
        self.assertEqual(self.e.io.input_serial,61)
        self.assertEqual(self.row,self.case["row"])

    def test_no_skill_suppression_or_new_permission(self):
        for key in ("rank","real_skill","bright","return1"):
            self.assertFalse(rank.spotlight(self.a,self.f[key]))
        for key,val in (("skill_proof","proof"),("skill",True),("unverified_delivery",True),
                       ("full_bag_failure",True),("declared_skill","夢幻"),("tap_ack",None)):
            with patch.dict(self.p,{key:val}):
                self.assertIsNone(rank.begin(self.e,self.blank,self.a,self.f["dark"]))
        self.arm()
        self.e._confirm_interrupted_skill()
        self.assertNotIn("_rank_review",self.p)
        self.assertTrue(self.p["skill_observed"])

    def test_other_pages_and_extra_inputs_cancel_review(self):
        self.arm()
        rank.notice(self.p,None,NS(result="OTHER"),False)
        self.assertNotIn("_rank_review",self.p)
        self.setUp()
        self.arm()
        self.e.io.input_serial=62
        rank.exited(self.p,self.banner,self.banner,self.e.io,"banner")
        self.assertNotIn("_rank_review",self.p)

    def test_control_clock_ledger_and_image_conflicts(self):
        self.return_to_camp()
        def review():
            return rank.residual(self.e,self.p,self.first,self.f["return2"],self.last,90)
        with patch.object(rank.field,"steady_sweep_ground",return_value={"scale":1.}):
            for who,fields in [(self.p,dict(tap_ack="other")),(self.p,dict(zoom_evidence=True)),
                (self.p,dict(declared_skill="夢幻")),(self.p,dict(partial_sent=4)),
                (self.p,dict(at=0,tap_started=0)),(self.cp,dict(intent={"kind":"sale"})),
                (self.cp,dict(pending_sweep={})),(self.row,dict(tap_ack="different")),
                (self.account,dict(active_bag_event_id="open"))]:
                with patch.dict(who,fields):
                    self.assertIsNone(review())
            for k,v in (("manual_wait",True),("owns_input",False),("input_serial",62)):
                with patch.object(self.e.io,k,v):
                    self.assertIsNone(review())
            self.assertIsNone(rank.residual(self.e,self.p,self.first,self.f["return1"],self.first,90))
        self.assertEqual(self.cp["deferred_collection"],[])
