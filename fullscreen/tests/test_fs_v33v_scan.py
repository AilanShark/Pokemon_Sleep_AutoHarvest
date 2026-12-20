"""ISS-106. Ground lookup order, hash checks, cache pressure, no live IO."""
import hashlib
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch
import numpy as np
import sleep_history as sh
import sleep_loop as sl
import sleep_vision as sv


def ready():
    v=sv.View(True,image=np.zeros((3,4,3),np.uint8))
    v.motion_mask=np.zeros((3,4),np.uint8)
    v.image.setflags(write=False)
    v.motion_mask.setflags(write=False)
    v.scene_key="greengrass_isle"
    v.scene_status="CAMP_READY"
    v.hud_verified=True
    v.top_overlay=False
    v.illumination=None
    v._historical_view=True
    v._from_history_png=True
    return v


class ScanTests(unittest.TestCase):
    def setUp(self):
        td=TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.pool=[]
        for j in range(34):
            data=f"immutable history {j}".encode()
            p=Path(td.name)/(hashlib.sha256(data).hexdigest()+".png")
            p.write_bytes(data)
            self.pool.append(p)
        st=patch.object(sh.guard,"run_image",side_effect=lambda s:Path(s) if s else None)
        st.start()
        self.addCleanup(st.stop)

    def items(self,ix):
        return [dict(kind="berry",label="durinberry",id=str(n),state="SEEN",attempts=0,
                     unlocated=True,source=str(self.pool[n]),source_point=[32,32],world=[0,0])for n in ix]

    def setup_cache(self,n=24):
        return {p:ready() for p in self.pool[:n]}

    def consume(self,cache,order):
        before=len(cache)
        misses=[]
        for i in order:
            key=self.pool[i]
            if key in cache:
                cache[key]=cache.pop(key)
            else:
                misses.append(i)
                cache.pop(next(iter(cache)))
                cache[key]=ready()
            self.assertEqual(len(cache),before)
        return misses

    def test_dense_scan_avoids_cascade_without_expansion(self):
        keys=list(range(24,30))+list(range(16))
        ref=self.setup_cache()
        out=dict(ref)
        sh.protect_ground_scan(out,24,self.items(keys))
        self.assertEqual(len(self.consume(ref,keys)),22)
        self.assertEqual(len(self.consume(out,keys)),6)
        self.assertEqual(tuple(out),tuple(ref))
        self.assertEqual((sl.SOURCE_VIEW_CACHE,sl.REGISTRATION_CACHE,sh.GreenHistory.limit,sh.GreenHistory.max_mask_bytes),(24,64,16,524288))

    def test_all_three_slot_access_orders_leave_same_keys(self):
        initial=self.setup_cache(3)
        for order in itertools.product(range(5),repeat=3):
            a,b=dict(initial),dict(initial)
            sh.protect_ground_scan(b,3,self.items(order))
            self.assertLessEqual(len(self.consume(b,order)),len(self.consume(a,order)))
            self.assertEqual(tuple(a),tuple(b),order)

    def test_changed_source_or_missing_file_cannot_reorder(self):
        cache=self.setup_cache()
        keys=list(cache)
        items=self.items([24,0,1])
        self.pool[0].write_bytes(b"changed")
        sh.protect_ground_scan(cache,24,items)
        self.assertEqual(list(cache),keys)
        sh.protect_ground_scan(cache,24,[dict(items[0],source=None),items[1]])
        self.assertEqual(list(cache),keys)
        self.pool[24]=self.pool[24].with_name('a'*64+'.png')
        sh.protect_ground_scan(cache,24,self.items([24,1,2]))
        self.assertEqual(list(cache),keys)

    def test_untrusted_observation_rejects_whole_group(self):
        a=self.setup_cache()
        vals=list(a)
        flags=dict(_historical_view=False,_from_history_png=False,hud_verified=False,camp=False,
                   scene_key="taupe_hollow",scene_status="UNKNOWN",top_overlay=True,
                   illumination=(1,),stage_timing={"fast_preflight":True},
                   image=np.zeros((3,4,3),np.uint8),motion_mask=np.zeros((3,4),np.uint8))
        for k,v in flags.items():
            with patch.object(a[self.pool[1]],k,v):
                sh.protect_ground_scan(a,24,self.items([24,0,1]))
                self.assertEqual(list(a),vals,k)
        sh.protect_ground_scan(a,24,self.items(range(25)))
        self.assertEqual(list(a),vals)

    def test_no_scans_in_preflight_or_on_helper(self):
        e=sl.Engine.__new__(sl.Engine)
        e.drop_references=self.setup_cache()
        e.green_history=sh.GreenHistory()
        e._source_view=e._source_view_cached=Mock(side_effect=AssertionError("fresh phase must not read files"))
        e._project_track=Mock(return_value=(320,320))
        rows=self.items((24,0,1))
        cp=dict(tracks=rows,pending_drops=[])
        target=NS(kind="berry",label="durinberry",point=(32,32))
        v=ready()
        v.targets=[target]
        for k in ("_preflight_anchor","planned_target","planned_swipe_view"):
            with patch.object(e,k,object(),create=True),patch.object(sh,"protect_ground_scan")as fn:
                self.assertIsNone(e._track(target,cp,v))
                fn.assert_not_called()
        with patch.object(sh,"protect_ground_scan")as fn:
            for k,value in (("stage_timing",dict(fast_preflight=True)),("scene_key","other"),
                            ("hud_verified",False),("top_overlay",True),("illumination",True)):
                with patch.object(v,k,value):
                    self.assertIsNone(e._track(target,cp,v))
            target.kind="help"
            cp["tracks"]=[dict(t,kind="help")for t in rows]
            self.assertIsNone(e._track(target,cp,v))
            fn.assert_not_called()
        e._source_view.assert_not_called()

    def test_full_scan_keeps_ledger_order_tie_and_attempt_budget(self):
        e=sl.Engine.__new__(sl.Engine)
        e.green_history=sh.GreenHistory()
        e.drop_references=self.setup_cache()
        e.vision=NS(same_drop_site=lambda *args:True)
        visits=[]
        order=list(range(24,30))+list(range(16))
        rows=self.items(order)
        rows[3]["attempts"]=rows[6]["attempts"]=2
        cp=dict(tracks=rows[:9],pending_drops=rows[9:])
        old=repr(cp)
        t=NS(kind="berry",label="durinberry",point=(32,32))
        v=ready()
        v.targets=[t]
        def project(row,state,frame):
            visits.append(int(row['id']))
            return None
        def ref(path):
            n=self.pool.index(Path(path))
            self.consume(e.drop_references,[n])
            return e.drop_references[Path(path)]
        e._project_track=project
        e._source_view=ref
        original=dict(e.drop_references)
        self.consume(original,order)
        with patch.object(sh,"protect_ground_scan",wraps=sh.protect_ground_scan) as fn:
            self.assertIs(e._track(t,cp,v),rows[3])
            fn.assert_called_once()
        self.assertEqual(visits,order)
        self.assertEqual(list(e.drop_references),list(original))
        self.assertEqual(old,repr(cp))

    def test_25th_distinct_source_and_repeated_ledger_entry(self):
        # 07:50:26 query pattern. Order and multiplicity matter.
        refs = self.setup_cache()
        new = dict(refs)
        ix = list(range(25))
        ix.insert(22, 21)
        self.consume(refs, ix)
        self.consume(new, ix)
        items = self.items(ix)
        for _ in range(3):
            sh.protect_ground_scan(new, 24, items)
            self.assertEqual(len(self.consume(refs, ix)), 25)
            self.assertEqual(self.consume(new, ix), [0, 24])
            self.assertEqual(tuple(new), tuple(refs))
            self.assertEqual(len(new), 24)

    def test_partial_tail_and_second_cacheful(self):
        for cap in (2, 3, 4):
            for extra in range(1, cap + 1):
                for delay in range(cap):
                    seq = list(range(cap + extra))
                    seq.insert(cap, delay)
                    seq.extend((delay, cap + extra - 1, delay))
                    old = self.setup_cache(cap)
                    self.consume(old, seq)
                    new = dict(old)
                    sh.protect_ground_scan(new, cap, self.items(seq))
                    self.assertLessEqual(len(self.consume(new, seq)),len(self.consume(old, seq)))
                    self.assertEqual(tuple(new), tuple(old))

    def test_invalid_suffix_unchanged_even_if_prefix_would_benefit(self):
        cache = self.setup_cache()
        expected = tuple(cache)
        order = [24] + list(range(23)) + [23, 25]
        with patch.object(cache[self.pool[23]], "_from_history_png", False):
            sh.protect_ground_scan(cache,24,self.items(order))
            self.assertEqual(tuple(cache), expected)
        self.pool[25].write_bytes(b"bad suffix")
        sh.protect_ground_scan(cache,24,self.items(order))
        self.assertEqual(tuple(cache), expected)

    def test_unbounded_set_not_optimised(self):
        cache = self.setup_cache(3)
        expected = tuple(cache)
        sh.protect_ground_scan(cache,3,self.items([3,0,1,2,4,5,6]))
        self.assertEqual(tuple(cache), expected)

    def test_large_scan_still_visits_every_original_and_respects_ties(self):
        engine=sl.Engine.__new__(sl.Engine)
        engine.green_history=sh.GreenHistory()
        engine.drop_references=self.setup_cache()
        order=list(range(25))+[11]
        self.consume(engine.drop_references,order)
        old=dict(engine.drop_references)
        seen=[]
        rows=self.items(order)
        rows[3]["attempts"]=rows[7]["attempts"]=2
        account=dict(tracks=rows[:11],pending_drops=rows[11:])
        snapshot=repr(account)
        target=NS(kind="berry",label="durinberry",point=(32,32))
        view=ready()
        view.targets=[target]
        def project(t,cp,v):
            seen.append(int(t["id"]))
            return None
        def ref(path):
            self.consume(engine.drop_references,[self.pool.index(Path(path))])
            return engine.drop_references[Path(path)]
        engine._project_track=project
        engine._source_view=ref
        engine.vision=NS(same_drop_site=Mock(return_value=True))
        self.consume(old,order)
        self.assertIs(engine._track(target,account,view),rows[3])
        self.assertEqual(seen,order)
        self.assertEqual(engine.vision.same_drop_site.call_count,len(order))
        self.assertEqual(tuple(old),tuple(engine.drop_references))
        self.assertEqual(snapshot,repr(account))
