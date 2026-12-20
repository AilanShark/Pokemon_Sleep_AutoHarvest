"""Verify immutable historical work reuse without reusing a frame or a dispatch."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zlib
import numpy as np
import test_fs_v33t_history as legacy
import sleep_history as h
from sleep_loop import Engine, SOURCE_VIEW_CACHE


class Reserve(unittest.TestCase):
    def setUp(self):
        legacy.old.HistoryTests.setUp(self)
        self.vision=legacy.Green()
        h.observe(self.vision,self.source,self.cache)
        self.view=Engine._compact_history_view(h.observe(legacy.Green(),self.source,self.cache))
        self.view._from_history_png=True
        self.view._verified_png=self.source.stem
        self.vault=h.WorkReserve()
        self.live=h.GreenHistory()
        self.live.retain(self.source,self.view)
        self.frozen=self.live.entries[self.source]
        self.vault.remember(self.source,self.view,self.frozen)
        self.assertIn(self.source,self.vault.rows)

    def test_no_freshness_or_alignment_copied(self):
        self.assertLessEqual(self.vault.bytes,self.vault.max_bytes)
        with patch.object(h,"_image",side_effect=AssertionError("unexpected decode")):
            v=self.vault.restore(self.source)
        self.assertEqual(self.vault.hits,1)
        self.assertIsNot(v,self.view)
        for k in (*h._MASKS,"image"):
            a=getattr(v,k)
            self.assertFalse(a.flags.writeable)
            np.testing.assert_array_equal(a,getattr(self.view,k))
        for name in (*h._VALUES,*h._TARGETS):
            self.assertEqual(getattr(v,name),getattr(self.view,name))
        self.assertIsNone(v._preflight_static)
        self.assertIsNone(v._verified_by)
        self.assertFalse(v.background_cache)
        self.assertFalse(getattr(v,"_from_history_png",False))

    def test_adjusted_current_needs_original_mask_reserve(self):
        e=Engine.__new__(Engine)
        e.work_reserve=self.vault
        e.green_history=self.live
        e.drop_references={}
        e.vision=legacy.Green()
        e._lookup_track=lambda *a:e._source_view(self.source)
        frame=SimpleNamespace(scene_key=legacy.ISLE,camp=True,hud_verified=True,illumination=("dusk",),
                              top_overlay=False,stage_timing={})
        meta,rgb,masks=self.frozen
        self.assertFalse(self.vault.mirrors(self.source,None))
        self.assertFalse(self.vault.mirrors(self.source,(object(),rgb,masks)))
        self.assertFalse(self.vault.mirrors(self.source,(meta,b"x",masks)))
        self.assertFalse(self.vault.mirrors(self.source,(meta,rgb,masks[1:])))
        self.assertTrue(self.vault.mirrors(self.source,self.frozen))
        with patch("sleep_loop.guard.run_image",return_value=self.source):
            v=e._track(None,{"tracks":[{}]*SOURCE_VIEW_CACHE},frame)
            self.assertFalse(e._reserve_exact_only)
            self.assertIsNotNone(v)
            self.assertEqual(self.vault.hits,1)
            self.assertNotIn(self.source,self.live.entries)
            e.drop_references.clear()
            e.vision.history_view=Mock(return_value=self.view)
            with patch.object(self.vault,"restore",side_effect=AssertionError("no matching plane")):
                e._track(None,{"tracks":[{}]*SOURCE_VIEW_CACHE},frame)
            e.vision.history_view.assert_called_once_with(self.source)

    def test_png_changed_at_identical_filename(self):
        self.source.write_bytes(self.source.read_bytes()+b"bad")
        self.assertIsNone(self.vault.restore(self.source))
        self.assertFalse(self.vault.rows)
        self.assertEqual(self.vault.bytes,0)

    def test_damaged_planes_drop_entry_even_if_shape_matches(self):
        (meta,rgb,masks),work,check,size=self.vault.rows[self.source]
        flip=lambda data:zlib.compress(bytes([zlib.decompress(data)[0]^255])+zlib.decompress(data)[1:])
        for i in range(-1,len(masks)):
            altered=tuple(flip(m) if j==i else m for j,m in enumerate(masks))
            self.vault.rows[self.source]=((meta,rgb,altered),flip(work) if i==-1 else work,check,size)
            self.vault.bytes=size
            with self.subTest(i=i):
                self.assertIsNone(self.vault.restore(self.source))
                self.assertEqual(self.vault.bytes,0)
        self.assertEqual(self.vault.hits,0)

    def test_reserve_count_budget_and_wrong_file(self):
        other=self.root/("9"*64+".png")
        self.assertNotEqual(other.stem,self.source.stem)
        self.assertIsNone(self.vault.restore(other))
        self.vault.max_count=1
        # A second valid copy in a different directory occupies its own slot.
        f=self.root/"second"/self.source.name
        f.parent.mkdir()
        f.write_bytes(self.source.read_bytes())
        self.vault.remember(f,self.view,self.frozen)
        self.assertEqual(list(self.vault.rows),[f])
        self.assertIsNotNone(self.vault.restore(f))
        self.vault.max_bytes=1
        self.vault.remember(f,self.view,self.frozen)
        self.assertEqual((self.vault.bytes,self.vault.rows),(0,{}))

    def test_unverified_sources_are_never_retained(self):
        for flag,value in (("_historical_view",False),("_verified_png","bad"),
            ("_from_history_png",False),("top_overlay",True),("scene_status","WAIT"),
            ("stage_timing",{"fast_preflight":True}),("illumination",("high",)),
            ("camp",False),("hud_verified",False),("_stationary_ref_id",11)):
            with self.subTest(flag=flag),patch.object(self.view,flag,value,create=True):
                self.vault.remember(self.source,self.view,self.frozen)
                self.assertFalse(self.vault.rows)
        with patch.object(self.view,'image',self.view.image.copy()):
            self.vault.remember(self.source,self.view,self.frozen)
            self.assertFalse(self.vault.rows)
        meta,rgb,masks=self.frozen
        self.vault.remember(self.source,self.view,(self.view,rgb,masks))
        self.assertFalse(self.vault.rows)


class DispatchIsSeparate(unittest.TestCase):
    def setUp(self):
        self.engine=e=Engine.__new__(Engine)
        e.green_history=h.GreenHistory()
        self.cp={"tracks":[{}]*SOURCE_VIEW_CACHE}
        self.view=SimpleNamespace(scene_key=legacy.ISLE,camp=True,hud_verified=True,illumination=None,
                                  top_overlay=False,stage_timing={})
        e._lookup_track=lambda *a:getattr(e,"_history_lookup_depth",0)

    def test_scope_is_ephemeral(self):
        e=self.engine
        self.assertEqual(e._track(None,self.cp,self.view),1)
        self.assertEqual(e._history_lookup_depth,0)
        e._lookup_track=Mock(side_effect=ValueError("decode"))
        with self.assertRaises(ValueError):
            e._track(None,self.cp,self.view)
        self.assertEqual(e._history_lookup_depth,0)

    def test_no_allocation_before_a_dispatch(self):
        e=self.engine
        for attr in ("planned_target","planned_swipe_view","_preflight_anchor"):
            with self.subTest(attr=attr),patch.object(e,attr,object(),create=True):
                self.assertEqual(e._track(None,self.cp,self.view),0)
        for attr,value in (("scene_key","taupe_hollow"),("hud_verified",False),
                    ("camp",False),("top_overlay",True),("illumination",("dusk",)),
                    ("stage_timing",{"fast_preflight":True})):
            with self.subTest(attr=attr),patch.object(self.view,attr,value):
                self.assertEqual(e._track(None,self.cp,self.view),0)
        self.assertEqual(e._track(None,{"tracks":[{}]},self.view),0)
        self.assertIsNone(getattr(e,"work_reserve",None))

    def test_scan_context_is_confined_to_ground_evidence(self):
        e=self.engine
        ledger={"tracks":[dict(unlocated=True,kind="ingredient") for _ in range(SOURCE_VIEW_CACHE)]}
        e._project_drop_locations=lambda *a:(hasattr(self.view,"_drop_scan"),getattr(e,"_history_lookup_depth",0))
        with patch.object(h,"ground_scan",return_value=h.ScanBands()):
            self.assertEqual(e._drop_locations(ledger,{},None,self.view),(True,1))
            self.assertEqual(e._history_lookup_depth,0)
            self.assertFalse(hasattr(self.view,"_drop_scan"))
            self.assertEqual(e._drop_locations(ledger,{"cmd_ingredient_blocked":"A"},None,self.view),(True,0))
            for key in ("planned_target","_preflight_anchor","pending_sweep","planned_swipe_view"):
                with patch.object(e,key,object(),create=True):
                    self.assertEqual(e._drop_locations(ledger,{},None,self.view),(False,0))
            e._project_drop_locations=Mock(side_effect=ValueError)
            with self.assertRaises(ValueError):
                e._drop_locations(ledger,{},None,self.view)
            self.assertEqual(e._history_lookup_depth,0)
            self.assertFalse(hasattr(self.view,"_drop_scan"))
