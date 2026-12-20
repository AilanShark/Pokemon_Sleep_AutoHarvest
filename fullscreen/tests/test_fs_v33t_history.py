"""F.60 historical evidence on Greengrass never provides live consent."""
import hashlib, unittest
from dataclasses import replace
import numpy as np
import test_fs_v30_history as old

h=old.history
ISLE="greengrass_isle"

class Green(old.Recognizer):
    def inspect(self,frame):
        observed=super().inspect(frame)
        return replace(observed,scene_key=ISLE,island_match=(ISLE,70,1.0,0.95))


class BoundHistory(unittest.TestCase):
    def setUp(self):
        old.HistoryTests.setUp(self)
        self.vision=Green()
        self.path=h.entry_path(self.vision,self.source,self.cache)

    def fresh(self):
        return self.vision.inspect(h._image(self.source)[0])

    def test_record_is_read_only_and_has_no_preflight(self):
        orig=h.observe(self.vision,self.source,self.cache)
        other=Green()
        other._inspection_key=b"old"
        other._inspection_view=object()
        hit=h.observe(other,self.source,self.cache)
        self.assertEqual(other.calls,0)
        self.assertIsNone(other._inspection_key)
        self.assertIsNone(other._inspection_view)
        self.assertIsNone(hit._verified_by)
        self.assertIsNone(hit._preflight_static)
        self.assertEqual(other._last_island,orig.island_match)
        for field in h._MASKS+("image",):
            actual=getattr(hit,field)
            np.testing.assert_array_equal(actual,getattr(orig,field))
            self.assertFalse(actual.flags.writeable)
        for field in h._VALUES+h._TARGETS:
            self.assertEqual(getattr(hit,field),getattr(orig,field))

    def test_partial_or_other_layout_cannot_persist(self):
        v=self.fresh()
        for key,val in (("camp",False),("hud_verified",False),("top_overlay",True),
                        ("illumination",("altered",)),("scene_status","UNKNOWN"),
                        ("island_match",None),("island_match",(ISLE,)),
                        ("island_match",("taupe_hollow",70,1.0,.8)),
                        ("scene_key","other"),("sweep_block",None)):
            with self.subTest(key=key,val=val):
                self.assertFalse(h._write(self.path,replace(v,**{key:val}),historical=True))
        self.assertFalse(self.path.exists())

    def test_preflight_or_live_capture_cannot_supply_green_entry(self):
        v=self.fresh()
        v._stationary_ref_id=2
        self.assertFalse(h._write(self.path,v,historical=True))
        v._stationary_ref_id=None
        v.stage_timing["fast_preflight"]=True
        self.assertFalse(h._write(self.path,v,historical=True))
        v.stage_timing.clear()
        self.assertFalse(h._write(self.path,v))
        self.vision._inspection_view=v
        v._preflight_static=object()
        frame=h._image(self.source)[0]
        self.vision._inspection_key=hashlib.blake2b(memoryview(np.ascontiguousarray(frame)),digest_size=16).digest()
        h.remember(self.vision,self.source,v,self.cache)
        self.assertFalse(self.path.exists())

    def test_different_settings_and_corruption_force_full_recognition(self):
        self.assertTrue(h.prepare(self.vision,self.source,self.cache))
        a=Green()
        a._history_environment="2"*64
        new=h.entry_path(a,self.source,self.cache)
        new.parent.mkdir()
        new.write_bytes(self.path.read_bytes())
        self.assertFalse(h.verify_entry(a,self.source,self.cache))
        self.assertTrue(h.prepare(a,self.source,self.cache))
        self.assertEqual(a.calls,1)
        self.path.write_bytes(self.path.read_bytes()[:-15])
        self.assertTrue(h.prepare(self.vision,self.source,self.cache))
        self.assertEqual(self.vision.calls,2)
        self.source.write_bytes(self.source.read_bytes()+b"modified")
        self.assertIsNone(h.observe(self.vision,self.source,self.cache))

    def test_modified_lighting_or_reference_forces_reinspection(self):
        self.assertTrue(h.prepare(self.vision,self.source,self.cache))
        a=Green()
        a.exposure=True
        self.assertFalse(h.prepare(a,self.source,self.cache))
        a.exposure=False
        a._scene_reference=object()
        self.assertFalse(h.prepare(a,self.source,self.cache))
        self.assertEqual(a.calls,2)
        self.assertTrue(h.verify_entry(self.vision,self.source,self.cache))
