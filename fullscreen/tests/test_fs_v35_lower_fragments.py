"""Body-labelled crops from cycles 519 and 520, never a source of an action."""
from pathlib import Path
import hashlib
import unittest

import cv2
import numpy as np

from test_fs_v35_observations import ROOT, ob, sp, sv, geo, drop, ref
import sleep_fragments as fragments
import sleep_partial as partial
import sleep_texture as texture


DIGEST = {
    2: "81617627565e9cb071ff26c02b552a23adcf312bd583421a2d4b595e5c6d0f5e",
    3: "417270059b9f30e11d4d2a412bb832b1032d96638429a6937427b5e08d63717a",
    4: "948efd421e59dd0dd9ae0a81d931eac9f12363500f8519a483d3d8707a875474",
    8: "34a43f9aa2cf65f8f7eca24ce29c395b91c1c98fdccb9d001f28e4bc65dd986a",
    9: "895a35e0a5d681ec54185a4b17525f478c01bd8ea10fdc135655239c378137e0",
    11: "322e6e6c4764214b3d77ae54fe3fa99fd5e13812919aedbc57fe6cf934e7b4b2",
    13: "1513ce0e0701a3c05f22e4d0c15ab419cc988333e43f2bd01f0d1341f63592cf",
}


def photo(index):
    base = ROOT.parents[1] if ROOT.parent.name == "backup" else ROOT
    path = Path("2026-12-15/cmd-230057-529746b1/screenshots") / (DIGEST[index]+".png")
    p = next(f for name in ("patrol_data/runs", "PMSleep_runs_archive", "patrol_data/runs_archive")
             if (f := base/name/path).is_file())
    assert p.resolve() == p
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGEST[index]
    canvas = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
    # The 519 fixtures are reference frames, the 520 fixtures are raw
    # screenshots from a 2304x1440 viewport. Check each pinned source.
    expected = (2304,1440) if index in (8,9,11) else geo.NATIVE_SCREEN
    assert canvas.shape[1::-1] == expected and geo.landscape_size(expected)
    virtual = sv.as_canvas(canvas)
    assert virtual.shape[1::-1] == geo.VIRTUAL
    return cv2.resize(virtual, geo.WORK, interpolation=cv2.INTER_AREA)


class PartialBodies(unittest.TestCase):
    def test_adjacent_clipped_shell_and_gown_remain_separate(self):
        for i in (2, 3):
            im = photo(i)
            for z in (None, 1., 1.059):
                with self.subTest(scene=i, scale=z):
                    added = partial.detect(im, [], z*geo.WORK[1]/36 if z else None)
                    self.assertEqual(sorted(h["species_id"] for h in added), ["213","282"])
                    pixels = np.zeros(im.shape[:2], np.uint8)
                    top = geo.work_box(geo.HUD_NATIVE[4])[1]-260
                    keep = partial._valid(im, top)
                    for hit in added:
                        l,t,r,b = hit["box"]
                        self.assertFalse(np.any(pixels[t:b,l:r] & hit["mask"]))
                        self.assertFalse(np.any((keep[t-top:b-top,l:r]==0) & (hit["mask"]!=0)))
                        pixels[t:b,l:r] |= hit["mask"]
                        self.assertTrue(sp._contains(hit,hit["point"]))
                        self.assertLess(b,geo.WORK[1])
                        self.assertIsNone(hit["form_id"])
                        self.assertIsNone(hit["variant"])

    def test_only_current_exposed_pixels_count(self):
        im = photo(13)
        actor = next(r for r in partial.detect(im, []) if r["species_id"]=="213")
        a = sp._measurement(actor,1.,(2304,1440))
        self.assertEqual(a["name_zh_tw"],"壺壺")
        self.assertLess(a["contour_reference_est"],a["bbox_area"]*.55)
        self.assertTrue(a["occluded"])
        self.assertFalse(a["geometry_verified"])
        remaining = partial.detect(im,[actor])
        self.assertEqual([q["species_id"] for q in remaining], ["282"])
        self.assertEqual(partial.detect(im,[actor,*remaining]),[])
        self.assertEqual(partial.detect(im[:200],[]),[])

    def test_complete_field_never_duplicates_a_resolved_neighbour(self):
        from test_fs_v35_fragments import photo as motion_photo
        for im in (photo(13), motion_photo(14)):
            hits = sp.find(im,geo.WORK[1]/36,full=True)
            self.assertEqual(sum(q["species_id"]=="282" for q in hits),1)
            self.assertEqual(sum(q["species_id"]=="214" for q in hits),2)
            self.assertEqual(partial.detect(im,hits,geo.WORK[1]/36),[])
        hits = sp.find(photo(13),geo.WORK[1]/36,full=True)
        self.assertEqual(sum(q["species_id"]=="213" for q in hits),1)

    def test_unverified_controls_and_erased_foreground_are_not_evidence(self):
        im = photo(2)
        l,t,r,b = geo.work_box(geo.HUD_NATIVE[4])
        im[t:b,l:r] = (120,185,57)
        self.assertEqual(partial.detect(im,[]),[])
        blank = np.full_like(im,(91,190,51))
        self.assertEqual(partial.detect(blank,[]),[])
        im = photo(3)
        blank[t:b,l:r] = im[t:b,l:r]
        self.assertEqual(partial.detect(blank,[]),[])

    def test_badge_neighbour_requires_shell_neck_and_both_limbs(self):
        for i in (8, 9):
            im = photo(i)
            for scale in (None, geo.WORK[1] / 36):
                hits = [q for q in partial.detect(im, [], scale) if q["species_id"] == "213"]
                self.assertEqual(len(hits), 1)
                hit = hits[0]
                proof = hit["evidence"]["local"]
                self.assertGreater(proof["neck_pixels"], 0)
                self.assertGreater(proof["covered_model_pixels"], 0)
                self.assertEqual(len(proof["paired_limbs"]), 2)
                l,t,r,b = hit["box"]
                self.assertFalse(np.any(hit["mask"] &
                              (partial._valid(im, 0)[t:b,l:r] == 0)))
                actor = sp._measurement(hit, 1., (2304, 1440))
                self.assertFalse(actor["geometry_verified"])
                self.assertTrue(actor["occluded"])
                self.assertIsNone(actor["form_id"])
                self.assertIsNone(actor["variant"])
                self.assertFalse(drop.propose(ref.drop_rules(), actor, 1.).points)
                self.assertFalse(ob.Observations._home_body(actor))
                self.assertIsNone(ob._hint([actor], geo.to_virtual(actor["core_reference"])))

            for x0,x1 in ((l-3,l+49), (r-53,r+3)):
                altered = im.copy()
                altered[b-54:b+5,x0:x1] = (100,169,73)
                self.assertFalse(any(q["species_id"]=="213" for q in partial.detect(altered,[])))

    def test_complete_view_counts_badge_neighbours_only_once(self):
        for i in (8, 9, 11):
            hits = sp.find(photo(i), None, full=True)
            visible = [h for h in hits if h["species_id"] == "213"]
            self.assertEqual(len(visible), 1)
            self.assertTrue(visible[0]["evidence"]["partial_hud"])
            self.assertEqual(partial.detect(photo(i), hits), [])

    def test_lifted_tail_requires_floating_ground_and_limbs(self):
        im=photo(4)
        h=next(q for q in fragments.detect(im,[],None) if q["species_id"]=="151")
        self.assertEqual(h["evidence"]["shape_constraint"],"raised_tail_and_separate_ground")
        self.assertGreater(h["ground"][1],h["box"][3])
        self.assertFalse(sp._contains(h,h["ground"]))
        l,t,r,b=h["box"]
        im[b:b+114,l-40:r+40]=(90,189,58)
        self.assertFalse(any(q["species_id"]=="151" for q in fragments.detect(im,[],None)))
        self.assertFalse(fragments._raised_tail(np.ones((84,62),np.uint8),.95,.95,
                        {"warm_core":1.,"pink_support":1.}))

    def test_no_suggestion_or_input_from_partial_across_screens(self):
        for hit in [*partial.detect(photo(2),[]), *fragments.detect(photo(4),[],None)]:
            for size in ((1920,1200),(2304,1440),(2560,1600),(3840,2400)):
                a=sp._measurement(hit,1.,size)
                self.assertTrue(a["occluded"])
                self.assertFalse(a["geometry_verified"])
                p=geo.to_virtual(a["core_reference"])
                a["safe_body_virtual"]=list(p)
                self.assertIsNone(ob._hint([a],p))
                self.assertFalse(ob.Observations._home_body(a))
                self.assertFalse(drop.propose(ref.drop_rules(),a,1.).points)

    def test_all_background_all_foreground_and_packed_ties(self):
        shapes=texture.bank()[2]
        for m in (np.zeros((40,40),bool), np.ones((40,40),bool), shapes[0], shapes[-1]):
            expected=np.array([(shapes & x).sum(axis=(1,2)) for x in (m,m[:,::-1])])
            np.testing.assert_array_equal(texture._intersections(m,texture.bank()[-1]), expected)
