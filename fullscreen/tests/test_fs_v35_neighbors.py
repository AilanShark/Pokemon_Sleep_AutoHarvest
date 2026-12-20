"""Archived contact, downsampled bridges and control separation, no device."""
import json
import hashlib
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import cv2
import numpy as np

from test_fs_v35_environment import REAL, ROOT, sv, field
import sleep_geometry as geo
import sleep_neighbors as nb
import sleep_observations as book
import sleep_pose as poses
import sleep_species as sp
import sleep_skill_group as group
import sleep_skill_float as floating

FIXTURE = ROOT / "tests/v35/neighbors.json"


def frame(index, viewport=geo.NATIVE_SCREEN):
    payload = FIXTURE.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == "99813eed2f53f542adfeb38ca5a8b13c774a11c2b5e5c1b748f45699062b68c3"
    row = json.loads(payload)["items"][index]
    p = field.guard.run_image(REAL / row["path"], data=REAL/"patrol_data")
    body = p.read_bytes()
    assert p.stem == row["sha256"] == hashlib.sha256(body).hexdigest()
    src = cv2.imdecode(np.frombuffer(body, np.uint8), 1)
    assert src.shape[1::-1] == geo.NATIVE_SCREEN
    if viewport != geo.NATIVE_SCREEN:
        src = cv2.resize(src, viewport, interpolation=cv2.INTER_AREA)
    return cv2.resize(sv.as_canvas(src), geo.WORK, interpolation=cv2.INTER_AREA)


def actors(hits):
    return sorted((q for q in hits if q["species_id"] == "214"), key=lambda q: q["point"][0])


class Neighbors(unittest.TestCase):
    def verify(self, index, hits, image, zoom, size=geo.NATIVE_SCREEN):
        two = actors(hits)
        self.assertEqual(len(two), 2)
        union = np.zeros(image.shape[:2], np.uint8)
        boxes = json.loads(FIXTURE.read_bytes())["items"][index]["boxes640"]
        for h, expected in zip(two, boxes):
            q = sp._measurement(h, zoom, size)
            self.assertEqual(q["name_zh_tw"], "赫拉克羅斯")
            self.assertTrue(sp._contains(h, h["point"]))
            x, y = [u/6 for u in q["core_reference"]]
            l, t, r, b = expected
            self.assertTrue(l < x < r and t < y < b, (x, y, expected))
            self.assertAlmostEqual((l+r)/2, q["center_x"]/6, delta=18)
            a, c, u, v = h["box"]
            pixels = h["mask"] != 0
            self.assertEqual(pixels.shape, (v-c, u-a))
            self.assertEqual(np.count_nonzero(pixels), q["contour_work"])
            self.assertFalse(np.any((union[c:v,a:u] != 0) & pixels))
            union[c:v,a:u][pixels] = 1
            if h["evidence"].get("shape_constraint") != "separate_plates":
                continue
            self.assertTrue(h["evidence"]["display_only"])
            self.assertFalse(q["geometry_verified"])
            self.assertIsNone(q["safe_body_virtual"])
            self.assertIsNone(q["bubble_owner"])
            self.assertIsNone(q["variant"])
            self.assertFalse(book.Observations._home_body(q))
            self.assertIsNone(book._hint([q], geo.to_virtual(q["core_reference"])))
            blue = poses.plane(poses.codes(image[c:v,a:u]), "214") != 0
            self.assertFalse(np.any(pixels & ~blue))
            for rect in geo.HUD_NATIVE:
                x0,y0,x1,y1 = geo.work_box(rect)
                self.assertFalse(np.any(union[y0:y1+1,x0:x1+1]))
            if q["form_id"]:
                self.assertEqual(q["form_id"], "standard_female")
                self.assertGreaterEqual(q["evidence"]["form_agreements"], 2)
        return two

    def test_recovers_body_contact_and_coarse_bridge(self):
        for j in (3, 4, 5, 9, 10, 17):
            im = frame(j)
            for zoom in (None, 1.):
                with self.subTest(j=j, zoom=zoom):
                    ppu = zoom*geo.WORK[1]/36 if zoom else None
                    hits = sp.find(im, ppu, full=True)
                    paired = self.verify(j, hits, im, zoom)
                    self.assertTrue(any(q["evidence"].get("shape_constraint") == "separate_plates" for q in paired))
                    self.assertTrue(all(q["evidence"].get("shared_component", j not in (9,10))
                                        == (j not in (9,10)) for q in paired))

    def test_native_conversion_on_real_crops(self):
        for j in (3,5,10,17):
            for width in (1920, 2304, 2560, 3840):
                with self.subTest(j=j, width=width):
                    size = width, width*10//16
                    im = frame(j, size)
                    for z in (None, 1.):
                        ppu = z*geo.WORK[1]/36 if z else None
                        pair = nb.separate(im, [], ppu)
                        self.verify(j, pair, im, z, size)

    def test_two_already_recognised_bodies_are_preserved(self):
        for j in (2,13,19,23):
            im=frame(j)
            ordinary=sp.find(im, full=True, display_extras=False)
            self.assertEqual(len(actors(ordinary)), 2)
            self.assertIs(nb.separate(im,ordinary,None),ordinary)

    def test_no_split_without_both_horns_or_both_cores(self):
        im = frame(3)
        parts = nb.separate(im, [], None)
        self.assertEqual(len(parts), 2)
        for part in parts:
            for feature in ("crest_work","core_work"):
                q = im.copy()
                x,y = part["evidence"][feature]
                if feature == "crest_work":
                    q[y-5:y+36, x-33:x+33] = [41,141,54]
                else:
                    q[y-65:y+69, x-75:x+75] = [41,141,54]
                self.assertEqual(nb.separate(q, [], None), [])
        self.assertEqual(nb.separate(im, [], 55.), [])
        self.assertEqual(nb.separate(im[1:], [], None), [])

    def test_conflicting_body_or_verified_identity_survives(self):
        im = frame(3)
        old = sp.find(im, full=True, display_extras=False)
        single, = actors(old)
        for other in (dict(single, species_id="151"),dict(single,form_id="standard"),
                      dict(single,status="unknown"),dict(single,variant="normal")):
            before = [other]
            self.assertIs(nb.separate(im, before, None), before)
        self.assertEqual(len(actors(nb.separate(im, old, None))), 2)
        self.assertEqual(len(actors(old)), 1)

    def test_fresh_associations_stay_unique(self):
        io=NS(adapter=NS(actual=(2304,1440)))
        journal=book.Observations(io)
        history=[]
        for n in (3,4):
            v=sv.View(True, image=frame(n), hud_verified=True, scene_key="greengrass_isle",
                      scene_status="CAMP_READY")
            with patch.object(journal,"_record"):
                journal.field(v, None, "test")
            pair=sorted((q for q in v._field_actors if q["species_id"]=="214"), key=lambda q:q["center_x"])
            self.assertEqual(len(pair),2)
            self.assertTrue(all(q["display_name"].startswith("赫拉克羅斯") for q in pair))
            ids=[a["target_id"] for a in pair]
            self.assertNotEqual(*ids)
            history.append(ids)
        self.assertEqual(history[0],history[1])
        self.assertIsNone(journal.bound)

    def test_does_not_enter_local_or_skill_reidentification(self):
        f = frame(3)
        v = NS(image=f)
        with patch.object(nb, "separate", side_effect=AssertionError("unexpected display-only branch")):
            sp.find(f, full=False)
            sp.find(f, full=True, roi=(600,520,1150,890))
            self.assertIsNone(group._sight(v, 1., geo.NATIVE_SCREEN))
            self.assertIsNone(floating._body(v, 1., geo.NATIVE_SCREEN, entire=True))
