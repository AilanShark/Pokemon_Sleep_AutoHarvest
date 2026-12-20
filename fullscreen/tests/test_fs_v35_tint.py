"""In-memory controls using archived terrain and supplied standing poses.
Measured image identity, variant, missing form, individual links and authority
are separate. These checks have no actuator or game connection.
"""
import collections
import hashlib
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from test_fs_v35_environment import REAL, ROOT
import sleep_gallery as gallery
import sleep_geometry as geo
import sleep_observations as book
import sleep_species as species
import sleep_terrain_tint as tint
import sleep_vision as sv


def field(first):
    key="5bf26465918363a9b4b7c8f75114e133edfebe9651fb9d18cad056abfd48e35e"
    relative="2026-12-15/cmd-151645-ee007f4c/screenshots/"+key+".png"
    source=next(REAL/p/relative for p in ("patrol_data/runs","PMSleep_runs_archive")
                if (REAL/p/relative).is_file())
    assert source.resolve()==source
    payload=source.read_bytes()
    assert hashlib.sha256(payload).hexdigest()==key
    raw=cv2.imdecode(np.frombuffer(payload,np.uint8),1)
    image=cv2.resize(sv.as_canvas(geo.reference_frame(raw)),geo.WORK,interpolation=cv2.INTER_AREA)
    bg=image[235:645,1420:1830].copy()
    assert hashlib.sha256(bg).hexdigest()=="3cc6075322913a4396c97dc65fa43ebc6bb9456668518a965e389f6794b5bfd1"
    board=np.tile(bg,(3,5,1))[:1166,:1866].copy()
    sites=[(120,135),(1326,135),(105,593),(1338,593),(728,332)]
    for i,(l,t) in enumerate(sites,first):
        if first<0:
            break
        row=gallery._library()[0][i]
        p=ROOT/"patrol_data/datasets/pokemon_reference"/row['source']
        b=p.read_bytes()
        assert p.resolve()==p and hashlib.sha256(b).hexdigest()==row['sha256']
        src=cv2.imdecode(np.frombuffer(b,np.uint8),-1)
        # Unscaled forms use the same arbitrary raster size as the offline
        # controls, never a newly inferred world or camera measurement.
        side=(min(338,round(32.39*max(row['width_u'],row['height_u'])))
              if row['width_u'] and row['height_u'] else 153)
        f=min(side/max(row['body_xywh'][2:]),350/max(src.shape[:2]))
        src=cv2.resize(src,None,fx=f,fy=f,interpolation=cv2.INTER_AREA if f<=1 else cv2.INTER_LINEAR)
        extra=(-i)%3
        if (i+extra)%2==0:
            src=cv2.flip(src,1)
        h,w=src.shape[:2]
        x=(410-w)//2+(i*7)%44-22
        y=(410-h)//2+(i*17)%40-20
        alpha=src[:,:,3:4].astype(np.float32)/255.
        light=np.float32([.95,.99,.97] if extra else [1.,1.,1.])
        tile=bg.copy()
        zone=tile[y:y+h,x:x+w]
        zone[:]=np.clip(np.rint(src[:,:,:3]*alpha*light+zone*(1.-alpha)),0,255).astype(np.uint8)
        board[t:t+410,l:l+410]=tile
    return board


class TerrainTint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample=field(0)
        cls.eevee=field(30)

    def test_five_instances_keep_ordinary_and_shiny_separate(self):
        for ppu in (32.39,None):
            checksum=hashlib.sha256(self.sample).hexdigest()
            found=species.find(self.sample,ppu)
            self.assertEqual(collections.Counter(h['species_id']for h in found),{'1':2,'10':2,'104':1})
            pair=sorted((q for q in found if q['species_id']=='1'),key=lambda h:h['point'][0])
            self.assertEqual([p['variant']for p in pair],['normal','shiny'])
            self.assertTrue(all(q['name_zh']=='妙蛙種子' for q in pair))
            self.assertTrue(all(species._contains(q,q['point']) for q in found))
            self.assertEqual(checksum,hashlib.sha256(self.sample).hexdigest())
            self.assertEqual(tint.recover(self.sample,found,ppu),[])

    def test_five_eevee_behind_a_uniform_rim_keep_different_ids(self):
        initial=species.find(self.eevee,32.39,display_extras=False)
        self.assertLess(len(initial),5)
        v=sv.View(True,image=self.eevee,hud_verified=True,scene_key='greengrass_isle',scene_status='CAMP_READY')
        obs=book.Observations(NS(adapter=NS(actual=(2304,1440))))
        with patch.object(obs,'_record'):
            obs.field(v,None,'fixture')
        hits=v._field_actors
        self.assertEqual(len(hits),5)
        self.assertEqual(len({h['target_id']for h in hits}),5)
        self.assertTrue(all(h['species_id']=='133' for h in hits))
        self.assertTrue(any(h['form_id'] is None and h['display_name']=='伊布' for h in hits))
        self.assertIsNone(obs.bound)
        self.assertFalse(v.targets)

    def test_measurement_cannot_authorize_a_row_or_home_return(self):
        extra=[h for h in species.find(self.sample,32.39)
               if h['evidence'].get('shape_constraint')=='terrain_tint']
        self.assertEqual(len(extra),3)
        for hit in extra:
            q=species._measurement(hit,1.,(2304,1440))
            self.assertTrue(q['evidence']['display_only'])
            self.assertFalse(q['geometry_verified'])
            self.assertTrue(q['occluded'])
            self.assertIsNone(q['safe_body_virtual'])
            self.assertIsNone(q['bubble_owner'])
            self.assertFalse(book.Observations._home_body(q))
            self.assertIsNone(book._hint([q],geo.to_virtual(q['core_reference'])))
            self.assertLessEqual(q['contour_work'],hit['mask'].size)
            self.assertTrue(q['candidates'])
            self.assertTrue(q['evidence']['source_sha256'])

    def test_no_additions_for_an_existing_body_or_hidden_hud(self):
        cover=dict(box=(230,224,380,395))
        other=tint.recover(self.sample,[cover],32.39)
        self.assertEqual(len(other),2)
        self.assertTrue(all(q['point'][0]>400 for q in other))
        with patch.object(geo,'HUD_NATIVE',((0,0,*geo.NATIVE_SCREEN),)):
            self.assertEqual(tint.recover(self.sample,[],None),[])
        self.assertEqual(tint.recover(self.sample[100:380,110:450],[],32.39),[])

    def test_empty_ground_and_no_evidence_no_names(self):
        self.assertEqual(species.find(field(-1),32.39),[])
        with patch.object(tint.texture,'_assess',return_value=None):
            self.assertEqual(tint.recover(self.sample,[],None),[])

    def test_regular_first_pass_and_skill_paths_do_not_request_display_help(self):
        with patch.object(tint,'recover',side_effect=AssertionError("no local authority")):
            normal=species.find(self.sample,32.39,display_extras=False)
            self.assertEqual([q['species_id']for q in normal],['10','10'])
            species.find(self.sample,32.39,full=True,roi=(180,160,417,453))
            species.find(self.sample,32.39,full=False)
