"""Archived border cases, device rounding, live mask renewal and the dispatch gate."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import numpy as np

import test_fs_v31_sweep_refresh as fixture
import sleep_cmd as cmd
import sleep_geometry as geo
import sleep_loop as loop
import sleep_sweep_pixels as check
import sleep_vision as sv

SIZES=((1920,1200),(2304,1440),(2560,1600),(3840,2400))
EDGE=((1291,1639),(2573,1926))
A,B,C=(geo.to_virtual(p) for p in ((1100,1639),(1140,1639),(1180,1639)))


def harness(test):
    s=fixture.SweepRefresh("test_long_row_is_rechecked_before_expiry_and_completes")
    s.setUp()
    test.addCleanup(s.doCleanups)
    s.io.adapter.actual=SIZES[0]
    s.io.adapter.android_display=8
    s.io.adapter.sf_display='surface'
    s.io.adapter.to_native.side_effect=geo.to_native
    s.io.adapter.input_args.return_value=['-d','8']
    s.io.profile=dict(safe_zone_native=geo.SAFE_ZONE_NATIVE)
    s.io.before_sweep.side_effect=lambda fr,ps:list(ps)
    return s


class Dispatch(unittest.TestCase):
    def test_projection_has_no_inward_correction(self):
        for p in EDGE:
            self.assertFalse(geo.in_hud_native(p,12))
            self.assertTrue(geo.in_safe_zone_native(p))
            self.assertIsNone(check.projected(p,SIZES[0]))
            for size in SIZES[1:]:
                self.assertEqual(check.projected(p,size),geo.device_point(p,size))
        for p in [(0,0),(-2,601),(4520,900),(8,289),(2300,2124),(950.5,1100),("12",1700)]:
            self.assertIsNone(check.projected(p,SIZES[1]))

    def test_invalid_viewport_or_tighter_profile(self):
        for size in (None,(1920,1080),(0,0),(1920,),('1920',1200),(1920.,1200),[1920,1200]):
            self.assertIsNone(check.projected((900,1200),size))
        # A projected pixel can cross a custom profile edge too.
        zone=dict(geo.SAFE_ZONE_NATIVE,x1=1291)
        self.assertIsNone(check.projected((1291,1000),SIZES[0],zone=zone))
        self.assertEqual(check.projected((1291,1000),SIZES[3],zone=zone),(1291,1000))

    def test_exhaustive_hud_edges_both_axes(self):
        for size in SIZES+((1600,1000),(2880,1800),(3200,2000)):
            for x,y,r,b in geo.HUD_NATIVE:
                cx,cy=(x+r)//2,(y+b)//2
                for gap in range(9,17):
                    for q in ((x-gap,cy),(r+gap,cy),(cx,y-gap),(cx,b+gap)):
                        if not geo.in_safe_zone_native(q):
                            self.assertIsNone(check.projected(q,size))
                            continue
                        expected=geo.device_point(q,size)
                        physical=tuple(a*g/k for a,g,k in zip(expected,geo.NATIVE_SCREEN,size))
                        safe=all(geo.in_safe_zone_native(p) and not geo.in_hud_native(p,12)
                                 for p in (q,physical))
                        self.assertEqual(check.projected(q,size),expected if safe else None)

    def test_mask_on_rounded_device_pixel_has_independent_veto(self):
        mask=np.zeros(geo.WORK[::-1],np.uint8)
        view=NS(camp=True,image=object(),sweep_block=mask)
        e=loop.Engine.__new__(loop.Engine)
        e.io=NS(adapter=NS(actual=SIZES[0]))
        for nx in range(810,900):
            p=geo.to_virtual((nx,980))
            wx,wy=sv.reduced(p)
            rx,ry=[round(d*w/g)for d,w,g in zip(geo.device_point(geo.to_native(p),SIZES[0]),geo.WORK,SIZES[0])]
            if wx!=rx:break
        self.assertNotEqual(wx,rx)
        self.assertEqual(e._screen_sweep_points(view,[p]),[p])
        mask[ry,rx+3*(1 if rx>wx else -1)]=255
        self.assertEqual(e._safe_sweep_points(view,[p]),[p])
        self.assertEqual(e._screen_sweep_points(view,[p]),[])
        self.assertIsNone(check.projected((1100,980),SIZES[1],mask=np.zeros((3,4),np.uint8)))

    def test_planner_excludes_pixel_and_keeps_the_other_rows(self):
        eng=loop.Engine.__new__(loop.Engine)
        eng.io=NS(adapter=NS(actual=SIZES[0]))
        view=NS(camp=True,targets=(),sweep_block=np.zeros(geo.WORK[::-1],np.uint8))
        # Actual row positions from #210, with both reference and device checks.
        xs=[1025,1069,1113,1158,1202,1247,1291]
        grid=[geo.to_virtual((x,y)) for y in (1639,1695)for x in xs]
        bottom=geo.to_virtual((0,1570))[1]
        box=(1148,1501,1665,bottom)
        body=(1393,1771)
        pred=NS(points=grid,details=dict(bottom_y=1570))
        audit={}
        pts,rect=eng._row_plan(view,"heracross",body,dict(scaled_box=box),prediction=pred,audit=audit)
        self.assertEqual(box,rect)
        self.assertNotIn(geo.to_virtual(EDGE[0]),pts)
        self.assertEqual(len(pts),12)
        self.assertEqual(len(set(y for x,y in pts)),2)
        self.assertEqual(audit['pixel_veto'],[dict(reference=[1291,1639],viewport=[1920,1200],
                                                  reason='device_margin_or_mask')])
        self.assertTrue(set(pts)<set(grid))
        self.assertEqual(eng._screen_sweep_points(view,pts),pts)
        for size in SIZES[1:]:
            eng.io.adapter.actual=size
            plan,_=eng._row_plan(view,"heracross",body,dict(scaled_box=box),prediction=pred)
            self.assertEqual(len(plan),13)
            self.assertIn(geo.to_virtual(EDGE[0]),plan)

    def test_rows_cannot_be_reduced_to_one(self):
        eng=loop.Engine.__new__(loop.Engine)
        eng.io=NS(adapter=NS(actual=SIZES[0]))
        view=NS(camp=True,targets=(),sweep_block=np.zeros(geo.WORK[::-1],np.uint8))
        grid=[geo.to_virtual((x,y)) for y in (1639,1695)for x in (1247,1291)]
        box=(1148,1501,1665,geo.to_virtual((0,1570))[1])
        plan,_=eng._row_plan(view,'heracross',(1393,1771),dict(scaled_box=box),
                             prediction=NS(points=grid,details=dict(bottom_y=1570)))
        self.assertFalse(set(grid)&set(plan))
        by_row={y for _,y in plan}
        self.assertTrue(by_row and all(sum(y==row for _,y in plan)>=2 for row in by_row))

    def test_display_change_after_first_point_prevents_following_input(self):
        h=harness(self)
        def poll():
            if h.io.sweep_sent:
                h.io.adapter.android_display=6
        h.io.controls.poll.side_effect=poll
        self.assertEqual(h.sweep([A,B,C],tap_seconds=.15),1)
        self.assertEqual(h.adb.call_count,1)
        self.assertIn('STALE_FRAME',h.io.sweep_interrupted)

    def test_mapped_command_change_stops_before_dispatch(self):
        h=harness(self)
        with patch.object(cmd,'device_command',return_value=('tap',646,820)):
            with self.assertRaisesRegex(cmd.FrameChanged,'SAFE_ZONE'):
                h.sweep([A,B,C],tap_seconds=.15)
        h.adb.assert_not_called()

    def test_viewport_change_on_refresh_retains_exact_earlier_receipts(self):
        h=harness(self)
        def capture():
            h.io.adapter.actual=SIZES[1]
            return h.capture()
        h.io.capture.side_effect=capture
        self.assertEqual(h.sweep([A,B,C],tap_seconds=2),2)
        self.assertEqual(h.io.sweep_sent,[A,B])
        self.assertEqual(h.adb.call_count,2)
        self.assertIn('STALE_FRAME',h.io.sweep_interrupted)

    def test_duplicate_physical_pixels_rejected(self):
        h=harness(self)
        pts=[geo.to_virtual((x,980)) for x in (1100,1101)]
        with self.assertRaisesRegex(cmd.FrameChanged,'SAFE_ZONE'):
            h.sweep(pts,tap_seconds=.15)
        h.adb.assert_not_called()
