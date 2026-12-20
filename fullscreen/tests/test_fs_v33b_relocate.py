"""Greengrass re-localisation must never send input, turn or credit a lap."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tests'),str(ROOT/'tools')]
import sleep_geometry as geo
import test_fs_v26_target as fx

class Relocate(unittest.TestCase):
    def setUp(self):
        fixture=fx.Flow()
        self.e=fixture.engine()
        self.run,self.cp=fixture.run,fixture.cp
        self.run.update(completed_laps=0,direction_stages=[],attempts={'patrol:lap-1-up':1})
        self.cp.update(seek=None,scene_key='greengrass_isle',camera_key='test.json',edges={},position=[0,30],
                       edge_evidence={'down':'origin'},vertical_calibration={'down':{'evidence':'origin'}},
                       target_origin={'stage':'patrol:lap-1-up','side':'down','evidence':'origin'})
        self.e.camera=NS(target=False,env={'scene':'greengrass_isle'},path=Path('test.json'))
        self.e.zoom_pending=False
        self.e._collect_stationary=Mock(return_value=True)
        self.e._move=Mock(return_value='move')
        self.e._recover_missing_edge=Mock(return_value='recover')
        self.first=NS(scene_key='greengrass_isle',camp=True,_source_frame=lambda:'a')
        self.view=NS(scene_key='greengrass_isle',camp=True)
        update=patch('sleep_camera.greengrass_offset',return_value={'dy':868.6})
        self.offset=update.start()
        self.addCleanup(update.stop)

    def step(self):
        return self.e._patrol_move(self.first,'b',self.view,self.run,self.cp)

    def test_skill_reset_recovers_only_opposite_y_without_turn_or_input(self):
        self.assertIn('萌綠之島',self.step())
        self.assertEqual(self.cp['edges'],{'down':30-868.6*geo.VIRTUAL_SCALE[1]})
        self.assertEqual(self.cp['position'],[0,30])
        self.assertEqual(self.run,{'completed_laps':0,'direction_stages':[],'attempts':{'patrol:lap-1-up':1}})
        self.e._move.assert_not_called()
        self.e.io.native_pinch.assert_not_called()
        self.assertEqual(self.step(),'move')
        self.offset.assert_called_once()

    def test_reversed_direction_and_uncertain_registration(self):
        for value in (None,{'dy':-95}):
            self.offset.return_value=value
            self.assertEqual(self.step(),'recover')
            self.assertEqual(self.cp['edges'],{})

    def test_stale_ledger_or_control_latch_keeps_existing_recovery(self):
        for override in ({'intent':{'kind':'help'}},{'zoom_required':True},{'unknown':1},
                         {'game_reentry':{'phase':'LOADING'}},{'pending_sweep':{'active':True}},
                         {'camera_key':'old.json'},{'scene_key':'taupe_hollow'},{'vertical_calibration':{}},
                         {'edge_evidence':{'down':'old'}},{'target_origin':{'stage':'patrol:lap-2-up','side':'down','evidence':'origin'}}):
            with patch.dict(self.cp,override):
                self.assertEqual(self.step(),'recover')
                self.offset.assert_not_called()

    def test_stationary_pair_required(self):
        self.e._collect_stationary.return_value=False
        self.assertEqual(self.step(),'recover')
        self.offset.assert_not_called()

    def test_zero_movement_never_proves_crossing(self):
        self.offset.return_value={'dy':0}
        self.assertIn('萌綠之島',self.step())
        self.assertFalse(self.e._crossed_from_opposite(self.cp,'up'))
        self.assertFalse(self.e._distinct_vertical_edge(self.cp,'up'))

    def test_down_leg_keeps_up_stage(self):
        self.run['direction_stages']=[{'lap':1,'direction':'up'}]
        self.cp.update(target_origin={'stage':'patrol:lap-1-down','side':'up','evidence':'top'},
                       edge_evidence={'up':'top'},vertical_calibration={'up':{'evidence':'top'}})
        self.offset.return_value={'dy':-322}
        self.assertIn('萌綠之島',self.step())
        self.assertEqual(self.cp['edges'],{'up':30+322*geo.VIRTUAL_SCALE[1]})
        self.assertEqual(len(self.run['direction_stages']),1)
        self.assertEqual(self.run['completed_laps'],0)
