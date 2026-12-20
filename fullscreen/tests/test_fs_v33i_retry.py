"""Additional in-memory checks for v33i. No device or account I/O."""
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from sleep_loop import Engine

class GreenRetry(TestCase):
    def setUp(self):
        self.e=Engine.__new__(Engine)
        self.e._boundary_view_matches=Mock(return_value=True)
        self.cp=dict(scene_key='greengrass_isle',last_motion='NO_MOVEMENT_CONFIRMED',
                     last_vertical_path=[[1545,1898],[1545,1364]],position=[0,1044.],
                     edges={'up':1044.,'down':-1107.4725}, edge_evidence={'down':'down.png'})
        self.v=NS(camp=True, scene_key='greengrass_isle')

    def test_flank_swap_symmetric_only_same_direction(self):
        retry=self.e._green_retry_right
        self.assertTrue(retry(self.cp,'down',False))
        self.assertFalse(retry(self.cp,'up',False))
        self.cp['last_vertical_path']=[[2930,1000],[2930,1480]]
        self.assertFalse(retry(self.cp,'up',True))
        self.assertTrue(retry(self.cp,'down',True))

    def test_malformed_untracked_and_non_green(self):
        retry=self.e._green_retry_right
        for change in [dict(last_vertical_path=v) for v in [None,[],[[2,1]],[[0,99],[1,50]],[[300,200],[300,-1]]]]+[
                       dict(last_motion='MOVED'),dict(last_motion='UNKNOWN'),dict(scene_key='taupe_hollow')]:
            for original in (False,True):
                self.assertIs(retry({**self.cp,**change},'down',original), original)

    def test_opposite_position_refuses_even_an_apparent_match(self):
        self.assertFalse(self.e._hud_edge_supported(self.cp,'down',self.v))
        self.e._boundary_view_matches.assert_not_called()

    def test_missing_edge_and_evidence_cannot_prove_side(self):
        self.cp.update(edges={},edge_evidence={})
        self.assertFalse(self.e._hud_edge_supported(self.cp,'down',self.v))
        self.e._boundary_view_matches.assert_not_called()

    def test_reference_fallback_requires_the_same_scene_and_matching_view(self):
        self.cp.update(edges={})
        self.assertTrue(self.e._hud_edge_supported(self.cp,'down',self.v))
        self.e._boundary_view_matches.return_value=False
        self.assertFalse(self.e._hud_edge_supported(self.cp,'down',self.v))
        self.e._boundary_view_matches.return_value=True
        self.v.scene_key='taupe_hollow'
        self.assertFalse(self.e._hud_edge_supported(self.cp,'down',self.v))
