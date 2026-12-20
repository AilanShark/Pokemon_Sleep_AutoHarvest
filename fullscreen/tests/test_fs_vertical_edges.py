from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from sleep_loop import Engine

class FullScreenEdges(TestCase):
    def setUp(self):
        self.e = e = Engine.__new__(Engine)
        self.run = dict(attempts={},trigger_count=56,completed_laps=0,direction_stages=[],lap_evidence=[])
        self.cp = dict(edges={"down":0,"up":638},position=[0,638],seek=None,pending_drops=[],tracks=[],still=0)
        @contextmanager
        def edit():
            yield self.run,self.cp,{},{}
        e._update = edit
        self.view = NS(camp=True)
        e.io = NS(adapter=NS(landscape=True),swipe=Mock(),wait=Mock(),evidence=Mock(return_value="image"))
        e.vision = NS(ground=lambda *a: True, drag=lambda v,d,n: ((1000+100*n,1400),(1000+100*n,1000)),
                      motion=lambda *a: "NO_MOVEMENT_CONFIRMED")
        e._capture=lambda: ("after",self.view)
        e._remember_drops=Mock()
        e.captured_at=0

    def move(self,d):
        return self.e._move(self.view,"before",self.view,self.run,self.cp,"patrol:lap-1-"+d,d)

    def test_identical_edges_do_not_count(self):
        self.run["direction_stages"]=[dict(lap=1,direction="up")]
        for _ in range(3):
            self.assertIn("不計圈",self.move("down"))
        self.assertEqual(self.run["completed_laps"],0)
        self.assertEqual(self.cp["edges"],{"down":0,"up":638})

    def test_known_edges_turn_after_one_still_drag(self):
        # v23 (user 2026-12-04): AGENTS 14.5 also for the landscape up/down
        # patrol: one valid still drag at an edge this cycle already verified,
        # after the crossing from the opposite edge was proven.
        self.move("up")
        self.assertEqual([d["direction"] for d in self.run["direction_stages"]],["up"])
        self.cp["position"][1]=0
        self.move("down")
        self.assertEqual(self.run["completed_laps"],1)
        self.assertEqual([d["boundary_basis"] for d in self.run["direction_stages"]],
                         ["one_still_plus_verified_edge"]*2)

    def test_new_edge_still_needs_two_independent_proofs(self):
        # v24b (2026-12-04 使用者定案): 橫向最遠鏡頭下，已自對側跨越抵達新邊界時
        # 不重複確認三次，1 次有效無位移即可記錄邊界參考畫面並換邊。
        self.cp["edges"]={"down":0}
        self.move("up")
        self.assertEqual([d["boundary_basis"] for d in self.run["direction_stages"]],["one_still_vertical_boundary"])
        self.assertIn(("unknown", "up"), self.e.boundary_views)

    def test_intermediate_wrong_side_and_uncertain(self):
        for y in (638,630,600,300,700):
            self.cp["position"][1]=y
            self.assertFalse(self.e._distinct_vertical_edge(self.cp,"down"))
        self.cp["edges"].clear()
        self.assertFalse(self.e._distinct_vertical_edge(self.cp,"up"))
