"""Record the specific already-captured frames used for a blocked ingredient."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_fs_ground_full as ground
import test_sleep_loop as patrol


class BlockedFrameEvidence(unittest.TestCase):
    def setUp(self):
        fixture = ground.GroundTaps('test_red_badge_opens_direct_sale_immediately')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.phone, self.engine = fixture.phone, fixture.engine
        self.food = patrol.Target('ingredient', 'honey', (620,1450))
        self.before = patrol.scene(self.food)
        self.phone.frame = self.before
        self.engine.start()
        self.images = {}
        self.phone.evidence = lambda frame, label: self.images.get(id(frame), 'before.png')

    def sample(self, name, *targets):
        frame = patrol.scene(*targets)
        self.images[id(frame)] = name + '.png'
        return frame

    def direct_attempt(self, badge, stays=True):
        early = self.sample('early-badge')
        flight = self.sample('late-flight')
        first = self.sample('settled-first', *([self.food] if stays else []))
        last = self.sample('settled-last', *([self.food] if stays else []))
        after = Mock(side_effect=[early,flight,first,last])
        self.phone.capture = lambda: after() if self.phone.taps else self.before
        self.fixture.badges = [None,badge,None]
        self.engine.step()
        self.assertEqual(after.call_count, 4)
        self.assertEqual(self.phone.taps, [self.food.point])
        return self.fixture.opened()

    def test_direct_badge_and_settled_pair_have_distinct_provenance(self):
        event = self.direct_attempt('gray')
        block = event['collection_block_evidence']
        self.assertEqual((block['settled_first'], block['settled']), ('settled-first.png','settled-last.png'))
        self.assertEqual(block['badge_evidence'], 'early-badge.png')
        self.assertEqual(block['evidence'], event['prompt_evidence'])
        self.assertEqual(event['prompt_evidence'], 'early-badge.png')
        self.assertEqual((event['full_check'],event['sale_budget_reserved']), (True,False))

    def test_unbadged_bounce_records_pair_without_inventing_a_badge(self):
        event = self.direct_attempt(None)
        block = event['collection_block_evidence']
        self.assertEqual((block['settled_first'],block['settled']), ('settled-first.png','settled-last.png'))
        self.assertIsNone(block['badge_evidence'])
        self.assertEqual(block['basis'], 'settled_ingredient_for_capacity_check')

    def test_flying_then_collected_never_opens_an_event(self):
        self.assertIsNone(self.direct_attempt('gray', stays=False))

    def test_sweep_row_records_both_samples_already_taken(self):
        self.engine._sweep_probe = (self.before,[self.food],self.before)
        self.fixture.badges = ['red']
        self.phone.capture = Mock(side_effect=[self.sample('sweep-badge'),
            self.sample('sweep-first',self.food),self.sample('sweep-last',self.food)])
        self.assertTrue(self.engine._after_sweep_row([self.food.point]))
        self.assertEqual(self.phone.capture.call_count, 3)
        self.assertFalse(self.phone.taps)
        event = self.fixture.opened()
        block = event['collection_block_evidence']
        self.assertEqual((block['badge_evidence'],block['settled_first'],block['settled']),
                         ('sweep-badge.png','sweep-first.png','sweep-last.png'))
        self.assertEqual(block['virtual_point'], list(self.food.point))
        self.assertFalse(event['full_check'])
