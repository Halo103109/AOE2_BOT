import unittest
from unittest.mock import patch

from tests.test_net_fork_per import network
from tools import net_fork_review as review


def row(group, gain, rule, signal):
    counts = [4, 0, signal, 4] + [0]*8
    return dict(group=group, gain=gain, x=counts, raw=counts, budget=[100, 30, 60, 0],
                split='valid', rule=rule, net=rule, balance=0, villagers=0, produced_villagers=0)


class TestReview(unittest.TestCase):
    def test_move_scope_and_map_weight(self):
        rows = [row('a', 100, True, 0), row('a', 16, False, 3),
                row('b', 12, False, 5)]
        model = network(weights=[(3, 2, 1)])
        result = review.validation(rows, model, dict(index=2, cut=1, ge=True))
        self.assertEqual((result['groups'], result['orders'], result['changes']), (2, 3, 2))
        self.assertEqual((result['added'], result['vetoed']), (2, 1))
        self.assertEqual(result['deltas']['rule']['mean'], ((-100+16)/2+12)/2)
        self.assertEqual(result['deltas']['always']['mean'], -25)
        self.assertEqual(result['deltas']['stump']['mean'], 0)

    def test_refuse_non_validation_rows_before_scoring(self):
        for split in ('train', 'test'):
            with self.assertRaises(ValueError):
                review.validation([dict(split=split)], None, None)

    def test_training_diagnostics_request_only_training(self):
        study = [dict(row(mode, 7, True, 2), mode=mode, split='train')
                 for mode in ('1v1', '2v2')]
        with patch.object(review.audit.source, 'read', return_value=(study, {})) as read:
            result = review.directions('plan')
        read.assert_called_once_with('plan', splits=('train',))
        self.assertEqual(result['directions']['2v2']['positive']['rows'], 1)
        self.assertEqual(result['coverage']['1v1']['forces']['repeated'], 0)
