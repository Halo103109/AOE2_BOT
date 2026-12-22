"""A seat and its swapped partners share their complete, blinded paired block."""
from unittest import TestCase

from training.economy import holdout as h


class EconomicHoldout(TestCase):
    def test_world_counts_and_unique_interventions(self):
        models = {a: None for a in h.ARMS}
        duel, team = (h.schedule(models, k) for k in ('duel','team'))
        self.assertEqual(len(duel), 1536)
        self.assertEqual(len(team), 768)
        self.assertFalse({j['seed'] for j in duel} & {j['seed'] for j in team})
        for group in (duel, team):
            self.assertEqual(len({(j['seed'], j['slot'], j['arm']) for j in group}), len(group))
            self.assertTrue(all(j['strategies'].count('balanced') == 1 for j in group))
            self.assertTrue(all(j['sample'] is None and j['seconds'] == 1500 for j in group))

    def test_incomplete_blocks_remain_visible(self):
        rows = [dict(seed=77, slot=1, arm=a, start='hash', outcome=dict(status='timeout'),
                     checkpoints={}) for a in h.ARMS]
        self.assertEqual(h.report(rows)['incomplete_seeds'], [77])
        self.assertFalse(h.report(rows)['comparisons'])
        for wrong in (rows[:-1], rows+rows[:1], [*rows[:-1],dict(rows[-1],start='new')]):
            with self.assertRaises(ValueError):
                h.paired(wrong)
