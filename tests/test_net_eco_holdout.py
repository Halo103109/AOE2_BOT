"""A seat and its swapped partners share their complete, blinded paired block."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from training.economy import batch, holdout as h, labels, review


def _frame(delivered, *, castle=0):
    return dict(age=2 + castle, villagers=36, military=12, delivered=delivered,
                idle_tc_s=20.0, blocked_s=5.0, lost_villagers=1, idle_need_s=15.0,
                no_army=0, castle=castle, feudal_capped_s=670.0)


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

    def test_gate_only_for_complete_duel_and_group_validation(self):
        bonus = {'D': 400.0, 'D2': 300.0}
        rows = [dict(seed=seed, slot=1, arm=arm, start=f'w{seed}', outcome=dict(status='timeout'),
                     checkpoints={'1200.0': _frame(7000.0), '1500.0': _frame(10000.0 + bonus.get(arm, 0.0), castle=1)})
                for seed in (1, 2) for arm in h.ARMS]
        duel = h.report(rows, group='duel')
        self.assertEqual(duel, h.report(rows))
        self.assertTrue(duel['gate']['eligible'])
        with patch.object(h, 'evaluate', side_effect=AssertionError('team must not evaluate')):
            team = h.report(rows, group='team')
        self.assertNotIn('gate', team)
        self.assertEqual(team, {k: v for k, v in duel.items() if k != 'gate'})
        for bad in ('invalid', 'DUEL', '', None):
            with self.assertRaises(ValueError):
                h.report(rows, group=bad)

        roster = {a: None for a in h.ARMS}
        jobs = [dict(seed=r['seed'], slot=r['slot'], arm=r['arm'], teams=[1, 1, 2, 2],
                     strategies=['balanced', 'rush', 'boom', 'boom']) for r in rows]
        freeze = dict(models={k: batch.digest(v) for k, v in roster.items()},
                      schedules={'duel': batch.digest(jobs), 'team': batch.digest(jobs)})
        def read(path):
            if path.name == 'holdout.json':
                return freeze
            if path.name == 'report.json':
                return team
            return {}
        with (patch.object(h, 'roster', return_value=roster),
              patch.object(h, 'schedule', return_value=jobs),
              patch.object(labels, 'records', return_value=rows),
              patch.object(batch, 'read', side_effect=read),
              patch.object(h, 'evaluate', side_effect=AssertionError('team review must not evaluate'))):
            out = review.summarize_test(Path('unused'), 'team')['results']
        self.assertEqual(out['scope'], 'transfer only')
        self.assertNotIn('gate', out)
