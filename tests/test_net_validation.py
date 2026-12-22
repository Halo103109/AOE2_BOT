"""Published numbers must agree with the actual releases, not just the planning table."""
import json
from pathlib import Path
from random import Random
import unittest

from tools import net_first_budget, net_growth_short, net_pace, net_wave_oracle


def read(name):
    return json.loads((Path(__file__).resolve().parents[1]/'experiments/teachers'/
                       f'ab-net-{name}.json').read_bytes())


class Exposure(unittest.TestCase):
    def test_samples_and_controls(self):
        rows = read('071-opportunities')['matches']
        for r, n in zip(rows, (2, 1), strict=True):
            game = read(r['version']+'-arabia-01')
            self.assertIsNone(r['training_gain'])
            self.assertFalse(r['paired'] or game['setup']['paired'])
            self.assertEqual(game['setup']['active_model'], '0.6.6')
            self.assertFalse(r['played_with_wave'])
            self.assertEqual(len(r['wave_scores_posthoc']), n)
            self.assertEqual(r['trace_sha256'], game['trace']['sha256'])
            for k in ('seat', 'first_pressure', 'first_redirect', 'seconds_to_redirect', 'archer_requests'):
                self.assertEqual(r['first'][k], game['trace']['response'][0][k])
            self.assertEqual(r['intervals'], net_growth_short.summarize(game['checkpoints'])['interval_count'])
        self.assertIsNone(rows[0]['first']['opportunities']['lowered_wood'])
        alt = rows[1]['first']['opportunities']['lowered_wood']
        self.assertEqual((alt['seconds_earlier'], alt['active']), (58, 0))

    def test_short_match_not_extrapolated(self):
        prefix = read('071-tempo-short')
        cp = read('071-arabia-01')['checkpoints']
        self.assertLess(len(cp), prefix['planned_points'])
        self.assertEqual(len(cp), prefix['measured_points'])
        for data in prefix['arms'].values():
            self.assertEqual(net_pace.compare(cp, data['checkpoints'])['mae'], data['mae'])

    def test_held_model_worse_than_simple(self):
        info = read('073-train')
        test = info['test']
        self.assertEqual(info['steps'], 2000)
        self.assertEqual(len(info['candidates']), 12)
        self.assertEqual([s['part'] for s in test['sources']], list(range(32)))
        self.assertEqual(test['orders'], 32 * test['formations'])
        self.assertEqual(test['totals']['model']['redirects'], 32733)
        self.assertLess(test['intervals']['always']['high'], 0)
        self.assertTrue(test['checks']['gain'])
        self.assertFalse(test['checks']['simple'] or test['eligible'])
        self.assertEqual(info['mode'], 'observe')

    def test_budget_intersection(self):
        rng = Random(74017)
        for _ in range(2500):
            stock = (rng.randrange(20, 300), rng.randrange(26, 85), rng.randrange(45, 240))
            income = tuple(rng.randrange(500) for _ in range(3))
            phase, busy = rng.randrange(26), rng.randrange(36)
            for first in (4, 7):
                a = net_first_budget.simulate(stock, income, first, phase=phase, busy=busy)
                b = net_wave_oracle.simulate(stock, income, first, phase, busy)
                for k in ('tc_idle', 'villagers', 'bows', 'skirms', 'followup'):
                    self.assertEqual(a[k], b[k])
