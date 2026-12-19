import json
import unittest

import numpy as np

from training.campaign import Campaign, PERIOD, STEPS
from training.crowd import MODES, SEEDS, SIZES, scheduled, vary_income
from training.crowd_eval import CROWD, SOURCE, score
from training.production import actor, from_file, quantize


class CrowdTests(unittest.TestCase):
    def test_schedule_and_pairing(self):
        for p in SIZES:
            game = Campaign(17, 153, teams=(None,)*p)
            orig = game.flow.copy()
            vary_income(game, np.random.default_rng(1))
            self.assertFalse(np.array_equal(orig, game.flow))
            for i in range(1, p):
                np.testing.assert_allclose(game.flow[:game.n], game.flow[i*game.n:(i+1)*game.n])
            for mode in MODES:
                plan = scheduled(game, np.random.default_rng(1), mode)
                self.assertEqual(plan.shape, (STEPS//PERIOD, game.size))
                if mode == 'strongest':
                    self.assertTrue((plan == -1).all())
                    continue
                self.assertTrue(((plan >= 0) & (plan < p)).all())
                self.assertFalse((plan == np.arange(game.size)//game.n).any())
                if mode == 'ring':
                    self.assertTrue((plan == plan[0]).all())
                    values = plan[0].reshape(p, game.n)
                    self.assertTrue((np.sort(values, axis=0) == np.arange(p)[:, None]).all())
        with self.assertRaises(ValueError):
            scheduled(Campaign(5, 123, teams=(1, 1, 2)), np.random.default_rng(2))

    def test_frozen_replicas(self):
        spec = json.loads((CROWD/'actors.json').read_text())
        self.assertEqual(tuple(spec['seeds']), SEEDS)
        self.assertEqual(spec['source'], SOURCE)
        self.assertEqual(spec['games'], 3276800)
        w = from_file(CROWD/'policy.json')
        np.testing.assert_allclose(w, np.mean(spec['weights'], axis=0), atol=1e-14, rtol=0)
        f = actor(quantize(w))
        for mode in MODES:
            a = score(f, 5, mode, 22824, 32)
            np.testing.assert_array_equal(a, score(f, 5, mode, 22824, 32))
            self.assertTrue(np.all((a >= 0) & (a <= 1)))

    def test_report(self):
        report = json.loads((CROWD/'report.json').read_text())
        self.assertEqual(report['n'], 2048)
        self.assertEqual(tuple(map(int, report['scenarios'])), SIZES)
        cells = [v[m] for v in report['scenarios'].values() for m in MODES]
        self.assertEqual(len(cells), len(set(x['seed'] for x in cells)))
        for group in ('v2', 'v3', 'crowd'):
            self.assertAlmostEqual(report['primary'][group], np.mean([x[group] for x in cells]), places=5)
        summary = report['primary']
        self.assertEqual(report['passed'], summary['vs_v3']['ci95_pp'][0] > 0
                         and summary['vs_v2']['ci95_pp'][0] >= -1
                         and all(report['by_mode'][m]['vs_v2']['ci95_pp'][0] >= -2 for m in MODES))
