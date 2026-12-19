import json
import unittest

import numpy as np

from training.waves_eval import (FOLDER, THREATS, WAVES, actors, decision, difference,
                                 free_for_all, wave_game)


class DefenderComparison(unittest.TestCase):
    def test_matching_decisions(self):
        bank = actors()
        self.assertIn('waves', bank)
        raw = json.loads((FOLDER/'results.json').read_text())
        self.assertEqual(raw['total_starts'], 10240)
        self.assertEqual(len({c['seed'] for c in raw['cells']}), 20)
        result = decision(raw['overall'], raw['schedules'])
        self.assertEqual(raw['decision'], result)
        self.assertFalse(result['special']['improvement'])
        self.assertEqual(result['selected'], 'lines')
        self.assertTrue(result['pass_defense'])
        self.assertEqual(raw['ffa']['n'], 2048)
        for t in THREATS:
            self.assertGreaterEqual(raw['ffa']['results'][t]['ci95_pp'][0], -2)
        self.assertTrue(raw['approved'])

    def test_own_counterfactual_and_fixed_scheduling(self):
        candidate = actors()['lines']
        a = ('short_gold', WAVES[1], 2, 40001, 32, 'counter', candidate)
        x = wave_game(*a)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x, wave_game(*a))
        self.assertFalse(np.allclose(x, wave_game(*a, late=True)))
        model = actors()['v3']
        data = free_for_all(99187, 48, 'ring', 'rush', model)
        self.assertTrue((data[:, 1] <= 5/6).all())
        self.assertTrue((data[:, 1] > 0).any())

    def test_even_weighting_by_cell(self):
        v = difference([np.full(4, 1), np.full(14, 13)])
        self.assertEqual(v['delta'], 7)
        self.assertEqual(v['ci95'], [7, 7])
        with self.assertRaises(ValueError):
            difference([np.zeros(1)])
