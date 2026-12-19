import json
import unittest

import numpy as np

from training.lines import COST, HP, IDLE, SLOT, TIME, UPGRADE
from training.tempo import MIDDLE, TwoClocks, assert_parity
from training.tempo_eval import FILE, PROTOCOL, decision, report, sample
from training.waves import WAVES


class TempoTests(unittest.TestCase):
    def setUp(self):
        self.game = TwoClocks(2, 345, teams=(1, 2, 2), defender=0, group='normal')
        self.game.stock[:] = 1000
        self.idle = np.full(self.game.size, IDLE)

    def test_with_no_extra_order_every_boundary_matches(self):
        self.assertEqual(assert_parity(n=9)['steps'], 9*3*3*24)

    def test_no_second_income_and_next_unit_not_early(self):
        game = self.game
        game.tech[:, 1:] = False
        stock = game.stock.copy()
        trained = np.zeros(game.size, int)
        game.first(trained)
        np.testing.assert_equal(game.stock, stock-COST[0])
        np.testing.assert_equal(game.eta[:, SLOT[0]], TIME[0]-MIDDLE)
        with self.assertRaises(ValueError):
            game.step(trained)
        game.step(np.full(game.size, 4))
        np.testing.assert_allclose(game.stock, stock-COST[0]-COST[4]+game.flow[:, 0])
        np.testing.assert_equal(game.eta[:, SLOT[4]], TIME[4]-(15-MIDDLE))
        np.testing.assert_equal(game.trained, 0)
        game.first(self.idle)
        np.testing.assert_equal(game.trained, 0)
        game.step(self.idle)
        np.testing.assert_equal(game.trained[:, 0], 1)
        np.testing.assert_equal(game.trained[:, 4], 1)

    def test_midpoint_research_uses_the_same_building_and_preserves_wounds(self):
        game = self.game
        game.hp[:] = 0
        game.hp[:, 4] = 2*HP[4]-5
        game.tech[:, 1] = False
        game.flow[:] = 0
        game.first(self.idle)
        game.step(np.ones(game.size, int))
        np.testing.assert_equal(game.stock, np.full_like(game.stock, 1000)-UPGRADE[1])
        game.first(self.idle)
        self.assertFalse(game.legal()[:, 4].any())
        game.step(self.idle)
        game.first(self.idle)
        self.assertFalse(game.tech[:, 1].any())
        game.step(self.idle)
        np.testing.assert_equal(game.tech[:, 1], True)
        np.testing.assert_equal(game.hp[:, 1], 2*HP[1]-5)
        np.testing.assert_equal(game.hp[:, 4], 0)
        np.testing.assert_equal(game.converted[:, 0], 2)

    def test_same_building_freed_on_exact_midpoint_and_not_before(self):
        g = self.game
        g.tech[:, 1] = False
        g.first(np.full(g.size, 4))
        g.step(self.idle)
        self.assertFalse(g.legal()[:, 4].any())
        g.first(self.idle)
        self.assertTrue(g.legal()[:, 4].all())
        g.step(np.full(g.size, 4))
        np.testing.assert_equal(g.trained[:, 4], 1)
        np.testing.assert_equal(g.eta[:, SLOT[4]], TIME[4]-8)

    def test_missing_phase_and_unaffordable_order(self):
        g = self.game
        with self.assertRaises(ValueError):
            g.step(self.idle)
        g.stock[:] = 0
        with self.assertRaises(ValueError):
            g.first(np.full(g.size, 4))
        g.first(self.idle)
        with self.assertRaises(ValueError):
            g.first(self.idle)
        with self.assertRaises(ValueError):
            g.step(np.full(g.size, 4))
        g.step(self.idle)
        np.testing.assert_equal(g.stock, g.flow[:, 0])

    def test_paired_opponents_and_predeclared_gate(self):
        data = sample(dict(group='normal', mode='relay', n=8, seed=1046, defender=0),
                      'short', ('trained',))
        row = report([data])
        means = row['means']
        for name in ('normal', 'rivals'):
            self.assertEqual(means[name]['extra'], 0)
        self.assertEqual(means['anytime']['opportunities'], 24)
        self.assertGreater(means['both']['rival_extra'], 0)
        self.assertEqual(means['defense']['rival_extra'], 0)
        for key in ('normal', 'accelerated'):
            row['effects'][key].update(gap=dict(delta=20, ci95=[10, 30]),
                                       points_pp=dict(delta_pp=7, ci95_pp=[3, 11]))
        grid = dict.fromkeys(WAVES, row)
        self.assertTrue(decision(grid)['major_bottleneck'])
        row['effects']['accelerated']['points_pp']['delta_pp'] = 4.99
        self.assertFalse(decision(grid)['major_bottleneck'])
        self.assertTrue(decision(grid)['further_study'])
        row['effects']['accelerated']['gap']['ci95'][0] = 0
        self.assertFalse(decision(grid)['further_study'])

    def test_unchanged_simulation_and_registered_results(self):
        result = json.loads(FILE.read_text())
        self.assertEqual(result['protocol'], PROTOCOL)
        self.assertEqual(result['mid_second'], MIDDLE)
        self.assertEqual(result['overall']['starts'], 10240)
        self.assertEqual(result['sustained']['starts'], 2560)
        self.assertEqual(decision(result['modes']), result['decision'])
        for key, values in result['modes'].items():
            self.assertEqual(values['starts'], 2560)
            for arm, row in values['means'].items():
                self.assertAlmostEqual(row['food']+row['wood']+row['gold'], row['remaining'], places=5)
                self.assertLessEqual(row['extra'], row['available'])
                self.assertLessEqual(row['available'], row['opportunities'])
                if arm in ('normal', 'rivals'):
                    self.assertEqual(row['extra'], 0)
