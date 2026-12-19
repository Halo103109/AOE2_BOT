import json
import unittest

import numpy as np

from training.campaign import (
    Campaign, COST, DATA, HP, NAMES, STEPS, TABLE, TEST, TRAIN, UPGRADE, WAIT, clash,
)
from training.train_campaign import BASE, FEATURES, evaluate, observe, sample


class CampaignTest(unittest.TestCase):
    def setUp(self):
        self.env = Campaign(1, 42)
        self.env.flow.fill(0)
        self.env.stock.fill(600)
        self.env.hp.fill(0)
        self.env.tech[:, 1:] = False

    def advance(self, left=WAIT, right=WAIT):
        return self.env.step([left, right])

    def test_shared_range_and_one_time_research(self):
        env = self.env
        self.advance(2)
        np.testing.assert_array_equal(env.stock[0], 600 - UPGRADE[2])
        self.assertFalse(env.legal()[0, 2:4].any())
        with self.assertRaises(ValueError):
            self.advance(3)
        self.assertEqual(env.turn, 1)
        self.advance(0)  # The stable remains available.
        self.assertFalse(env.tech[0, 2])
        self.advance()
        self.assertTrue(env.tech[0, 2])
        self.assertEqual(env.hp[0, 0], HP[0])
        self.assertEqual(env.hp[0, 2], 0)
        self.advance(2)
        self.assertEqual(env.hp[0, 2], 0)
        self.advance()
        self.assertEqual(env.hp[0, 2], HP[2])
        self.advance(2)
        self.advance()
        self.assertEqual(env.hp[0, 2], 2*HP[2])
        np.testing.assert_array_equal(env.stock[0], 600 - UPGRADE[2] - 2*COST[2] - COST[0])

    def test_income_cannot_fund_orders_retroactively(self):
        self.env.stock.fill(0)
        self.env.flow[:, 0] = COST[0]
        for invalid in (0, -1, WAIT + 1, 0.5):
            with self.assertRaises(ValueError):
                self.advance(invalid)
        self.advance()
        self.advance(0)
        self.assertEqual(self.env.stock[0].sum(), 0)
        self.assertEqual(self.env.hp[0, 0], 0)
        self.advance()
        self.assertEqual(self.env.hp[0, 0], HP[0])

    def test_all_pure_armies_match_chombat(self):
        for i, j, a, b in TABLE['reference']:
            self.env.hp.fill(0)
            self.env.hp[0, i], self.env.hp[1, j] = HP[i]*8, HP[j]*8
            clash(self.env.hp, self.env.enemy)
            np.testing.assert_allclose(self.env.hp.sum(axis=1), [a, b])

    def test_casualties_wounds_and_economic_feedback(self):
        env = self.env
        env.hp[0, 0], env.hp[1, 1] = 800, 440
        for _ in range(4):
            reward = self.advance()
        self.assertEqual(env.hp[0, 0], 464)
        self.assertEqual(env.losses[0, 0], 3)
        self.assertGreater(reward[0], 0)
        self.assertAlmostEqual(reward.sum(), 0)
        env.flow[:, 4] = 100
        self.advance()
        self.assertEqual(env.hp[0, 0], 464)
        self.assertEqual(env.stock[0, 0], 700)
        self.assertLess(env.stock[1, 0], 700)
        self.assertGreaterEqual(env.stock[1, 0], 685)

    def test_no_hidden_enemy_state_or_future_income(self):
        before = observe(self.env)
        self.env.stock[1] = 0
        self.env.tech[1] = True
        self.env.job[1] = 1
        self.env.eta[1] = 15
        self.env.flow[:] = 200
        for x, y in zip(before, observe(self.env)):
            np.testing.assert_array_equal(x[0], y[0])

    def test_full_rollout(self):
        self.assertFalse(set(TRAIN) & set(TEST))
        env = Campaign(32, 123)
        rng = np.random.default_rng(91)
        start = np.ceil(env.hp / HP)
        for _ in range(STEPS):
            _, prior, mask = observe(env)
            actions, _ = sample(prior, mask, rng)
            env.step(actions)
            self.assertTrue((env.stock >= 0).all())
            np.testing.assert_array_equal(start + env.trained - env.losses, np.ceil(env.hp/HP))
            np.testing.assert_allclose(env.score, -env.score[env.enemy])
        with self.assertRaises(RuntimeError):
            env.step(actions)

    def test_paired_evaluation(self):
        scores = evaluate(BASE, TEST[0], 72, 12)
        self.assertEqual(scores['win_delta_pp'], 0)
        self.assertEqual(scores['learned'], scores['v1'])
        self.assertEqual(scores['v1']['v1']['margin'], 0)

    def test_exported_actors(self):
        for folder in (DATA, DATA / 'bias'):
            spec = json.loads((folder / 'policy.json').read_text())
            self.assertEqual(spec['features'], FEATURES)
            self.assertEqual(spec['actions'], NAMES + ['wait'])
            w = np.array(spec['weights'])
            self.assertEqual(w.shape, BASE.shape)
            self.assertTrue(np.isfinite(w).all())
            self.assertTrue(w[0].any())
            self.assertEqual(bool(w[1:].any()), folder == DATA)


if __name__ == '__main__':
    unittest.main()
