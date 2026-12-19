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

    def test_two_against_one(self):
        env = Campaign(1, 3, teams=('family', 'solo', 'family'))
        env.hp.fill(0)
        env.hp[:, 0] = [1100, 1000, 1000]
        np.testing.assert_array_equal(env.enemy, [1, 0, 1])
        for _ in range(4):
            reward = env.step([WAIT, WAIT, WAIT])
        # Both allies fire. The solo army attacks just the larger one.
        np.testing.assert_array_equal(env.hp[:, 0], [892, 504, 1000])
        self.assertGreater(reward[0], 0)
        self.assertEqual(reward[0], reward[2])
        self.assertEqual(reward[1], -reward[0])
        env.hp[0] = 0
        self.assertEqual(env.enemy[1], 2)

    def test_layouts_and_batch_isolation(self):
        for layout in [(None,)*3, (1, 2, 1, 2), (1, 2, 3, 1, 2), (None,)*8]:
            with self.subTest(layout=layout):
                env = Campaign(6, 71, teams=layout)
                rng = np.random.default_rng(12)
                rows = np.arange(env.size)
                for _ in range(STEPS):
                    enemy = env.enemy
                    np.testing.assert_array_equal(enemy % env.n, rows % env.n)
                    for i, j in zip(rows // env.n, enemy // env.n):
                        self.assertNotEqual(i, j)
                        if layout[i] is not None:
                            self.assertNotEqual(layout[i], layout[j])
                    x, prior, mask = observe(env)
                    actions, _ = sample(x @ BASE + prior, mask, rng)
                    reward = env.step(actions)
                    self.assertEqual(reward.shape, (env.size,))
                    self.assertTrue(np.isfinite(reward).all())

    def test_layout_requires_opposition(self):
        for layout in [(), (None,), ('a', 'a')]:
            with self.assertRaises(ValueError):
                Campaign(1, 3, teams=layout)

    def test_ties_do_not_focus_first_slot(self):
        for players in (3, 4, 5, 8):
            env = Campaign(9, 41, teams=(None,)*players)
            env.hp[:] = [300, 0, 0, 0]
            np.testing.assert_array_equal(np.sort(env.enemy), np.arange(env.size))
            for _ in range(4):
                env.step(np.full(env.size, WAIT))
            self.assertTrue(np.all(env.score == 0))
            self.assertEqual(np.unique(env.hp[:, 0]).size, 1)

    def test_explicit_targets_and_last_observation(self):
        env = Campaign(2, 53, teams=(1, 1, 2))
        env.hp[:] = [100, 0, 0, 0]
        env.hp[2:4] = [200, 0, 0, 0]
        order = [WAIT]*6
        with self.assertRaises(ValueError):
            env.step(order, [2, 2, 2, 2, 0, 0])
        for _ in range(3):
            env.step(order)
        self.assertFalse(env.last_seen.any())
        with self.assertRaises(ValueError):
            env.step(order, [1, 1, 2, 2, 0, 0])
        self.assertEqual(env.turn, 3)
        env.step(order, [2, 2, 2, 2, 0, 1])
        np.testing.assert_array_equal(env.last_seen[4:, 0], [1, 2])
        self.assertEqual(env.hp[2, 0], 200)
        self.assertLess(env.hp[3, 0], 200)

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
