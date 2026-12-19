import unittest

import numpy as np

from training.lines import COST, HP, IDLE, TIME
from training.waves import CONTACTS, PERIOD, WAVES, Waves, arrivals, guard_reward


class WavesTests(unittest.TestCase):
    def test_arrival_shapes_and_valid_targets(self):
        for size in (2, 3, 4, 5, 7, 8):
            for d in (0, size-1):
                for mode in (*WAVES, 'train'):
                    present, seats = arrivals(np.random.default_rng(50), size, d, 32, mode)
                    at = present.reshape(CONTACTS, size, 32)
                    self.assertTrue(at[:, d].all())
                    self.assertTrue((at.sum(axis=1) >= 2).all())
                    if mode == 'relay':
                        self.assertTrue((at.sum(axis=1) == 2).all())
                    if mode == 'together':
                        self.assertTrue(at.all())
                    if mode == 'late':
                        self.assertTrue((at[:2].sum(axis=1) == 2).all())
                        self.assertTrue(at[-1].all())
                    target = seats*32+np.arange(size*32)%32
                    self.assertTrue(np.take_along_axis(present, target, axis=1).all())
                    self.assertFalse(np.any(seats.reshape(at.shape)[:, d] == d))

    def test_away_army_spends_and_finishes_without_sharing_information(self):
        env = Waves(1, 30, teams=(None, 1, 1), defender=0, mode='relay', group='normal')
        absent, = np.flatnonzero(~env.present[0])
        env.stock[:] = 1000
        env.flow[:] = 0
        env.last_seen[absent, 2] = 42
        before = env.hp[absent].copy()
        orders = np.full(env.size, IDLE)
        orders[absent] = 0
        env.step(orders)
        self.assertEqual(env.eta[absent, 2], TIME[0]-15)
        orders[:] = IDLE
        for _ in range(PERIOD-1):
            reward = env.step(orders)
        before[0] += HP[0]
        np.testing.assert_equal(env.hp[absent], before)
        np.testing.assert_equal(env.stock[absent], 1000-COST[0])
        self.assertEqual(env.last_seen[absent, 2], 42)
        for key in ('damage', 'score', 'front'):
            self.assertEqual(getattr(env, key)[absent], 0)
        self.assertEqual(reward[absent], 0)
        self.assertEqual(env.efficiency[absent], 1)
        for _ in range(PERIOD):
            env.step(orders)
        self.assertTrue(env.present[1, absent])
        self.assertNotEqual(env.last_seen[absent, 2], 42)

    def test_no_leak_from_future_arrivals(self):
        a = Waves(7, 47, teams=(2, 3, 2), defender=1, mode='together')
        b = Waves(7, 47, teams=(2, 3, 2), defender=1, mode='late')
        self.assertFalse(np.all(a.present == b.present))
        for _ in range(PERIOD):
            np.testing.assert_equal(a.features(a.legal()), b.features(b.legal()))
            for env in (a, b):
                env.step(np.full(env.size, IDLE))

    def test_illegal_coalitions_and_rewards(self):
        for teams, seat in [((1, 1, 2), 0), ((1, 2, 3), 1), ((1, 1), 0), ((1, 2), 2)]:
            with self.assertRaises(ValueError):
                Waves(5, 9, teams=teams, defender=seat)
        self.assertGreater(guard_reward(-600, True), guard_reward(-600, False))
        self.assertGreater(guard_reward(-600, False), guard_reward(-1800, False))
