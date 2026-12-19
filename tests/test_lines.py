import unittest

import numpy as np

from training.campaign import TABLE
from training.lines import (ACTIONS, FEATURES, GROUPS, HP, IDLE, KERNEL, Lines, STEPS,
                            UPGRADE, COST, combat, initial_weights, quantize)


class LineEnvironmentTests(unittest.TestCase):
    def test_pure_replays_and_legacy_kernel(self):
        self.assertEqual(len(KERNEL['reference']), 49)
        for a, b, first, second in KERNEL['reference']:
            hp = np.eye(IDLE)[[a, b]]*HP*8
            combat(hp, np.array([1, 0]))
            np.testing.assert_array_equal(hp.sum(axis=1), [first, second])
        for when, table in KERNEL['events'].items():
            np.testing.assert_array_equal(np.asarray(table)[:4, :4], TABLE['events'][when])

    def test_prior_and_visible_fields(self):
        w = quantize(initial_weights())
        self.assertEqual(w.shape, (len(FEATURES), len(ACTIONS)))
        self.assertEqual(len(FEATURES), len(set(FEATURES)))
        env = Lines(1, 301, group='construction')
        x = env.features(env.legal())[0].copy()
        env.opens[0, 2] += 1
        env.hp[1] += 15
        env.stock[1] *= 4
        env.flow[:] = 0
        np.testing.assert_array_equal(env.features(env.legal())[0], x)
        env.opens[0, 2] = 99
        self.assertTrue((env.features(env.legal())[0] != x).any())

    def test_upgrade_wounded_force_and_queue(self):
        env = Lines(1, 18, group='normal')
        env.hp[:] = 0
        env.hp[0, 4] = 79
        env.tech[:, 1:] = False
        env.stock[:] = 999
        env.flow[:] = 0
        env.step([1, 2])
        self.assertFalse(env.legal()[0, 4])
        self.assertFalse(env.legal()[1, 5:7].any())
        with self.assertRaises(ValueError):
            env.step([4, 5])
        self.assertEqual(env.turn, 1)
        env.step([IDLE, IDLE])
        self.assertFalse(env.tech[0, 1])
        env.step([IDLE, IDLE])
        self.assertEqual(env.hp[0, 4], 0)
        self.assertEqual(env.hp[0, 1], 99)
        self.assertEqual(env.converted[0, 0], 2)
        self.assertFalse(env.legal()[0, 4])
        self.assertTrue(env.legal()[0, 1])
        np.testing.assert_array_equal(env.stock[0], 999-UPGRADE[1])

    def test_base_without_gold_and_range_only(self):
        env = Lines(1, 83, group='normal')
        env.stock[:] = [500, 500, 0]
        env.tech[:, 1:] = False
        np.testing.assert_array_equal(env.legal()[0], [False]*4+[True, False, True, True])
        env = Lines(3, 3, group='range_only')
        env.stock[:] = 750
        for i in range(STEPS):
            self.assertFalse(env.legal()[:, [0, 1, 4]].any())
            env.step(np.full(env.size, IDLE))

    def test_ledger_and_births(self):
        for group in ('train', *GROUPS):
            rng = np.random.default_rng(452)
            env = Lines(57, 872, teams=(1, 2, 2), group=group)
            before = np.ceil(env.hp/HP).sum(1)
            stock = env.stock.copy()
            for t in range(STEPS):
                legal = env.legal()
                orders = np.where(legal, rng.random(legal.shape), -1).argmax(1)
                ready = np.column_stack((env.tech, np.ones((env.size, 3), dtype=bool)))
                bill = np.where(ready[:, :, None], COST, UPGRADE)
                rows = np.flatnonzero(orders != IDLE)
                stock[rows] -= bill[rows, orders[rows]]
                stock += env.flow[:, t]*env.efficiency[:, None]
                env.step(orders)
                np.testing.assert_allclose(env.stock, stock, atol=1e-8, rtol=0)
                self.assertTrue((env.stock >= -1e-8).all())
                np.testing.assert_array_equal(np.ceil(env.hp/HP).sum(1),
                                              before+env.trained.sum(1)-env.losses.sum(1))
