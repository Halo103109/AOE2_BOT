from dataclasses import replace
import unittest

import numpy as np

from training.escort import K, P, X, dispatch, draw, duel, legacy, order


class EscortTests(unittest.TestCase):
    def test_old_accounting_both_clocks(self):
        f = draw(770, 256, K)
        pairs = dispatch(f)
        for key in ('original', 'pikes'):
            for issued in (f.fast, f.slow):
                legacy(f, pairs[key], issued)
        with self.assertRaises(ValueError):
            legacy(draw(773, 256, 3), pairs['original'], f.fast)

    def test_live_force_and_faulty_scout_report(self):
        f = draw(774, 16, X)
        f.intelligence[:] = [4, 0, 0]  # Completely unrelated to actual enemy.
        previous = dispatch(f)
        np.testing.assert_equal(previous['reported'][0], P)
        slots = np.arange(1, 9)
        spare = np.array([np.setdiff1d(slots, roster)[0] for roster in f.battle.seats])
        for urgent in (False, True):
            # Threat changes from one to two immediately before the request.
            second, _ = order(f, 'reported', urgent, extra=(spare,))
            np.testing.assert_equal(second, X)
            local = f.stock.copy()
            local[:, P] = 2
            np.testing.assert_equal(order(f, 'reported', urgent, eligible=local)[0], X)
            # Even with a knight sighting, the party cannot use absent pikes.
            available = f.stock.copy()
            available[:, K] = 4
            np.testing.assert_equal(order(replace(f, stock=available), 'reported', urgent)[0], K)
        f.intelligence[:, X] = 3
        np.testing.assert_equal(order(f, 'reported', True)[0], X)
        f.intelligence[:] = 0
        np.testing.assert_equal(order(f, 'reported', False)[0], X)

    def test_attacker_leaves_before_first_arrow(self):
        f = draw(775, 48, 3)
        u = (np.full(len(f), X), np.full(len(f), 3))
        d = duel(f, u, np.full(len(f), 80))
        np.testing.assert_equal(d['caught'], 0)
        np.testing.assert_equal(d['died'], 0)
        np.testing.assert_equal(d['personal'], 0)
        with self.assertRaises(ValueError):
            duel(f, u, f.fast, accuracy=-1)

    def test_arrow_at_range_but_no_melee_contact(self):
        f = draw(776, 1, K)
        f.battle.allied[:] = [84, 64]
        f.battle.duration[:] = 18
        f.battle.delay[:] = 0
        f.battle.defence[:] = 0
        u = (np.array([X]), np.array([4]))
        d = duel(f, u, np.array([0]), accuracy=100)
        # 15 tiles / 0.96 rounds up to 16. No second volley at t=18.
        self.assertEqual(d['first'][0], 16)
        self.assertEqual(d['damage'][0], 0)
        self.assertAlmostEqual(d['personal'][0], 4*3*1.35)
        miss = duel(f, u, np.array([0]), accuracy=0)
        self.assertEqual(miss['personal'][0], 0)
        self.assertEqual(miss['gold_loss'][0], d['gold_loss'][0])
        melee = duel(f, u, np.array([0]), radius=0)
        self.assertEqual(melee['caught'][0], 0)

    def test_enemy_bow_can_shoot_first(self):
        f = draw(777, 1, X)
        f.battle.allied[:] = [84, 64]
        f.battle.duration[:] = 20
        f.battle.delay[:] = 0
        f.battle.defence[:] = 0
        u = (np.array([P]), np.array([5]))
        d = duel(f, u, np.array([0]), accuracy=100)
        self.assertEqual(d['first'][0], 17)
        self.assertGreater(d['damage'][0], 0)
        self.assertEqual(d['personal'][0], -d['damage'][0])
        np.testing.assert_array_equal(d['team'], d['personal']+d['ally'])
