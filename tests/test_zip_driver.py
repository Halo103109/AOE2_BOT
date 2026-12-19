from types import SimpleNamespace
import unittest

import numpy as np

from tools.generals import ALARM, RECALLED
from tools.package_sentry import generate
from tools.per_program import MODE
from tools.per_vm import Reader
from tools.roster import PLAY
from training.lines import IDLE
from training.lines_stress import TRAINED
from training.sentry import DEFENSE, play
from training.waves import Waves
from training.waves_eval import moves
from training.zip_battle import configurations, defense_table, leader
from training.zip_driver import NativeSeat


class ZipDriver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader(generate(PLAY[-1]))

    def test_previous_enemy_not_disclosed_under_another_name(self):
        n = 12
        game = Waves(n, 45, teams=(0, 1, 0), defender=1, mode='relay')
        seat = NativeSeat(self.reader, 15)
        seat.start(17, game, game.focus)
        rows = np.arange(n)
        for i, foe in enumerate((0, 2)):
            incoming = np.zeros((3, n), bool)
            incoming[foe, 1:] = True
            contact = SimpleNamespace(turn=(i+1)*4, contacts=np.full(3*n, foe),
                                      last_seen=np.full((3*n, IDLE), i+4))
            seat.observe(contact, incoming)
            self.assertEqual(seat.threat[0], -1)
            np.testing.assert_equal(seat.threat[1:], seat.slot[1:, foe])
            np.testing.assert_equal(seat.seen[rows, seat.slot[:, foe]], i+4)
            np.testing.assert_equal(seat.seen[rows, seat.slot[:, 2-foe]], 0)
            np.testing.assert_equal(seat.seen[rows, seat.slot[:, 1]], 0)
        self.assertTrue((seat.slot > 0).all() and (seat.slot <= 8).all())
        self.assertTrue(all(len(set(v)) == 3 for v in seat.slot))

    def test_elapsed_seconds_only_and_never_double_issue(self):
        n = 20
        game = Waves(n, 46, teams=(1, 0, 0), defender=0, group='normal')
        seat = NativeSeat(self.reader, 15)
        seat.start(20, game, game.focus)
        self.assertRaises(ValueError, seat.production, game, np.zeros((2, n), bool), None, None)
        for turn in range(2):
            history = np.zeros((15 if turn else 1, n), bool)
            if turn:
                history[4] = True
            enabled = history.any(axis=0)
            suggested = moves(game, 'trained', TRAINED, game.focus, enabled)
            action = seat.production(game, history, enabled, suggested[game.focus])
            np.testing.assert_equal(action, suggested[game.focus])
            np.testing.assert_equal(seat.vm.goals[ALARM], 0)
            np.testing.assert_equal(seat.vm.goals[MODE], turn*2)
            np.testing.assert_equal(seat.vm.goals[RECALLED], turn)
            game.step(suggested)
        self.assertEqual(seat.scans, 16*n)
        self.assertEqual(seat.sampled, 2*n)
        self.assertEqual(seat.recalled, n)
        self.assertRaises(ValueError, seat.summary)

    def test_grid_rotates_actors_and_uses_paired_pressure_test(self):
        plans = list(configurations())
        self.assertEqual(len(plans), 24)
        self.assertEqual(sum(c['n'] for c in plans if 'mode' in c), 10240)
        self.assertEqual(set(leader(i, j) for i in range(20) for j in range(3)), set(range(7)))
        self.assertEqual([leader(20, j) for j in range(3)], [leader(23, j) for j in range(3)])
        self.assertTrue(all(item['seed'] == 1732000 for item in plans[20:]))
        self.assertRaises(ValueError, defense_table, [])

    def test_only_controlled_slots_injected(self):
        options = dict(seed=827, n=9, mode='mixed', defender=2, opponent='counter', scenario='short', memory=15)

        class PassThrough:
            def start(s, seed, game, focus):
                s.n, s.turn, s.waves = game.n, 0, 0
                np.testing.assert_equal(focus, 2*game.n+np.arange(game.n))

            def production(s, game, history, alarm, proposed):
                self.assertEqual(s.turn, game.turn)
                self.assertEqual(history.shape, (15 if s.turn else 1, s.n))
                np.testing.assert_equal(history.any(axis=0), alarm)
                s.turn += 1
                return proposed

            def observe(s, game, participating):
                self.assertEqual(participating.shape, (3, s.n))
                self.assertFalse(participating[2].any())
                s.waves += 1

        stub = PassThrough()
        vanilla = play(**options)
        np.testing.assert_equal(vanilla, play(**options, controller=stub))
        self.assertEqual((stub.turn, stub.waves), (24, 5))
        self.assertEqual(vanilla.shape, (options['n'], len(DEFENSE)))
