import json
import unittest

import numpy as np

from training.lines import IDLE, Lines
from training.lines_stress import MODES, OUT, play, pressure


class LongStudyTests(unittest.TestCase):
    def test_adversaries_do_not_wait_without_need(self):
        env = Lines(96, 7763, group='train')
        for t in range(24):
            mask = env.legal()
            for mode in (True, False):
                orders = pressure(env.observed(mask), mask, mode)
                np.testing.assert_array_equal(orders == IDLE, ~mask[:, :IDLE].any(axis=1))
                self.assertTrue(mask[np.arange(env.size), orders].all())
            env.step(orders)

    def test_prolonged_trajectory_is_one_game(self):
        trace = []
        report = play('duel', 142, 24, 'strongest', 'trained', 'counter', trace)
        self.assertEqual(len(trace), 72)
        self.assertNotEqual(trace[0][2], trace[24][2])
        self.assertTrue(np.all(np.array(report['18'][1]['recruits']) >= report['6'][1]['recruits']))

    def test_routing_uses_long_result(self):
        results = json.loads(OUT.read_text())
        self.assertEqual(results['n'], 1024)
        for key in MODES:
            r = results['layouts'][key]
            short, long = (r['strongest'][t]['comparisons'] for t in ('6', '18'))
            self.assertEqual(r['passed'], key != 'outnumbered'
                             and all(long[k]['ci95_pp'][0] > 0 for k in ('warm', 'counter'))
                             and min(c['v3']['ci95_pp'][0] for c in (short, long)) >= -2)
        self.assertEqual([k for k, x in results['layouts'].items() if x['passed']], ['duel', 'two_teams'])
