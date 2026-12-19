import unittest

import numpy as np

from training.campaign import Campaign, STEPS, WAIT
from training.matches import V2, legacy, paired, run, team_points
from training.train_campaign import observe


class LayoutTest(unittest.TestCase):
    def test_information_is_stale(self):
        env = Campaign(1, 40)
        x = observe(env, remembered=True)
        env.hp[1] = [400, 0, 0, 0]
        for a, b in zip(x, observe(env, remembered=True)):
            np.testing.assert_array_equal(a[0], b[0])
        for _ in range(4):
            env.step([WAIT, WAIT])
        self.assertEqual(env.last_seen[0, 0], 4)
        x = observe(env, remembered=True)
        env.hp[1] = [0, 0, 0, 0]
        for a, b in zip(x, observe(env, remembered=True)):
            np.testing.assert_array_equal(a[0], b[0])

    def test_tie_is_split_by_team(self):
        env = Campaign(1, 30, teams=(1, 2, 1, None))
        env.score[:] = [1, 1, 1, -1]
        np.testing.assert_array_equal(team_points(env).ravel(), [.5, .5, 0])

    def test_equal_policy_no_effect(self):
        self.assertEqual(paired('two_teams', 12, 812, legacy)['delta_pp'], 0)

    def test_full_regression_trace(self):
        scores, data = run('duel', 819200, 1024, lambda e: legacy(e, V2), record=8)
        self.assertEqual(data['events'][1]['orders'], ['research pikeman', 'train crossbowman'])
        self.assertEqual(data['points'], scores[8])
        self.assertEqual(len(data['events']), STEPS)
        for i in range(STEPS-1):
            self.assertEqual(data['events'][i]['after'], data['events'][i+1]['before'])
