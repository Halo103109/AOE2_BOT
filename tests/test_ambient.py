import unittest

import numpy as np

from tools.per_vm import Reader
from tools.relay import render
from tools.roster import COMMANDERS
from training.ambient import EVENTS, LENGTH, PUBLIC, collect, identify, probabilities, random_scene


class PublicScenes(unittest.TestCase):
    def test_active_slots_and_no_diplomacy_in_enemy_only_group(self):
        for group in ('mixed', 'no_allies', 'duel'):
            d = random_scene(256, 523, group)
            size = d.now['player-in-game',].sum(axis=1)
            if group == 'duel':
                np.testing.assert_equal(size, 2)
            else:
                self.assertEqual(set(size), set(range(2, 9)))
            self.assertTrue(((d.context >= 0) & (d.context < PUBLIC)).all())
            if group != 'mixed':
                for k in (d.now, d.previous):
                    np.testing.assert_equal((k['stance-toward',] == 2).sum(axis=1), 1)

    def test_equal_original_duel_responses_and_finite_likelihood(self):
        data = collect([Reader(render(c)) for c in COMMANDERS], 12, 1445, 'duel')
        np.testing.assert_equal(data[0][:, 0], data[0][:, 1])
        for public in (False, True):
            model = probabilities(data, public)
            self.assertTrue((model > 0).all())
            np.testing.assert_allclose(model.sum(axis=1), 1)
            self.assertEqual(model.shape, (PUBLIC if public else 1, len(EVENTS), 6))
            self.assertEqual(identify(model, data, 82, True), identify(model, data, 82, True))

    def test_identical_actions_admit_no_identity_information(self):
        sample = np.zeros((512, 6, LENGTH), int)
        x = np.zeros((512, LENGTH), int)
        r = identify(probabilities((sample, x), False), (sample, x), 3044)
        self.assertLess(abs(r['24']['accuracy']-1/6), .03)
