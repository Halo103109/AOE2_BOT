import json
import unittest

import numpy as np

from training.campaign import Campaign, NAMES, WAIT
from training.production import ACTIONS, LABELS, actor, encode, facts, from_file, pick, quantize, warm_start
from training.production_eval import DATA, SEEDS, stratified


class ProductionTests(unittest.TestCase):
    def test_export_is_unselected_mean(self):
        spec = json.loads((DATA/'actors.json').read_text())
        self.assertEqual(tuple(spec['seeds']), SEEDS)
        mean = np.array(spec['weights']).mean(axis=0)
        np.testing.assert_allclose(mean, from_file(DATA/'policy.json'), rtol=0, atol=1e-14)
        self.assertEqual(mean.shape, (len(LABELS), len(ACTIONS)))
        self.assertEqual(len(set(LABELS)), len(LABELS))
        self.assertEqual(len(ACTIONS), len(NAMES)+1)

    def test_production_visibility(self):
        env = Campaign(1, 222)
        env.last_seen.fill(0)
        a = facts(env)[0].copy()
        env.hp[1] = 999
        env.stock[1] = 999
        env.turn += 3
        env.flow[:] = 0
        np.testing.assert_array_equal(facts(env)[0], a)
        self.assertFalse(any(encode(a[None])[0][i] for i, k in enumerate(LABELS) if k.startswith('seen_')))

    def test_legal_mask_before_choice(self):
        env = Campaign(3, 42)
        x = facts(env)
        w = warm_start()
        for action in range(WAIT+1):
            mask = np.zeros_like(env.legal())
            mask[:, action] = True
            self.assertTrue((pick(x, mask, w) == action).all())
        with self.assertRaises(ValueError):
            quantize(w*1e10)

    def test_effect_and_reserve(self):
        result = stratified([np.array([0., 1.]), np.array([-1., 0.])])
        self.assertEqual(result['delta_pp'], 0)
        report = json.loads((DATA/'reserve-report.json').read_text())
        self.assertIn('duel', report['by_layout'])
        self.assertEqual(len(report['primary']['by_seed_pp']), len(SEEDS))
        self.assertEqual(report['passed'], report['primary']['ci95_pp'][0] > 0
                         and report['by_layout']['duel']['ci95_pp'][0] >= -2)

    def test_integer_actor_rollout(self):
        act = actor(quantize(from_file(DATA/'policy.json')))
        env = Campaign(16, 236, teams=(1, 2, 1, 3))
        for _ in range(24):
            env.step(act(env))
