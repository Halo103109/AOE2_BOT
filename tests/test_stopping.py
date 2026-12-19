import unittest

import numpy as np

from training.raid_world import World, draw
from training.stopping import ARCH, D, decide, features, forward, validate
from training.stopping_eval import ARMS, LABELS, SPLITS, scenario, select
from training.stopping_pack import checked_metrics


class StoppingTests(unittest.TestCase):
    def test_stress_perturbations_are_independent_of_chosen_delay(self):
        scene = scenario('pressure', 1, 512)
        control = draw(512, SPLITS['pressure']+1, 'open', False, 'far')
        np.testing.assert_array_equal(scene.forces[:, 1], control.forces[:, 1]+1)
        np.testing.assert_array_equal(scene.guard_eta[:, 1], np.maximum(0, control.guard_eta[:, 1]-4))
        np.testing.assert_array_equal(scene.observed[:, 3],
                                      (scene.guard_eta[:, 1] == 0) & (scene.guards[:, 1] > 0))
        self.assertEqual(set(scene.blocked-control.blocked), {0, 6})
        np.testing.assert_array_equal(scenario('pressure', 1, 512).feint, scene.feint)

    def test_selection_uses_the_registered_order(self):
        def data():
            vs = {k: {name: dict(ci95=[.1, .2]) for name in LABELS if k != name} for k in ARMS}
            return dict(vs=vs, by_terrain={'open': vs})

        report = {s: data() for s in SPLITS}
        self.assertEqual(select(report)['selected'], 'stop')
        report['pressure']['vs']['stop']['plan']['ci95'][0] = 0
        self.assertEqual(select(report)['selected'], 'plan')
        report['standard']['vs']['plan']['ten']['ci95'][0] = 0
        self.assertEqual(select(report)['selected'], 'stop')
        report['pressure']['vs']['stop']['rule']['ci95'][0] = -5.01
        self.assertEqual(select(report)['selected'], 'rule')

    def test_metrics_reject_gaps_and_switched_stage(self):
        rows = [dict(step=i, stage='teacher' if i <= 100 else 'field', plan=1., stop=.1, loss=1.1)
                for i in [1]+list(range(20, 1601, 20))]
        info = dict(last=rows[-1])
        checked_metrics(rows, info)
        with self.assertRaises(ValueError):
            checked_metrics(rows[1:], info)
        rows[5]['stage'] = 'field'
        with self.assertRaises(ValueError):
            checked_metrics(rows, info)

    def test_actions_cannot_reverse_an_earlier_exit(self):
        p = np.arange(40).reshape(4, 10)
        advantage = np.ones_like(p)
        advantage[0, 4] = -1
        advantage[1, 8] = 0
        alive = np.ones_like(p, dtype=bool)
        alive[2, 1:] = False
        fixed, stopping = decide(p, advantage, alive)
        np.testing.assert_array_equal(fixed, [9, 9, 9, 9])
        np.testing.assert_array_equal(stopping, [4, 8, 1, 9])
        advantage[0, 5:] = 999999
        self.assertEqual(decide(p, advantage, alive)[1][0], 4)

    def test_transforms_use_only_current_state(self):
        s = draw(4, 4406, 'open', False, 'near')
        w = World(s, 18)
        w.simulate(record=True)
        x = np.stack(w.records, axis=1)
        values = features(x)
        self.assertEqual(values.shape, (4, 10, D))
        x[:, 3:] *= 0
        np.testing.assert_array_equal(values[:, :3], features(x)[:, :3])

    def test_shapes_and_weight_finiteness(self):
        model = {}
        for name, dims in ARCH.items():
            for i, (a, b) in enumerate(zip(dims, dims[1:])):
                model[f'{name}.{i*2}.weight'] = np.zeros((b, a), np.float32)
                model[f'{name}.{i*2}.bias'] = np.zeros(b, np.float32)
        validate(model)
        self.assertEqual(forward(model, 'stop', np.zeros((5, 10, D))).shape, (5, 10, 1))
        model['plan.0.bias'][0] = np.nan
        with self.assertRaises(ValueError):
            validate(model)
