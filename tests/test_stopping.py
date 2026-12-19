import unittest

import numpy as np

from training.raid_world import World, draw
from training.stopping import ARCH, D, decide, features, forward, validate


class StoppingTests(unittest.TestCase):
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
