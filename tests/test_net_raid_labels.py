"""Offline checks for multi-outcome labels, ordering and leakage barriers."""
import unittest

import numpy as np

from tools import net_raid as scenes
from training import net_raid as r


def dataset():
    rows = []
    for k in range(scenes.SPLITS['valid']):
        for c in scenes.design()['valid', k]:
            focus = dict(dealt=50, loss=130, villagers=1, lost=1)
            burst = dict(dealt=5, loss=15, villagers=0, lost=0)
            withdraw = dict(dealt=0, loss=10, villagers=0, lost=0)
            samples = [dict(focus=focus, burst=burst, withdraw=withdraw)] * 6
            rows.append(dict(x=scenes.vector(c), samples=samples))
    return r.raid_serialize(rows)


class RaidLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = dataset()
        cls.panel = r.raid_decode(cls.raw, 'valid')

    def test_constraints_and_control_order(self):
        d = self.panel
        np.testing.assert_allclose(r.raid_labels(d)[0], [-.35, 0, 1., 0.])
        c = r.raid_controls(d)
        self.assertEqual(r.raid_rank(c['focus'], d), (0., 80., 1.))
        self.assertEqual(r.raid_rank(c['withdraw'], d), (.84, 10., 0.))
        self.assertEqual(set(c['range']), {0, 2})
        x = np.array([[9, 9, 9, 40], [7, 10, 0, 1], [15, 15, 3, 7], [2, 0, 0, 0]])
        self.assertEqual(r.raid_argmax(x).tolist(), [2, 1, 1, 0])

    def test_linear_combination(self):
        rng = np.random.default_rng(7)
        state = [rng.standard_normal(s) for s in ((32, 12), (32,), (4, 32), (4,))]
        x = self.panel['x'][:40]
        w0, b0, v0, c0 = state
        raw = np.maximum(0, x@w0.T+b0)@v0.T+c0
        for price in r.RAID_MULTIPLIERS:
            w, b, v, c = r.raid_fold(state, price)
            merged = np.maximum(0, x@w.T+b)@v.T+c
            np.testing.assert_allclose(merged[:, :2], raw[:, :2] + price / 200 * raw[:, 2:])
            np.testing.assert_array_equal(merged[:, 2:], 0)

    def test_invalid_panels(self):
        size = r.RAID_ROW.size
        for bad in (self.raw[:-1], self.raw[:size] + self.raw[:-size],
                    b'\xff' + self.raw[1:], b'\x01' * 12 + self.raw[12:]):
            with self.assertRaises(ValueError):
                r.raid_decode(bad, 'valid')
        with self.assertRaises(ValueError):
            r.raid_decode(self.raw, 'train')
        with self.assertRaises(ValueError):
            r.raid_serialize([{'samples': []}])
