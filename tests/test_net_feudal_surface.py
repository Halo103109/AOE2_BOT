"""Check the exhaustive Feudal audit on small built models, without weights or numpy."""
import importlib.util
import itertools
import json
import random
import sys
import unittest
from unittest import mock

from tools import net_decode, net_feudal_surface as f

CELLS = 13440  # 60 own (bow, skirm) pairs * 16 foe bows * 14 foe skirms


def build(rows, b1, skirm, archer, bias=0):
    """Build a model from sparse {input: weight} rows and the two compared outputs."""
    zero = [0] * len(rows)
    return {'w1': [[row.get(i, 0) for i in range(12)] for row in rows], 'b1': b1,
            'w2': [zero, zero, archer, skirm], 'b2': [0, 0, 0, bias]}


def mixed(seed=35, hidden=3):
    rng = random.Random(seed)
    return {'w1': [[rng.randint(-20, 20) for _ in range(12)] for _ in range(hidden)],
            'b1': [rng.randint(-60, 60) for _ in range(hidden)],
            'w2': [[rng.randint(-9, 9) for _ in range(hidden)] for _ in range(4)],
            'b2': [rng.randint(-60, 60) for _ in range(4)]}


def no_numpy():
    return mock.patch.dict(sys.modules, {'numpy': None})


class SurfaceTrial(unittest.TestCase):
    def setUp(self):
        patch = no_numpy()
        patch.start()
        self.addCleanup(patch.stop)

    def test_grid_matches_the_written_guard(self):
        n = range(16)
        expected = [c for c in itertools.product(n, n, n, n)
                    if c[0] >= 4 and c[0] > 2 * c[1] and c[3] >= 2]
        self.assertEqual(f.cells(), expected)
        self.assertEqual(len(expected), CELLS)
        self.assertEqual(f.vector(1, 5, (7, 3, 6, 2)), [0, 1, 7, 3, 0, 5, 6, 2, 0, 0, 0, 0])

    def test_constant_models_separate_ties_from_losses(self):
        for bias, different, ties in ((1, 0, 0), (0, CELLS, CELLS), (-1, CELLS, 0)):
            r = f.audit(build([{}], [0], [0], [0], bias), spear_max=0)
            want = {'inputs': CELLS, 'different': different, 'ties': ties}
            self.assertEqual((r['total'], r['no_spears']), (want, want))
            self.assertEqual((r['min']['diff'], r['max']['diff']), (bias, bias))
            self.assertEqual(len(r['pairs']), int(bias <= 0))

    def test_spear_pairs_and_no_spear_subset(self):
        # diff = 1 - relu(own_spear - foe_spear): ties at a lead of 1, negative beyond it.
        r = f.audit(build([{1: 1, 5: -1}], [0], [0], [1], 1), spear_max=2)
        self.assertEqual(r['total'], {'inputs': 9 * CELLS, 'different': 3 * CELLS, 'ties': 2 * CELLS})
        self.assertEqual(r['no_spears'], {'inputs': CELLS, 'different': 0, 'ties': 0})
        self.assertEqual([tuple(p.values()) for p in r['pairs']],
                         [(1, 0, CELLS, CELLS), (2, 0, CELLS, 0), (2, 1, CELLS, CELLS)])
        self.assertEqual((r['min']['diff'], r['min']['x'][1], r['min']['x'][5]), (-1, 2, 0))
        self.assertEqual((r['max']['diff'], r['cross_checked']), (1, 18))

    def test_every_point_matches_the_independent_scorer(self):
        model = mixed()
        want = {}
        for own, foe in itertools.product(range(2), repeat=2):
            for cell in f.cells():
                y = net_decode.score(model, f.vector(own, foe, cell))
                want.setdefault((own, foe), []).append(y[3] - y[2])
        everything = [d for diffs in want.values() for d in diffs]
        r = f.audit(model, spear_max=1)
        self.assertEqual(r['backend'], 'python')
        self.assertEqual(r['total'], {'inputs': len(everything), 'ties': everything.count(0),
                                      'different': sum(d <= 0 for d in everything)})
        self.assertTrue(0 < r['total']['ties'] < r['total']['different'] < len(everything))
        self.assertEqual((r['min']['diff'], r['max']['diff']), (min(everything), max(everything)))
        self.assertEqual({(p['own_spear'], p['foe_spear']): p['different'] for p in r['pairs']},
                         {k: n for k, v in want.items() if (n := sum(d <= 0 for d in v))})
        self.assertIn('not a real-game probability', json.loads(json.dumps(r))['note'])

    def test_scorer_mismatch_stops_the_audit(self):
        with mock.patch.object(f.net_decode, 'score', return_value=[0, 0, 0, 99]):
            with self.assertRaises(RuntimeError):
                f.audit(build([{}], [0], [0], [0]), spear_max=0)

    def test_bad_arguments(self):
        good = build([{}], [0], [0], [0])
        for bad in (-1, 16, True, 1.0, None):
            with self.assertRaises(ValueError):
                f.audit(good, spear_max=bad)
        for model in ({**good, 'w1': [[0] * 11]}, {**good, 'b1': [0.0]}, mixed(hidden=33)):
            with self.assertRaises(ValueError):
                f.audit(model, spear_max=0)


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'optional numpy is absent')
class NumpyTrial(unittest.TestCase):
    def test_both_backends_agree(self):
        model = mixed(hidden=32)
        fast = f.audit(model, spear_max=1)
        with no_numpy():
            slow = f.audit(model, spear_max=1)
        self.assertEqual((fast.pop('backend'), slow.pop('backend')), ('numpy', 'python'))
        self.assertEqual(fast, slow)


if __name__ == '__main__':
    unittest.main()
