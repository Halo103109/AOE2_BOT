import itertools
import json
import unittest

import numpy as np

from training import net_data as orig, net_rank as rank
from tools.net_rank_job import ROOT, cells, notebook, status
from tempfile import TemporaryDirectory
from pathlib import Path


class Ranking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = (ROOT / 'experiments/lines-v1/kernel.json').read_bytes()
        cls.sets = rank.sets(raw)

    def test_splits(self):
        d = self.sets
        self.assertEqual(rank.fingerprint(d),
                         '23c27ce6f7c89d8ca3316e1d6765b1501e12e1c2a0449183a4707f2bc22a0f2f')
        original = orig.scenarios()
        self.assertTrue(np.array_equal(d['train'][0][:65536], original[:65536]))
        self.assertTrue(np.array_equal(d['old_test'][0], original[-8192:]))
        all_x = np.vstack([original[65536:-8192]] + [x for x, _ in d.values()])
        self.assertEqual(len(np.unique(all_x, axis=0)), len(all_x))
        self.assertTrue((all_x[:, 4:8].sum(axis=1) > 0).all())
        self.assertFalse(all_x[all_x[:, -1] == 0][:, [0, 4, 8, 9, 10]].any())
        self.assertEqual(all_x.max(), 15)

    def test_masks_on_known_scores(self):
        x = np.zeros((2, 12), dtype=np.uint8)
        x[1, 11] = 8
        scores = np.array([[20, 30, 10, 0], [-1, 7, 1, 3]])
        y = np.array([[40, 25, 10, 20], [60, 15, 9, 11]])
        q = rank.quality(scores, x, y)
        expected = []
        for legal, a, v in zip(((1, 2, 3), (0, 1, 2, 3)), scores, y):
            gaps = []
            for n in range(2, 5):
                for ids in itertools.combinations(legal, n):
                    gaps.append(max(v[i] for i in ids) - v[max(ids, key=lambda i: a[i])])
            expected.append(sum(gaps) / len(gaps))
        self.assertAlmostEqual(q['subsets'], sum(expected) / 2, places=5)
        self.assertEqual((q['range_pair'], q['full']), (5., 22.5))
        self.assertEqual(rank.quality(y, x, y)['objective'], 0.)

    def test_guards(self):
        before = dict(test=dict(objective=4., subsets=4., range_pair=4.), old_test=dict(full=1.))
        ok = dict(test=dict(objective=3., subsets=3., range_pair=4.), old_test=dict(full=2.))
        self.assertTrue(rank.promote(before, ok))
        for key in ok['test']:
            self.assertFalse(rank.promote(before, dict(ok, test=dict(ok['test'], **{key: 5.}))))
        self.assertFalse(rank.promote(before, dict(ok, old_test={'full': 2.01})))

    def test_missing_and_unverified_run(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(status(base)['phase'], 'incomplete')
            (base / 'summary.json').write_bytes(b'placeholder')
            self.assertEqual(status(base / 'summary.json')['phase'], 'unverified')

    def test_notebook_and_parent(self):
        self.assertEqual(notebook(), json.loads((ROOT / 'training/net_065.ipynb').read_bytes()))
        for src in cells():
            compile(src, 'colab', 'exec')
        with self.assertRaises(ValueError):
            cells(b'wrong')
