import copy
import json
import unittest

import numpy as np

from tools.net_rank_job import ROOT, notebook, cells
from training.net_rank import _keys, fingerprint, sets
from training.net_wide import study, allow_wide, select_wide
from training.net_data import scenarios


class WideStudy(unittest.TestCase):
    def test_data(self):
        raw = (ROOT / 'experiments/lines-v1/kernel.json').read_bytes()
        prior = sets(raw)
        rows = study(raw)
        self.assertEqual(fingerprint(rows),
                         '8e14be248f347fd11696d9e0139204e349268591822645b495b483263f75e412')
        self.assertEqual(list(map(lambda p: len(p[0]), rows.values())),
                         [98304, 16384, 16384, 8192, 8192, 9])
        archive = np.unique(_keys(np.vstack([scenarios()] + [x for x, _ in prior.values()])))
        x, y = rows['train']
        self.assertTrue(np.array_equal(x[:81920], prior['train'][0]))
        self.assertTrue((abs(y[81920:, 2] - y[81920:, 3]) <= 800).all())
        new = _keys(np.vstack((x[81920:], rows['valid'][0], rows['test'][0])))
        self.assertEqual(len(new), len(np.unique(new)))
        self.assertFalse(np.isin(new, archive).any())

    def test_validate_before_selecting(self):
        row = dict(objective=5, subsets=6, full=5, range_pair=3, exact=10)
        great = dict(row, objective=3, range_pair=4)
        self.assertLess(select_wide(row, row, 200, 1), select_wide(great, row, 100, 0))
        self.assertLess(select_wide(row, row, 200, 1), select_wide(row, row, 400, 0))
        old = {key: row for key in ('test', 'old_test', 'prior_test')}
        new = dict(old, test=dict(row, objective=4, subsets=5))
        self.assertTrue(allow_wide(old, new))
        for source, field, delta in [('test', 'range_pair', .01), ('test', 'full', .01),
                                     ('prior_test', 'objective', 1.01), ('old_test', 'range_pair', 1.01),
                                     ('old_test', 'full', 1.01)]:
            copy_new = copy.deepcopy(new)
            copy_new[source][field] += delta
            self.assertFalse(allow_wide(old, copy_new))

    def test_standalone(self):
        self.assertEqual(notebook(version='066'),
                         json.loads((ROOT / 'training/net_066.ipynb').read_bytes()))
        parts = cells(version='066')
        for src in parts:
            compile(src, '<notebook>', 'exec')
        self.assertIn('prepare_wide', parts[1])
        self.assertIn('fit_wide', parts[3])
        with self.assertRaises(ValueError):
            cells(b'junk', version='066')
        with self.assertRaises(ValueError):
            cells(version='other')
