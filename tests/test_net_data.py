from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from training import net_data as data
from tools.net_notebook import notebook, code, status

ROOT = Path(__file__).resolve().parents[1]


class NetDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (ROOT / 'experiments/lines-v1/kernel.json').read_bytes()
        cls.receipt = json.loads((ROOT / 'experiments/teachers/ab-net-064-train.json').read_bytes())
        cls.x, cls.y = data.generate(cls.raw)

    def test_data_boundary(self):
        x, y = self.x, self.y
        self.assertEqual(x.shape, (sum(data.SIZES), 12))
        self.assertEqual(y.shape, (len(x), 4))
        self.assertEqual(len(x), len(np.unique(x, axis=0)))
        self.assertTrue((x[:, 4:8].sum(1) > 0).all())
        self.assertEqual(x.max(), 15)
        self.assertTrue(np.isin(x[:, 8:], (0, 8)).all())
        self.assertFalse(x[x[:, -1] == 0][:, [0, 4, 8, 9, 10]].any())
        self.assertEqual(data.digest(x, y), self.receipt['id'][2])
        with self.assertRaises(ValueError):
            data.load_kernel(self.raw + b'x')

    def test_exchange_and_mask(self):
        rate, _ = data.exchange(data.load_kernel(self.raw))
        np.testing.assert_allclose(rate + rate.T, 1)
        self.assertGreater(rate[1, 0], .5)
        self.assertGreater(rate[3, 2], .5)
        x = np.zeros((2, 12), dtype=int)
        x[1, -1] = 8
        y = np.array([[9000, 5000, 4000, 0]] * 2)
        result = data.report(y, x, y)
        self.assertEqual(result['model_counts'], [1, 1, 0, 0])
        self.assertEqual(result['pairs_right'], 9)
        self.assertEqual(result['regret_bp'], 0)

    def test_holdout_and_selection(self):
        x, y, result = self.x, self.y, self.receipt
        sl = slice(-data.SIZES[-1], None)
        changed = y.copy()
        changed[sl] = 0
        np.testing.assert_allclose(data.baseline(x, changed)[sl], data.baseline(x, y)[sl])
        self.assertEqual(data.report(data.baseline(x, y)[sl], x[sl], y[sl]), result['linear_test'])
        self.assertGreater(result['test']['exact'], result['linear_test']['exact'])
        self.assertLess(result['test']['regret_bp'], result['linear_test']['regret_bp'])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            obj = dict(result, history=[dict(step=i) for i in result['validation_steps']])
            (folder / 'summary.json').write_text(json.dumps(obj), encoding='utf8')
            self.assertEqual(status(folder)['phase'], 'incomplete')
            for name in ('checkpoint.pt', 'model.json'):
                (folder / name).write_bytes(b'placeholder')
            info = status(folder)
            self.assertEqual(info['phase'], 'unverified')
            self.assertEqual(info['selected'], 73)

    def test_notebook(self):
        self.assertEqual(notebook(), json.loads((ROOT / 'training/net_064.ipynb').read_bytes()))
        for cell in code():
            compile(cell, 'Colab', 'exec')
        self.assertIn(self.receipt['id'][1], code()[2])
        self.assertEqual(self.receipt['sources']['kernel_lf_sha256'],
                         sha256(self.raw.replace(b'\r\n', b'\n')).hexdigest())
