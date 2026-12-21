import unittest

try:
    import numpy as np
    from tools import net_choice_report as c
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    np = None


@unittest.skipUnless(np is not None, 'NumPy training tools required')
class Report(unittest.TestCase):
    def test_never_escalate_a_hold(self):
        gate = np.zeros(32, bool)
        row = dict(x=np.zeros((32, 12), int), targets=np.zeros((32, 4)), gate=gate)
        with self.assertRaises(ValueError):
            c.paired_metrics(row, ~gate)
        gate[0] = True
        with self.assertRaises(ValueError):
            c.paired_metrics(row, gate)

    def test_positive_point_estimate_with_large_uncertainty_cannot_promote(self):
        x = np.full((64, 12), 10)
        x[:, 4:6] = 0
        z = np.zeros((64, 4))
        z[:32, 3], z[32:, 3] = -3, 2
        gate = np.ones(64, bool)
        row = dict(x=x, targets=z, gate=gate, noisy=~gate)
        out = c.paired_metrics(row, ~gate)
        self.assertGreater(out['paired']['mean'], 0)
        self.assertFalse(out['checks']['positive_gain'])
        self.assertFalse(out['promote'])
        z[:, 3] = -3
        self.assertTrue(c.paired_metrics(row, ~gate)['promote'])

    def test_public_receipt(self):
        import json
        receipt = json.loads(c.PUBLIC.read_bytes())
        self.assertEqual(receipt['files']['model.json'], c.MODEL)
        self.assertFalse(receipt['test']['promote'])
        self.assertEqual(receipt['test']['paired']['groups'], 512)
        self.assertEqual(receipt['test']['versus_old']['change']['count'], 215)
        self.assertEqual(sum(s['rosters'] for s in receipt['data'].values()), 2432)
        self.assertEqual(receipt['selected'], min(receipt['candidates'], key=lambda e: e['key']))
        if (c.DATA / 'sources.json').is_file():
            self.assertEqual(c.receipt(c.DATA), receipt)
