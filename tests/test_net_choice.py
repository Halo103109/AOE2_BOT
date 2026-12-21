import unittest
from unittest.mock import patch

try:
    import numpy as np
    from training import net_choice as study
    from tools import net_decode
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    np = None


@unittest.skipUnless(np is not None, 'NumPy training tools required')
class Data(unittest.TestCase):
    def test_cell_roundtrip_and_hidden_labels(self):
        rows = [dict(case=dict(own=[12, 1], known=[4, 3, 0, 5], actual=[0, 2, 0, 3], noisy=True),
                     paired=-12.34567)]
        def parent(x):
            self.assertEqual(x, [0, 0, 12, 1, 0, 0, 4, 3, 0, 0, 0, 0])
            return [0, 0, 1, 2]
        raw = study.compact(rows, parent)
        self.assertEqual(len(raw), 12)
        with patch.dict(study.NAMES, train=1):
            z = study.expand(raw, 'train')
            self.assertTrue(z['gate'].all() and z['noisy'].all())
            self.assertTrue((z['targets'][:, 0] == -12.34567).all())
            self.assertEqual(z['x'][0, :6].tolist(), [12, 1, 4, 3, 0, 5])
            self.assertEqual(study.digest({'train': z}),
                             study.digest({'train': study.expand(raw, 'train')}))
        with self.assertRaises(ValueError):
            study.expand(raw, 'test')

    def test_policy_score_and_gate(self):
        rng = np.random.default_rng(321)
        x = rng.integers(0, 16, (256, 12), dtype=np.uint8)
        model = dict(w1=rng.integers(-127, 128, (32, 12)).tolist(), b1=[32] * 32,
                     w2=rng.integers(-127, 128, (4, 32)).tolist(), b2=[1, 7, -7, 3])
        reference = [net_decode.score(model, row) for row in x.tolist()]
        np.testing.assert_array_equal(study.score_policy(model, x), reference)
        gate = rng.random(len(x)) > .5
        y = study.decisions(model, {'x': x, 'gate': gate})
        self.assertFalse(y[~gate].any())
        self.assertEqual(y.tolist(), [enabled and r[3] > r[2]
                                     for r, enabled in zip(reference, gate.tolist())])
