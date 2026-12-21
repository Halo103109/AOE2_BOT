import unittest
from training.net_forecast import forecast

try:
    import numpy as np
    from training import net_budget as b
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    np = None


@unittest.skipUnless(np is not None, 'NumPy training tools required')
class Budget(unittest.TestCase):
    def test_matches_scalar_even_if_delayed(self):
        rng = np.random.default_rng(190621)
        s = rng.integers(0, [200, 125, 81], (128, 3))
        i = rng.integers(0, [330, 250, 180], (128, 3))
        s[0], i[0] = [0, 0, 0], [0, 0, 0]
        for unit in (4, 7):
            out = b.budget(s, i, unit)
            for ix, (a, v) in enumerate(zip(s.tolist(), i.tolist())):
                ref = forecast(a, v, [unit, 4, 4, 4], costs=b.COSTS, times=b.TIMES)
                self.assertEqual({k: x[ix].tolist() for k, x in out.items()}, ref)

    def test_income_and_true_roster_are_hidden(self):
        case = dict(own=[10, 1], known=[7, 9, 0, 2])
        def run(real, outcome):
            return b.features([dict(case=dict(case, actual=real), paired=outcome)], 67)
        a, z = run([6, 7, 0, 1], 17), run([0, 1, 0, 0], -1)
        self.assertEqual(a['x'].shape, (32, 12))
        self.assertTrue((a['x'] <= 15).all())
        np.testing.assert_array_equal(a['x'], z['x'])
        np.testing.assert_array_equal(a['targets'][:, 3] - z['targets'][:, 3], 18)
        self.assertTrue((a['targets'][:, 1] <= 0).all())
        self.assertTrue((a['x'][:, 5] == 2).all())

    def test_no_double_counting(self):
        tc, work = b.rollout(np.array([[500, 500, 500]]), np.zeros((1, 3), int))
        self.assertEqual((tc.item(), work.item()), (0, 9))
        with self.assertRaises(ValueError):
            b.rollout(np.array([[40, 40, 40]]), np.zeros((1, 3), int))
