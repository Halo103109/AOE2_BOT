import unittest

import numpy as np

from tools.per_vm import Reader
from training.order_eval import collect, interfere
from training.order_tree import choose, compile_per, first, fit, leaves, table, verify
from training.raid_world import draw


class LocalTreeTests(unittest.TestCase):
    def test_cost_sensitive_split_matches_emitted_text(self):
        x = first(draw(64, 17))
        y = np.zeros((64, 10))
        y[:, 1] = 1
        y[x[:, 9] > 3, 2] = 10
        tree = fit(x, y, 'local', depth=2, min_leaf=4)
        result = verify(Reader(compile_per(tree)), tree, x)
        np.testing.assert_equal(result, np.where(x[:, 9] > 3, 2, 1))
        self.assertLessEqual(len(list(leaves(tree))), 4)
        with self.assertRaises(ValueError):
            fit(x, y[:-1], 'local')
        x[:, 8] = 2
        with self.assertRaises(ValueError):
            table(x)

    def test_local_model_invariant_to_private_information(self):
        x = first(draw(90, 1001))
        y = np.random.default_rng(55).normal(size=(len(x), 10))
        tree = fit(x, y, 'local', min_leaf=2)
        changed = x.copy()
        changed[:, [0, 1, 2, 3, 4, 5, 6, 7, 10, 12, 15, 17, 18]] = 0
        np.testing.assert_array_equal(choose(tree, x), choose(tree, changed))
        noisy = interfere(x, 551)
        np.testing.assert_array_equal(noisy[x[:, 11] == 0, 11], 0)
        np.testing.assert_array_equal(noisy[:, 9], x[:, 9])

    def test_flat_scores_and_shifted_opponent(self):
        scene = draw(14, 190)
        normal, x = collect(scene, False)
        shifted, alt = collect(scene, True)
        np.testing.assert_array_equal(x, alt)
        self.assertTrue((normal['utility'] != shifted['utility']).any())
        tree = fit(x, np.zeros((len(x), 10)), 'local')
        self.assertEqual(list(leaves(tree)), [((), 0)])
        np.testing.assert_array_equal(verify(Reader(compile_per(tree)), tree, x), 0)


if __name__ == '__main__':
    unittest.main()
