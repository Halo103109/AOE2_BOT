"""Unit tests for tools.net_reward_stump (synthetic rows only)."""

import copy
import json
import random
import unittest
from fractions import Fraction

from tools.net_reward_stump import choose, fit


def row(x, values, **extra):
    return {"split": "train", "x": x, "values": values, **extra}


def model(dims, actions, index, cut, left, right):
    return {"dims": dims, "actions": actions, "index": index, "cut": cut, "left": left, "right": right}


def brute(rows):
    """Enumerate every constant and every (index, cut, left, right), scored through choose()."""
    dims, actions = len(rows[0]["x"]), len(rows[0]["values"])
    candidates = [model(dims, actions, None, None, a, a) for a in range(actions)]
    for j in range(dims):
        for cut in sorted({r["x"][j] for r in rows})[1:]:  # the smallest value leaves left empty
            candidates += [model(dims, actions, j, cut, a, b)
                           for a in range(actions) for b in range(actions)]
    # max() keeps the first of equal candidates, which are listed in tie-break order.
    return max(candidates, key=lambda m: sum(Fraction(r["values"][choose(m, r["x"])]) for r in rows))


class NetRewardStumpTest(unittest.TestCase):
    def test_learns_a_split_and_sends_the_cut_value_right(self):
        rows = [row([7, 1], [3, 0, 0]), row([7, 2.5], [0, 0, 4]), row([7, 9], [0, 1, 4])]
        got = fit(rows)
        self.assertEqual(got, model(2, 3, 1, 2.5, 0, 2))
        self.assertEqual([choose(got, [0, v]) for v in (-5, 2.4, 2.5, 99)], [0, 0, 2, 2])
        self.assertEqual(json.loads(json.dumps(got)), got)

    def test_equal_feature_values_are_never_separated(self):
        rows = [row([5], [9, 0]), row([5], [0, 8]), row([5.0], [0, 2])]
        self.assertEqual(fit(rows), model(1, 2, None, None, 1, 1))
        rows += [row([6], [3, 0])]
        self.assertEqual(fit(rows), model(1, 2, 0, 6, 1, 0))

    def test_ties_prefer_constant_then_index_cut_and_action(self):
        self.assertEqual(fit([row([1], [2, 2, 1])]), model(1, 3, None, None, 0, 0))
        self.assertEqual(fit([row([1], [1, 1]), row([2], [0, 1])]), model(1, 2, None, None, 1, 1))
        twins = [row([3, 3], [1, 0]), row([4, 4], [0, 1])]
        self.assertEqual(fit(twins), model(2, 2, 0, 4, 0, 1))
        cuts = [row([1], [1, 0]), row([2], [0, 0]), row([3], [0, 1])]
        self.assertEqual(fit(cuts), model(1, 2, 0, 2, 0, 1))
        sides = [row([1], [1, 1, 0]), row([2], [-9, -9, 1])]
        self.assertEqual(fit(sides), model(1, 3, 0, 2, 0, 2))

    def test_sums_are_exact_and_equal_cuts_serialize_alike(self):
        rows = [row([0], [v, 0.5]) for v in (1e16, 1.0, -1e16)]  # 1.0 < 1.5, floats may say 0.0
        self.assertEqual(fit(rows), model(1, 2, None, None, 1, 1))
        rows = [row([0], [v, 0]) for v in (1e16, 1.0, -1e16)]
        self.assertEqual(fit(rows), model(1, 2, None, None, 0, 0))
        for same in ((2, 2.0), (0.0, -0.0)):
            rows = [row([-1], [1, 0])] + [row([v], [0, 1]) for v in same]
            self.assertEqual(json.dumps(fit(rows)), json.dumps(fit(rows[::-1])))

    def test_matches_brute_force_in_any_row_order_without_touching_input(self):
        rng = random.Random(48)
        splits = 0
        for case in range(150):
            dims, actions = rng.randint(1, 3), rng.randint(2, 4)
            rows = [row([rng.choice((-1, 0, 0.5, 2, 2.0)) for _ in range(dims)],
                        [rng.choice((-1, -0.1, 0, 0.1, 0.2, 0.3, 1)) for _ in range(actions)], won=None)
                    for _ in range(rng.randint(1, 8))]
            before, got = copy.deepcopy(rows), fit(rows)
            with self.subTest(case=case):
                self.assertEqual(got, brute(rows))
                self.assertEqual(rows, before)
                shuffled = fit(rng.sample(rows, len(rows)))
                self.assertEqual(json.dumps(shuffled), json.dumps(got))
            splits += got["index"] is not None
        self.assertTrue(0 < splits < 150)  # both model kinds were exercised

    def test_fit_rejects_bad_rows(self):
        good = row([1, 2], [0, 1])
        numbers = (float("nan"), float("inf"), 10**400, True, "1", None)
        bad = [None, [], {}] + [{k: v for k, v in good.items() if k != drop} for drop in good]
        bad += [{**good, "split": s} for s in ("holdout", "test", "", None, True)]
        bad += [{**good, "x": x} for x in [None, (1, 2), [], [1], [1, 2, 3]] + [[1, n] for n in numbers]]
        bad += [{**good, "values": v}
                for v in [None, (0, 1), [], [1], [1, 2, 3]] + [[1, n] for n in numbers]]
        for rows in [None, [], (good,), good] + [[good, item] for item in bad]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                fit(rows)
        with self.assertRaises(ValueError):
            fit([row([1], [5])])

    def test_choose_rejects_bad_models_and_states(self):
        good = model(2, 3, 1, 4, 0, 2)
        changes = [("dims", 0), ("dims", True), ("actions", 1), ("actions", 3.0), ("index", 2), ("index", -1),
                   ("index", True), ("index", None), ("cut", None), ("cut", True), ("cut", float("nan")),
                   ("left", 3), ("left", -1), ("right", None), ("right", True)]
        models = [None, {}, {**good, "extra": 1}, model(2, 3, None, None, 0, 1)]
        models += [{**good, key: value} for key, value in changes]
        states = [None, (1, 2), [], [1], [1, 2, 3], [1, True], [float("inf"), 2], ["1", 2]]
        constant = model(2, 3, None, None, 1, 1)
        cases = [(m, [1, 2]) for m in models] + [(m, x) for m in (good, constant) for x in states]
        for m, x in cases:
            with self.subTest(model=m, x=x), self.assertRaises(ValueError):
                choose(m, x)
        self.assertEqual(choose(constant, [1, 2]), 1)


if __name__ == "__main__":
    unittest.main()
