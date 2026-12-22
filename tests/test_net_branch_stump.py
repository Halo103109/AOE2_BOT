"""Hand-written unit tests for tools.net_branch_stump."""

import copy
import random
import unittest
from fractions import Fraction
from statistics import mean

from tools.net_branch_stump import fit, take

NEVER, ALWAYS = {"index": 0, "cut": 0, "ge": False}, {"index": 0, "cut": 0, "ge": True}


def row(gain, group="s1", **at):
    return {"x": [at.get(f"x{i}", 0) for i in range(12)], "group": group, "gain": gain}


def rule(index, cut, ge):
    return {"index": index, "cut": cut, "ge": ge}


def brute(rows):
    """Direct restatement of the objective, scored through take()."""
    def key(r):
        value = sum(mean(take(r, i["x"]) * Fraction(i["gain"]) for i in rows if i["group"] == g)
                    for g in {i["group"] for i in rows})
        return -value, sum(take(r, i["x"]) for i in rows), r["index"], r["cut"], r["ge"]
    return min((rule(i, c, g) for i in range(12) for c in range(17) for g in (False, True)), key=key)


class BranchStumpTest(unittest.TestCase):
    def test_learns_both_directions(self):
        self.assertEqual(fit([row(2, x3=9), row(-1, x3=4)]), rule(3, 5, True))
        self.assertEqual(fit([row(-2, x11=15), row(1.5, x11=14)]), rule(11, 15, False))

    def test_groups_weigh_equally_and_untaken_rows_count_in_the_mean(self):
        self.assertEqual(fit([row(1, x0=9)] * 4 + [row(-2, "s2", x0=9)]), NEVER)  # 1 - 2 < 0
        self.assertEqual(fit([row(4, x0=2)] + [row(0)] * 3 + [row(-2, "s2", x0=2)]), NEVER)  # 4/4 - 2 < 0

    def test_constant_rules(self):
        self.assertEqual(fit([row(-1, x0=3), row(-2, x0=8)]), NEVER)
        self.assertEqual(fit([row(1, x0=3), row(2, x0=8)]), ALWAYS)
        for value in (0, 15):
            got = [take(rule(5, c, g), [value] * 12) for c in (0, 16) for g in (True, False)]
            self.assertEqual(got, [True, False, False, True])

    def test_ties_prefer_fewer_changes_then_index_and_cut(self):
        self.assertEqual(fit([row(0, x0=5)]), NEVER)
        self.assertEqual(fit([row(1, x0=3), row(0, x0=8)]), rule(0, 4, False))  # not ALWAYS
        self.assertEqual(fit([row(1, x2=8, x7=8), row(-1, x2=3, x7=3)]), rule(2, 4, True))

    def test_exact_sums_survive_cancellation_and_division(self):
        self.assertEqual(fit([row(g, x0=9) for g in (1e16, 1.0, -1e16)]), ALWAYS)
        for n in range(1, 30):  # n copies of 0.1 average to exactly 0.1
            self.assertEqual(fit([row(0.1)] * n + [row(-0.1, "s2")]), NEVER)
        self.assertEqual(fit([row(1e308), row(1e308), row(10**400)]), ALWAYS)

    def test_matches_brute_force_in_any_order_without_touching_input(self):
        rng = random.Random(37)
        for _ in range(12):
            rows = [{"x": [rng.choice((0, 3, 8, 15)) for _ in range(12)], "group": rng.choice("aab"),
                     "gain": rng.choice((-1, -0.1, 0, 0.1, 0.3, 1)), "won": None} for _ in range(9)]
            before, want = copy.deepcopy(rows), brute(rows)
            self.assertEqual(fit(rows), want)
            self.assertEqual(rows, before)
            self.assertEqual(fit(rng.sample(rows, len(rows))), want)

    def test_rejects_bad_input(self):
        good = row(1)
        xs = [None, (0,) * 12, [0] * 11, [0] * 13, [0] * 11 + [16], [-1] + [0] * 11, [True] * 12, [1.0] * 12]
        bad = [{**good, "x": x} for x in xs] + [{**good, "group": g} for g in ("", None, 7)]
        bad += [{**good, "gain": g} for g in (float("nan"), float("inf"), True, "1", None)]
        bad += [{k: v for k, v in good.items() if k != drop} for drop in good] + [None, []]
        for rows in [[], (), None, {}] + [[good, item] for item in bad]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                fit(rows)
        rules = [None, {}, {**ALWAYS, "z": 1}, rule(12, 0, True), rule(-1, 0, True), rule(True, 0, True),
                 rule(0, 17, True), rule(0, -1, True), rule(0, 1.0, True), rule(0, 0, 1)]
        for r, x in [(r, [0] * 12) for r in rules] + [(ALWAYS, x) for x in xs]:
            with self.subTest(rule=r, x=x), self.assertRaises(ValueError):
                take(r, x)
