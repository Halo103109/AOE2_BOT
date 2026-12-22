"""Unit tests for tools.net_reward_ci (synthetic rows only)."""

from __future__ import annotations

import copy
import random
import unittest

from tools.net_reward_ci import _quantile, intervals


def _row(group="g0", family="open", reference=10.0, controls=None, **extra):
    controls = {"rule": 8.0} if controls is None else controls
    return {
        "group": group, "family": family, "reference": reference, "controls": controls, **extra,
    }


def _varied():
    """Two families with uneven sizes; ``shifted`` trails ``rule`` by exactly 4."""
    return [
        _row(f"g{idx}", "open" if idx < 5 else "walled", float(ref),
             {"shifted": rule - 4.0, "rule": float(rule)})
        for idx, (ref, rule) in enumerate(
            [(9, 1), (3, 5), (7, 7), (2, 8), (6, 4), (30, 10), (12, 20), (25, 24)])
    ]


class NetRewardCiTests(unittest.TestCase):
    def test_constant_delta_has_fixed_direction(self):
        rows = [
            _row(f"g{idx}", reference=idx, controls={"worse": idx - 2, "better": idx + 3})
            for idx in range(6)
        ]
        self.assertEqual(intervals(rows, draws=50), {
            "better": {"mean": -3.0, "ci95": [-3.0, -3.0]},
            "worse": {"mean": 2.0, "ci95": [2.0, 2.0]},
        })

    def test_strata_keep_original_sizes_and_weights(self):
        # Constant within each family: only cross-family resampling could vary.
        rows = [_row("a", "walled", 18.0)] + [_row(f"b{i}", "open", 8.0) for i in range(3)]
        self.assertEqual(
            intervals(rows, draws=200), {"rule": {"mean": 2.5, "ci95": [2.5, 2.5]}})

    def test_matches_independent_resampling(self):
        rows, draws = _varied(), 41
        deltas = [row["reference"] - row["controls"]["rule"] for row in rows]
        rng, means = random.Random(7), []
        for _ in range(draws):
            picked = rng.choices(deltas[:5], k=5) + rng.choices(deltas[5:], k=3)
            means.append(sum(picked) / 8)
        means.sort()
        # Positions are 40 * .025 = 1 and 40 * .975 = 39.
        result = intervals(rows, draws=draws, seed=7)["rule"]
        self.assertEqual(result["mean"], sum(deltas) / 8)
        self.assertAlmostEqual(result["ci95"][0], means[1])
        self.assertAlmostEqual(result["ci95"][1], means[39])
        self.assertLess(*result["ci95"])

    def test_controls_share_each_sample(self):
        result = intervals(_varied(), draws=300)
        self.assertAlmostEqual(result["shifted"]["mean"], result["rule"]["mean"] + 4)
        for shifted, rule in zip(result["shifted"]["ci95"], result["rule"]["ci95"]):
            self.assertAlmostEqual(shifted, rule + 4)

    def test_quantile_interpolates_linearly(self):
        self.assertAlmostEqual(_quantile([0.0, 10.0, 30.0], 0.025), 0.5)
        self.assertAlmostEqual(_quantile([0.0, 10.0, 30.0], 0.975), 29.0)
        self.assertEqual(_quantile([4.0], 0.975), 4.0)

    def test_reproducible_order_independent_and_pure(self):
        rows = _varied()
        before = copy.deepcopy(rows)
        state = random.getstate()
        expected = intervals(rows, draws=100)
        self.assertEqual(rows, before)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(intervals(rows, draws=100, seed=76), expected)
        self.assertNotEqual(intervals(rows, draws=100, seed=77), expected)
        reordered = [
            {**row, "controls": dict(reversed(row["controls"].items())), "note": None}
            for row in reversed(rows)
        ]
        self.assertEqual(intervals(reordered, draws=100), expected)

    def test_rejects_duplicate_group_even_across_families(self):
        for family in ("open", "walled"):
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "duplicated"):
                intervals([_row("same"), _row("same", family)], draws=1)

    def test_rejects_bad_control_keys(self):
        for bad in ({}, [], {"other": 1.0}, {"rule": 1.0, "extra": 2.0}, {"": 1.0}, {1: 1.0}):
            with self.subTest(controls=bad), self.assertRaises(ValueError):
                intervals([_row("a"), _row("b", controls=bad)], draws=1)
            if bad != {"other": 1.0} and bad != {"rule": 1.0, "extra": 2.0}:
                with self.subTest(first=bad), self.assertRaises(ValueError):
                    intervals([_row(controls=bad)], draws=1)

    def test_rejects_nonfinite_bool_and_overflow(self):
        for bad in (True, float("nan"), float("inf"), float("-inf"), 10**400, "1", None):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    intervals([_row(reference=bad)], draws=1)
                with self.assertRaises(ValueError):
                    intervals([_row(controls={"rule": bad})], draws=1)
        with self.assertRaises(ValueError):
            intervals([_row(reference=1e308, controls={"rule": -1e308})], draws=1)
        huge = [_row(name, reference=1e308, controls={"rule": 0}) for name in "ab"]
        with self.assertRaises(ValueError):
            intervals(huge, draws=1)

    def test_rejects_bad_rows_and_options(self):
        for bad in (None, [], (_row(),), [None]):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                intervals(bad)
        for field in ("group", "family", "reference", "controls"):
            row = _row()
            del row[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                intervals([row])
        for field in ("group", "family"):
            for bad in ("", " ", None, 1):
                with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                    intervals([_row(**{field: bad})])
        for bad in (0, -1, True, 2.0, None):
            with self.subTest(draws=bad), self.assertRaises(ValueError):
                intervals([_row()], draws=bad)
        for bad in (None, True, 1.5):
            with self.subTest(seed=bad), self.assertRaises(ValueError):
                intervals([_row()], draws=1, seed=bad)


if __name__ == "__main__":
    unittest.main()
