"""Unit tests for tools.net_horizon_sign."""

from __future__ import annotations

import copy
from fractions import Fraction
import json
import math
import unittest

from tools.net_horizon_sign import CATEGORIES, FIELDS, summarize


def make_row(group="seed-1", early=1.0, late=1.0, **extra):
    return {"group": group, "early": early, "late": late, **extra}


class HorizonSignTest(unittest.TestCase):
    def test_all_categories_negative_negative_zeros_missing_and_extra_keys(self):
        rows = [
            make_row("s1", 3, 2.5, tick=100, note="pos-pos"),          # agree
            make_row("s1", -4, -0.5, order_id=2),                      # agree (neg-neg)
            make_row("s1", 2.0, -1),                                   # reverse
            make_row("s1", -1.5, 4),                                   # reverse
            make_row("s1", 0, 5.0),                                    # early_zero
            make_row("s1", -0.0, -3.0),                                # early_zero (-0.0)
            make_row("s1", 7, 0.0),                                    # late_zero
            make_row("s1", -2.5, -0.0),                                # late_zero (-0.0)
            make_row("s1", 0, 0),                                      # both_zero
            make_row("s1", -0.0, 0.0),                                 # both_zero
            make_row("s1", None, 4.0),                                 # missing
            make_row("s1", -3.0, None),                                # missing
            make_row("s1", None, 0),                                   # missing (beats zero)
            make_row("s1", 0.0, None),                                 # missing (beats zero)
            make_row("s1", None, None),                                # missing
        ]
        before = copy.deepcopy(rows)
        res = summarize(rows)
        self.assertEqual(rows, before)
        self.assertEqual(res, {
            "orders": 15,
            "groups": 1,
            "informative_groups": 1,
            "agree": 2,
            "reverse": 2,
            "early_zero": 2,
            "late_zero": 2,
            "both_zero": 2,
            "missing": 5,
            "agreement": 0.5,
        })
        self.assertEqual(sum(res[c] for c in CATEGORIES), res["orders"])
        self.assertEqual(json.loads(json.dumps(res, allow_nan=False)), res)

    def test_unequal_groups_uninformative_group_and_order_invariance(self):
        rows = [
            # seed-a: 4 agree (including neg-neg), 0 reverse, plus non-informative rows -> 1
            make_row("seed-a", 1, 1),
            make_row("seed-a", -2, -3),
            make_row("seed-a", 0.5, 2.0),
            make_row("seed-a", -0.25, -4),
            make_row("seed-a", None, 5),
            make_row("seed-a", 0, 0),
            # seed-b: 0 agree, 1 reverse, plus single-zero rows -> 0
            make_row("seed-b", 3, -1),
            make_row("seed-b", 0, 2),
            make_row("seed-b", -4, 0),
            # seed-c: 1 agree (neg-neg), 2 reverse -> 1/3
            make_row("seed-c", -1, -1),
            make_row("seed-c", 1, -2),
            make_row("seed-c", -2, 1),
            # seed-d: uninformative only (counted in groups, excluded from informative_groups)
            make_row("seed-d", None, None),
            make_row("seed-d", 0, 0),
            make_row("seed-d", 0, -5),
            make_row("seed-d", 5, 0),
        ]
        res = summarize(rows)
        expected_agreement = float((Fraction(1) + Fraction(0) + Fraction(1, 3)) / 3)
        self.assertEqual(res, {
            "orders": 16,
            "groups": 4,
            "informative_groups": 3,
            "agree": 5,
            "reverse": 3,
            "early_zero": 2,
            "late_zero": 2,
            "both_zero": 2,
            "missing": 2,
            "agreement": expected_agreement,
        })
        # Equal group weights (4/9), not row-weighted (5/8) or all-groups (1/3) or all-orders (5/16).
        self.assertNotAlmostEqual(res["agreement"], 5 / 8)
        self.assertNotAlmostEqual(res["agreement"], 1 / 3)
        self.assertNotAlmostEqual(res["agreement"], 5 / 16)
        self.assertEqual(summarize(list(reversed(rows))), res)
        self.assertEqual(summarize(rows[5:] + rows[:5]), res)

    def test_exact_group_mean_and_extreme_finite_magnitudes(self):
        # 1/3 and 2/3 average to exact 0.5; tiny floats must not underflow product to zero.
        rows = [
            make_row("g1", 1e-300, 1e-300),
            make_row("g1", 1e-300, -1e-300),
            make_row("g1", -1e-300, 1e-300),
            make_row("g2", -1e-300, -1e-300),
            make_row("g2", -1e308, -1e308),
            make_row("g2", 1e308, -1e308),
        ]
        res = summarize(rows)
        self.assertEqual(res["agree"], 3)
        self.assertEqual(res["reverse"], 3)
        self.assertEqual(res["agreement"], 0.5)

        all_neg_agree = summarize([make_row("g1", -5, -1), make_row("g2", -0.1, -0.2)])
        self.assertEqual(all_neg_agree["agreement"], 1.0)

        all_reverse = summarize([make_row("g1", 5, -1), make_row("g2", -0.1, 0.2)])
        self.assertEqual(all_reverse["agreement"], 0.0)
        self.assertEqual(math.copysign(1.0, all_reverse["agreement"]), 1.0)

    def test_no_informative_rows_returns_none_agreement(self):
        cases = (
            [make_row("g1", None, None), make_row("g2", None, 1), make_row("g2", -1, None)],
            [make_row("g1", 0, 0), make_row("g1", 0, 2), make_row("g2", -3, 0)],
            [make_row("g1", 0, 0), make_row("g2", None, 0), make_row("g3", 0, -4)],
        )
        for rows in cases:
            with self.subTest(rows=rows):
                res = summarize(rows)
                self.assertEqual(res["informative_groups"], 0)
                self.assertEqual(res["agree"], 0)
                self.assertEqual(res["reverse"], 0)
                self.assertIsNone(res["agreement"])
                self.assertEqual(res["orders"], len(rows))
                self.assertEqual(res["groups"], len({r["group"] for r in rows}))

    def test_rejects_invalid_structures_and_values(self):
        good = make_row()
        bad_containers = (
            [], (), {}, None, "rows", 1, (good,), (r for r in [good]),
            [None], ["row"], [[1, 2, 3]], [good, None],
        )
        for bad in bad_containers:
            with self.subTest(container=repr(bad)[:24]), self.assertRaises(ValueError):
                summarize(bad)

        for key in FIELDS:
            with self.subTest(missing_key=key), self.assertRaises(ValueError):
                summarize([{k: v for k, v in good.items() if k != key}])

        bad_groups = ("", "   ", "\t\n", None, 0, 1, True, False, ["s1"])
        for group in bad_groups:
            with self.subTest(group=group), self.assertRaises(ValueError):
                summarize([good, make_row(group=group)])

        bad_metrics = (
            True, False, math.nan, math.inf, -math.inf,
            10**400, -10**400, "1", "0.0", [1], {}, complex(1, 0),
        )
        for field in ("early", "late"):
            other = "late" if field == "early" else "early"
            for val in bad_metrics:
                for other_val in (1.0, None):
                    with self.subTest(field=field, val=str(val)[:16], other=other_val):
                        with self.assertRaises(ValueError):
                            summarize([good, make_row(**{field: val, other: other_val})])


if __name__ == "__main__":
    unittest.main()
