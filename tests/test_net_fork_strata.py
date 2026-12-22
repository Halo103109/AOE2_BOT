"""Unit tests for tools.net_fork_strata."""

from __future__ import annotations

import copy
import json
import math
import unittest

import tools.net_fork_strata as mod
from tools.net_fork_strata import FIELDS, NOTE, STRATA, summarize


def make_row(group="s1", archers=4, food=80, wood=40, stock_food=100, stock_wood=100,
             housing=-2, take=True, base=False, gain=10, **extra):
    raw = [archers, 0, 0, 2, 0, 0, stock_food, stock_wood, 50, housing, 1, 720]
    return {"group": group, "raw": raw, "budget": [food, wood, 45, 0],
            "take": take, "base": base, "gain": gain, **extra}


class ForkStrataTest(unittest.TestCase):
    def test_all_eight_intersections_and_budget_vs_raw_stock(self):
        rows = [
            make_row("g0", archers=4, wood=35, food=75, stock_wood=10, stock_food=10, housing=0),   # 000
            make_row("g1", archers=4, wood=35, food=74, stock_wood=99, stock_food=99, housing=5),   # 001
            make_row("g2", archers=4, wood=34, food=75, stock_wood=99, stock_food=99, housing=-3),  # 010
            make_row("g3", archers=4, wood=34, food=74, stock_wood=99, stock_food=99),              # 011
            make_row("g4", archers=3, wood=35, food=75, stock_wood=10, stock_food=10),              # 100
            make_row("g5", archers=3, wood=35, food=74, stock_wood=99, stock_food=99),              # 101
            make_row("g6", archers=3, wood=34, food=75, stock_wood=99, stock_food=99),              # 110
            make_row("g7", archers=3, wood=34, food=74, stock_wood=99, stock_food=99),              # 111
        ]
        res = summarize(rows)
        self.assertEqual(tuple(res), STRATA)
        self.assertEqual(json.loads(json.dumps(res, allow_nan=False)), res)
        for key in STRATA:
            self.assertEqual(res[key], {"orders": 1, "groups": 1, "changes": 1,
                                        "disagreements": 1, "mean_gain_vs_base": 10.0})

    def test_equal_group_weight_overlapping_seeds_and_omitted_empty_strata(self):
        rows = [
            make_row("s1", archers=3, wood=40, food=80, take=True, base=False, gain=12.0),   # 100: +12
            make_row("s1", archers=2, wood=40, food=80, take=True, base=True, gain=99.0),    # 100: 0
            make_row("s1", archers=3, wood=40, food=80, take=False, base=False, gain=-50.0), # 100: 0
            make_row("s2", archers=3, wood=40, food=80, take=False, base=True, gain=2.0),    # 100: -2
            make_row("s1", archers=5, wood=30, food=80, take=True, base=True, gain=-7.0),    # 010: s1 overlap
            make_row("s3", archers=5, wood=26, food=80, take=False, base=False, gain=-0.0),  # 010: plain +0.0
        ]
        res = summarize(rows)
        self.assertEqual(list(res), ["010", "100"])
        self.assertEqual(res["100"], {"orders": 4, "groups": 2, "changes": 2,
                                      "disagreements": 2, "mean_gain_vs_base": 1.0})
        self.assertEqual(res["010"], {"orders": 2, "groups": 2, "changes": 1,
                                      "disagreements": 0, "mean_gain_vs_base": 0.0})
        self.assertEqual(math.copysign(1.0, res["010"]["mean_gain_vs_base"]), 1.0)
        self.assertIn("multiple strata", NOTE)
        self.assertIn("model selection", (mod.__doc__ or "").lower())

    def test_pure_order_invariant_extreme_finite_and_extra_keys(self):
        rows = [make_row(f"s{i % 2}", archers=2, wood=30, food=70, gain=v, tick=i, mode="1v1")
                for i, v in enumerate((1e16, 0.1, -1e16, 0.3, 1.0, 0.2))]
        snap = copy.deepcopy(rows)
        got = summarize(rows)
        self.assertEqual(rows, snap)
        self.assertEqual(summarize(list(reversed(rows))), got)
        self.assertEqual(summarize([{k: r[k] for k in FIELDS} for r in rows]), got)
        self.assertEqual(summarize([make_row(gain=1e308), make_row(gain=1e308)])["000"]["mean_gain_vs_base"], 1e308)

    def test_rejects_suspicious_inputs(self):
        good = make_row()
        for bad in ([], None, {}, "rows", (good,), 1, [None], ["x"]):
            with self.subTest(bad=str(bad)[:16]), self.assertRaises(ValueError):
                summarize(bad)
        for key in FIELDS:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                summarize([{k: v for k, v in good.items() if k != key}])
        neg_raws = [[*([0] * i), -1, *([0] * (11 - i))] for i in range(12) if i != 9]
        bad_fields = {
            "group": ("", "   ", 1, None),
            "raw": (tuple(good["raw"]), [0] * 11, [0] * 13, [True] + [0] * 11,
                    [0] * 9 + [False, 0, 0], [0.0] + [0] * 11, *neg_raws),
            "budget": (tuple(good["budget"]), [0] * 3, [0] * 5, [-1, 0, 0, 0], [0, -1, 0, 0],
                       [0, 0, -1, 0], [0, 0, 0, -1], [True, 0, 0, 0], [1.0, 0, 0, 0]),
            "take": (0, 1, None, "true"), "base": (0, 1, None, "false"),
            "gain": (True, False, "1", None, math.nan, math.inf, -math.inf, 10**400),
        }
        for key, values in bad_fields.items():
            for val in values:
                for take in (True, False):
                    with self.subTest(key=key, val=str(val)[:16], take=take), self.assertRaises(ValueError):
                        summarize([good, {**make_row(take=take, base=False), key: val}])


if __name__ == "__main__":
    unittest.main()
