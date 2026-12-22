"""Unit tests for tools.net_horizon_bounds."""

from __future__ import annotations

import copy
import json
import math
import unittest

from tools.net_horizon_bounds import FIELDS, summarize


def touched(original, switched, group="s1", **extra):
    return {"group": group, "original": original, "switched": switched, "intervened": True, **extra}


def untouched(group="s1", **extra):
    return {"group": group, "original": None, "switched": None, "intervened": False, **extra}


class HorizonBoundsTest(unittest.TestCase):
    def test_every_outcome_pair(self):
        expected = {
            ("win", "win"): (0.0, 0.0, "equal"),
            ("win", "draw"): (-0.5, -0.5, "worse"),
            ("win", "loss"): (-1.0, -1.0, "worse"),
            ("win", "timeout"): (-1.0, 0.0, "unresolved"),
            ("draw", "win"): (0.5, 0.5, "better"),
            ("draw", "draw"): (0.0, 0.0, "equal"),
            ("draw", "loss"): (-0.5, -0.5, "worse"),
            ("draw", "timeout"): (-0.5, 0.5, "unresolved"),
            ("loss", "win"): (1.0, 1.0, "better"),
            ("loss", "draw"): (0.5, 0.5, "better"),
            ("loss", "loss"): (0.0, 0.0, "equal"),
            ("loss", "timeout"): (0.0, 1.0, "unresolved"),
            ("timeout", "win"): (0.0, 1.0, "unresolved"),
            ("timeout", "draw"): (-0.5, 0.5, "unresolved"),
            ("timeout", "loss"): (-1.0, 0.0, "unresolved"),
            ("timeout", "timeout"): (-1.0, 1.0, "unresolved"),
        }
        for (original, switched), (lower, upper, kind) in expected.items():
            with self.subTest(original=original, switched=switched):
                want = {"lower": lower, "upper": upper, "orders": 1, "groups": 1,
                        "untouched": 0, "unresolved": 0, "better": 0, "equal": 0, "worse": 0}
                want[kind] = 1
                self.assertEqual(summarize([touched(original, switched)]), want)

    def test_untouched_is_zero_but_not_a_draw_or_finish(self):
        result = summarize([untouched("s1"), untouched("s2")])
        self.assertEqual(result, {"lower": 0.0, "upper": 0.0, "orders": 2, "groups": 2,
                                  "untouched": 2, "unresolved": 0, "better": 0, "equal": 0, "worse": 0})
        for side in ("lower", "upper"):
            self.assertEqual(math.copysign(1.0, result[side]), 1.0)

    def test_untouched_rows_and_groups_stay_in_denominator(self):
        rows = [touched("loss", "win", "s1"), untouched("s1"), untouched("s2")]
        result = summarize(rows)
        self.assertEqual((result["lower"], result["upper"]), (0.25, 0.25))
        self.assertEqual((result["orders"], result["groups"], result["untouched"], result["better"]),
                         (3, 2, 2, 1))

    def test_groups_weigh_equally_and_counts_partition_orders(self):
        rows = [
            touched("loss", "win", "s1"),      # [1, 1]
            touched("win", "timeout", "s1"),   # [-1, 0]
            touched("draw", "draw", "s1"),     # [0, 0]
            untouched("s1"),                   # [0, 0]  s1 mean: [0, 1/4]
            touched("win", "draw", "s2"),      # [-1/2, -1/2]
        ]
        result = summarize(rows)
        self.assertEqual(result, {"lower": -0.25, "upper": -0.125, "orders": 5, "groups": 2,
                                  "untouched": 1, "unresolved": 1, "better": 1, "equal": 1, "worse": 1})

    def test_order_invariant_pure_and_json_ready_with_extra_keys(self):
        rows = [touched("loss", "win", f"s{i % 3}", tick=i) for i in range(7)]
        rows += [touched("timeout", "draw", "s1", note=None), untouched("s2", mode="2v1")]
        before = copy.deepcopy(rows)
        result = summarize(rows)
        self.assertEqual(rows, before)
        self.assertEqual(summarize(rows[::-1]), result)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_rejects_bad_container_and_rows(self):
        for rows in (None, [], (), {}, "rows", (untouched(),), iter([untouched()])):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows)
        for row in (None, [], "row", 1):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, r"rows\[1\]"):
                summarize([untouched(), row])
        for key in FIELDS:
            row = untouched()
            del row[key]
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, key):
                summarize([row])

    def test_rejects_bad_field_values(self):
        for group in (None, 1, "", "  ", b"s1", ["s1"]):
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, "group"):
                summarize([untouched(group)])
        for flag in (0, 1, None, "true", 1.0):
            for base in (untouched(), touched("win", "loss")):
                with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "intervened"):
                    summarize([{**base, "intervened": flag}])
        for key in ("original", "switched"):
            for value in (None, "", "WIN", "unknown", 1, 0.5, True, ["win"], {}):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    summarize([{**touched("win", "win"), key: value}])
            for value in ("win", "draw", "loss", "timeout", "", 0, False):
                with self.subTest(key=key, untouched_value=value), self.assertRaisesRegex(ValueError, key):
                    summarize([{**untouched(), key: value}])


if __name__ == "__main__":
    unittest.main()
