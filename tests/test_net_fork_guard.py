"""Unit tests for tools.net_fork_guard."""

from __future__ import annotations

import copy
import math
import unittest

from tools.net_fork_guard import FIELDS, summarize


def row(group="m1", take=True, base=False, villagers=0, produced=0, balance=0, **extra):
    return {"group": group, "take": take, "base": base, "villagers": villagers,
            "produced_villagers": produced, "balance": balance, **extra}


class ForkGuardTest(unittest.TestCase):
    def test_groups_weigh_equally_and_all_rows_stay(self):
        rows = [row("m1", villagers=-4, produced=0, balance=-90.5),
                row("m1", take=False, villagers=-50, produced=-50, balance=-999),  # neither swaps
                row("m1", take=True, base=True, villagers=7, produced=7, balance=70),  # both swap
                row("m1", villagers=1, produced=2, balance=30.5),
                row("m2", villagers=2, produced=-1, balance=10)]
        self.assertEqual(summarize(rows), {
            "rows": 5, "groups": 2, "disagreements": 3,
            # m1 averages four rows (-3/4, 2/4, -60/4), then counts the same as m2.
            "villagers": {"mean": 0.625, "below": 1, "above": 2, "worst": -4},
            "produced_villagers": {"mean": -0.25, "below": 1, "above": 1, "worst": -1},
            "balance": {"mean": -2.5, "below": 1, "above": 2, "worst": -90.5},
        })

    def test_declining_a_baseline_swap_flips_the_sign(self):
        res = summarize([row(take=False, base=True, villagers=3, produced=-2, balance=-40)])
        self.assertEqual(res["disagreements"], 1)
        self.assertEqual(res["villagers"], {"mean": -3.0, "below": 1, "above": 0, "worst": -3})
        self.assertEqual(res["produced_villagers"], {"mean": 2.0, "below": 0, "above": 1, "worst": 0})
        self.assertEqual(res["balance"], {"mean": 40.0, "below": 0, "above": 1, "worst": 0})

    def test_agreement_is_plain_zero(self):
        res = summarize([row(take=False, balance=-5.0), row(take=True, base=True, balance=-5.0)])
        self.assertEqual((res["rows"], res["disagreements"]), (2, 0))
        self.assertEqual(res["balance"], {"mean": 0.0, "below": 0, "above": 0, "worst": 0})
        for key in ("mean", "worst"):
            self.assertEqual(math.copysign(1, res["balance"][key]), 1)

    def test_reproducible_pure_and_ignores_extra_fields(self):
        rows = [row(f"m{i % 3}", balance=v, villagers=i) for i, v in enumerate((1e16, 0.1, -1e16, 0.2, 0.3, 1.0))]
        before = copy.deepcopy(rows)
        expected = summarize(rows)
        self.assertEqual(rows, before)
        self.assertEqual(summarize(reversed(rows)), expected)
        noisy = [{**r, "military": 99, "note": None} for r in rows]
        self.assertEqual(summarize(r for r in noisy), expected)
        self.assertEqual(summarize([row(balance=1e308), row(balance=1e308)])["balance"]["mean"], 1e308)

    def test_rejects_bad_input(self):
        bad = {"group": ("", "  ", 1, None), "take": (1, 0, None, "yes"), "base": (1, 0, None, "no"),
               "villagers": (True, 1.0, "1", None, 10**400), "produced_villagers": (False, 0.0, None, 10**400),
               "balance": (True, "1", None, math.nan, math.inf, -math.inf, 10**400)}
        for key, values in bad.items():
            for value in values:
                # Agreeing rows are validated too: a zero sign must not hide bad data.
                for take in (True, False):
                    with self.subTest(key=key, value=str(value)[:12], take=take), self.assertRaises(ValueError):
                        summarize([row(), {**row(take=take), key: value}])
        for key in FIELDS:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                summarize([{k: v for k, v in row().items() if k != key}])
        for rows in ([], (), None, 3, "rows", b"rows", row(), [None], [[1]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows)


if __name__ == "__main__":
    unittest.main()
