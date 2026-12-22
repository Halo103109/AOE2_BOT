"""Unit tests for tools.net_fork_trade (synthetic rows only)."""
from __future__ import annotations

import copy
import unittest

from tools.net_fork_trade import summarize

KEYS = ("rows", "groups", "lower_balance", "lower_alive", "lower_produced",
        "lower_either_worker", "lower_both_workers", "higher_balance")


def _row(gain=1.0, balance=0, villagers=0, produced=0, group="a", **extra):
    return {"split": "train", "group": group, "gain": gain, "balance": balance,
            "villagers": villagers, "produced_villagers": produced, **extra}


def _counts(*values):
    return dict(zip(KEYS, values, strict=True))


EMPTY = _counts(0, 0, 0, 0, 0, 0, 0, 0)


class NetForkTradeTests(unittest.TestCase):
    def test_group_spanning_buckets_is_counted_in_each(self):
        res = summarize([_row(2), _row(3), _row(-1), _row(0), _row(1, group="b")])
        self.assertEqual(res, {
            "rows": 5, "groups": 2,
            "positive": _counts(3, 2, 0, 0, 0, 0, 0, 0),
            "negative": _counts(1, 1, 0, 0, 0, 0, 0, 0),
            "flat": _counts(1, 1, 0, 0, 0, 0, 0, 0),
        })

    def test_worker_overlap_is_counted_once_in_either(self):
        rows = [_row(villagers=-1, produced=-2), _row(villagers=-1, produced=3),
                _row(villagers=2, produced=-1), _row(villagers=1, produced=1)]
        self.assertEqual(summarize(rows)["positive"], _counts(4, 1, 0, 2, 2, 3, 1, 0))

    def test_gain_can_oppose_both_balance_and_workers(self):
        res = summarize([_row(0.5, -10.5, -1, -1), _row(-0.5, 10.5, 1, 1)])
        self.assertEqual(res["positive"], _counts(1, 1, 1, 1, 1, 1, 1, 0))
        self.assertEqual(res["negative"], _counts(1, 1, 0, 0, 0, 0, 0, 1))
        self.assertEqual(res["flat"], EMPTY)

    def test_zeros_are_flat_and_neither_lower_nor_higher(self):
        res = summarize([_row(0, 0), _row(0.0, 0.0), _row(-0.0, -0.0)])
        self.assertEqual(res["flat"], _counts(3, 1, 0, 0, 0, 0, 0, 0))
        self.assertEqual((res["positive"], res["negative"]), (EMPTY, EMPTY))

    def test_tiny_and_huge_finite_values_keep_their_sign(self):
        res = summarize([_row(5e-324, -5e-324), _row(-10**400, 10**400)])
        self.assertEqual(res["positive"], _counts(1, 1, 1, 0, 0, 0, 0, 0))
        self.assertEqual(res["negative"], _counts(1, 1, 0, 0, 0, 0, 0, 1))

    def test_extra_keys_are_ignored_and_input_is_unchanged(self):
        rows = [_row(1, -1, note=None), _row(-1, 1, group="b", seed=7)]
        before = copy.deepcopy(rows)
        res = summarize(rows)
        self.assertEqual(rows, before)
        self.assertEqual(res, summarize([_row(1, -1), _row(-1, 1, group="b")]))

    def test_rejects_bad_containers(self):
        for bad in (None, [], (), {}, "x", (_row(),), iter([_row()]), [None], [[]]):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                summarize(bad)

    def test_rejects_bad_or_missing_fields(self):
        nonfinite = (float("nan"), float("inf"), float("-inf"))
        cases = {
            "split": ("test", "val", "Train", "", None),
            "group": ("", " ", 1, None),
            "gain": (True, "1", None, *nonfinite),
            "balance": (False, "1", None, *nonfinite),
            "villagers": (True, 1.0, "1", None),
            "produced_villagers": (False, 1.0, "1", None),
        }
        for key, values in cases.items():
            for bad in values:
                with self.subTest(key=key, value=bad), self.assertRaisesRegex(ValueError, rf"rows\[1\]\.{key} "):
                    summarize([_row(), {**_row(), key: bad}])
            missing = _row()
            del missing[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                summarize([missing])


if __name__ == "__main__":
    unittest.main()
