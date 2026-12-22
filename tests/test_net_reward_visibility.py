"""Unit tests for tools.net_reward_visibility (synthetic rows only)."""

from __future__ import annotations

import copy
import unittest

from tools.net_reward_visibility import summarize


def _row(view, values, **extra):
    return {"view": view, "values": values, **extra}


def _result(rows, states, repeated_rows, conflicts, conflict_rows, floor):
    return {
        "rows": rows,
        "states": states,
        "repeated_rows": repeated_rows,
        "conflicts": conflicts,
        "conflict_rows": conflict_rows,
        "floor": floor,
    }


class NetRewardVisibilityTests(unittest.TestCase):
    def test_mixed_groups(self):
        rows = [
            # Conflict: A = 10 + 10 + 4 = 24, B = max(12, 14) = 14, loss 10.
            _row([1, 0], {"a": 10, "b": 0}),
            _row([1, 0], {"a": 0, "b": 10}),
            _row([1, 0], {"a": 2, "b": 4}),
            # Repeated, same best command: no loss.
            _row([2, 0], {"a": 5, "b": 1}),
            _row([2, 0], {"a": 3, "b": 2}),
            # Singletons never lose, and may have other or single commands.
            _row([3, 0], {"c": -7}),
            _row([0, 1], {"a": 1, "c": 9}),
            _row([0, 2], {"a": 0, "b": 0}),
        ]
        self.assertEqual(summarize(rows), _result(8, 5, 5, 1, 3, 1.25))

    def test_shared_compromise_and_ties(self):
        # "mid" is best for neither row but best shared: A = 20, B = 16.
        compromise = [
            _row([1], {"a": 10, "b": 0, "mid": 8}),
            _row([1], {"a": 0, "b": 10, "mid": 8}),
        ]
        self.assertEqual(summarize(compromise), _result(2, 1, 2, 1, 2, 2.0))
        # Row 0 ties a/b, row 1 needs b: b is optimal for both.
        tie = [_row([1], {"a": 3, "b": 3}), _row([1], {"a": 1, "b": 2})]
        self.assertEqual(summarize(tie), _result(2, 1, 2, 0, 0, 0.0))

    def test_losses_add_across_groups_with_negative_values(self):
        rows = [
            _row([1], {"a": -1, "b": -4}),
            _row([1], {"a": -6, "b": -2}),  # A = -3, B = -6, loss 3
            _row([2], {"a": 1, "b": 0}),
            _row([2], {"a": 0, "b": 1}),  # A = 2, B = 1, loss 1
        ]
        self.assertEqual(summarize(rows), _result(4, 2, 4, 2, 4, 1.0))

    def test_equivalent_numbers_share_a_state(self):
        rows = [
            _row([1, 0.0], {"a": 1, "b": 0}),
            _row([1.0, -0.0], {"b": 1.0, "a": 0.0}),
        ]
        self.assertEqual(summarize(rows), _result(2, 1, 2, 1, 2, 0.5))
        # Neighbouring values stay distinct, even where floats would merge them.
        close = [_row([2**53], {"a": 1}), _row([2**53 + 1], {"a": 1})]
        self.assertEqual(summarize(close)["states"], 2)

    def test_exact_arithmetic(self):
        # Float sums would absorb the 1.0 and hide the conflict.
        rows = [
            _row([1], {"a": 1e16, "b": 1e16}),
            _row([1], {"a": 1.0, "b": 0.0}),
            _row([1], {"a": 0.0, "b": 1.0}),
            _row([1], {"a": 0.0, "b": 0.0}),
        ]
        self.assertEqual(summarize(rows), _result(4, 1, 4, 1, 4, 0.25))
        # Repeated inexact decimals must not create a rounding conflict.
        same = [_row([1], {"a": 0.1, "b": 0.1}) for _ in range(3)]
        self.assertEqual(summarize(same), _result(3, 1, 3, 0, 0, 0.0))

    def test_order_extra_keys_and_no_mutation(self):
        rows = [
            _row([1], {"a": 1, "b": 0}, seed=1, scenario="x"),
            _row([2], {"a": 1, "b": 0}, seed=2),
            _row([1], {"a": 0, "b": 1}, seed=3, scenario="y"),
        ]
        before = copy.deepcopy(rows)
        expected = _result(3, 2, 2, 1, 2, 1 / 3)
        self.assertEqual(summarize(rows), expected)
        self.assertEqual(rows, before)
        self.assertEqual(summarize(rows[::-1]), expected)

    def test_rejects_invalid_inputs(self):
        valid = _row([1, 2], {"a": 1, "b": 2})
        for bad in (None, [], (), {}, "x", (valid,), [None], [[]]):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                summarize(bad)

        nan, inf = float("nan"), float("inf")
        bad_rows = [
            {"values": {"a": 1}},
            {"view": [1, 2]},
            _row([], {"a": 1}),
            _row((1, 2), {"a": 1, "b": 2}),
            _row([1], {"a": 1, "b": 2}),  # length differs
            _row([1, 2], {"a": 1}),  # same view, different commands
            _row([1, 2.0], {"a": 1, "c": 2}),
            _row([3, 4], {}),
            _row([3, 4], [1]),
            _row([3, 4], {"": 1}),
            _row([3, 4], {" ": 1}),
            _row([3, 4], {1: 1}),
        ]
        for bad in (True, None, "1", 1j, nan, inf, -inf):
            bad_rows += [_row([3, bad], {"a": 1}), _row([3, 4], {"a": bad})]
        for bad_row in bad_rows:
            with self.subTest(row=bad_row), self.assertRaises(ValueError):
                summarize([valid, bad_row])

        huge = [
            _row([1], {"a": 1e308, "b": -1e308}),
            _row([1], {"a": -1e308, "b": 1e308}),
        ]
        self.assertEqual(summarize(huge)["floor"], 1e308)
        with self.assertRaises(ValueError):
            summarize([_row([1], {"a": 10**400, "b": 0}), _row([1], {"a": 0, "b": 10**400})])


if __name__ == "__main__":
    unittest.main()
