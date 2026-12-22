"""Unit tests for tools.net_risk_miners (synthetic paired rows only)."""

from __future__ import annotations

import copy
import unittest

from tools.net_risk_miners import summarize


def _row(group: str, before: int, after: int, **extra: object) -> dict[str, object]:
    return {"group": group, "before": before, "after": after, **extra}


class NetRiskMinersTests(unittest.TestCase):
    def test_wipeout_offset_by_save_and_masked_by_mean(self) -> None:
        rows = [
            _row("g1", 4, 0, map="arabia"),  # new_zero, diff -4
            _row("g2", 0, 5, seed=2),        # saved, diff +5
            _row("g3", 6, 3),                # worse, diff -3
            _row("g4", 2, 8),                # better, diff +6
        ]
        before = copy.deepcopy(rows)
        expected = {
            "pairs": 4, "before_zero": 1, "after_zero": 1, "new_zero": 1,
            "saved": 1, "worse": 2, "better": 2, "delta": 1.0,
            "worst": -4, "bottom_quarter": -4.0,
        }
        got = summarize(rows)
        self.assertEqual(got, expected)
        self.assertEqual(list(got), list(expected))
        self.assertEqual(summarize(rows[::-1]), expected)
        self.assertEqual(rows, before)

    def test_fractional_bottom_quarter_weights(self) -> None:
        # Sorted diffs: [-10, -2, 1, 5, 6] -> (-10 + 0.25 * -2) / 1.25 = -8.4.
        rows = [
            _row("a", 0, 6), _row("b", 10, 0), _row("c", 5, 3),
            _row("d", 1, 6), _row("e", 2, 3),
        ]
        got = summarize(rows)
        self.assertEqual(got["pairs"], 5)
        self.assertEqual(got["delta"], 0.0)
        self.assertEqual(got["worst"], -10)
        self.assertAlmostEqual(got["bottom_quarter"], -8.4)
        # Small n (< 4) puts full 25% weight on the single worst delta.
        for n in (1, 2, 3):
            small = [_row(f"s{i}", 5, i) for i in range(n)]
            self.assertEqual(summarize(small)["bottom_quarter"], -5.0)
        # n = 6 -> (d0 + 0.5 * d1) / 1.5; n = 7 -> (d0 + 0.75 * d1) / 1.75.
        six = [_row(f"x{i}", 6, v) for i, v in enumerate([0, 3, 6, 6, 6, 9])]
        self.assertAlmostEqual(summarize(six)["bottom_quarter"], -5.0)
        seven = six + [_row("x6", 6, 9)]
        self.assertAlmostEqual(summarize(seven)["bottom_quarter"], -33 / 7)

    def test_zero_change_including_both_zero(self) -> None:
        rows = [_row("z0", 0, 0), _row("z1", 3, 3), _row("z2", 0, 0, extra=None)]
        self.assertEqual(summarize(rows), {
            "pairs": 3, "before_zero": 2, "after_zero": 2, "new_zero": 0,
            "saved": 0, "worse": 0, "better": 0, "delta": 0.0,
            "worst": 0, "bottom_quarter": 0.0,
        })

    def test_rejects_invalid_inputs(self) -> None:
        good = _row("ok", 1, 2)
        for bad in (None, [], (), {}, "ok", (good,), [None], [[]]):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                summarize(bad)  # type: ignore[arg-type]
        bad_rows: list[dict[str, object]] = [
            {"before": 1, "after": 1}, {"group": "a", "after": 1},
            {"group": "a", "before": 1}, _row("", 1, 1), _row(" ", 1, 1),
            {"group": 1, "before": 1, "after": 1},
            {"group": "ok", "before": 1, "after": 1},  # duplicate group
        ]
        for bad in (True, False, 1.0, 0.0, -1, "1", None, float("nan")):
            bad_rows += [{"group": "b", "before": bad, "after": 1},
                         {"group": "c", "before": 1, "after": bad}]
        for row in bad_rows:
            with self.subTest(row=row), self.assertRaises(ValueError):
                summarize([good, row])
