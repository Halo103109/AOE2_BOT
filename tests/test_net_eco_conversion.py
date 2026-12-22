"""Unit tests for tools.net_eco_conversion (synthetic full-match rows only)."""
from __future__ import annotations

import copy
import json
import math
import unittest

from tools.net_eco_conversion import summarize


def _row(
    players: list[str],
    status: str,
    winners: list[int],
    seconds: float,
    delivered25: list[float] | None,
    **extra: object,
) -> dict[str, object]:
    return {
        "players": players,
        "status": status,
        "winners": winners,
        "seconds": seconds,
        "delivered25": delivered25,
        **extra,
    }


class NetEcoConversionTests(unittest.TestCase):
    def test_swapped_sides_all_outcomes_and_sum_invariant(self) -> None:
        rows = [
            _row(["alpha", "beta"], "win", [1], 1900, [9800, 9100], seed=1),        # seat 1 leads & wins
            _row(["beta", "alpha"], "win", [2], 2100.5, [8900, 9400], seed=1),      # seat 2 leads & wins
            _row(["alpha", "beta"], "win", [2], 2400, [9600, 9200]),                # seat 1 leads & loses
            _row(["beta", "alpha"], "win", [1], 2300, [8700, 9300]),                # seat 2 leads & loses
            _row(["alpha", "beta"], "draw", [], 2700, [9100, 9500]),                # lead -> natural draw
            _row(["beta", "alpha"], "timeout", [], 3600, [9900, 9000]),             # lead -> timeout
            _row(["alpha", "beta"], "win", [1], 1500, [9000.0, 9000]),              # exact tie at 1500s
            _row(["beta", "alpha"], "timeout", [], 3600, [0.1 + 0.2, 0.3]),         # float-drift tie
            _row(["alpha", "beta"], "win", [2], 1200, None),                        # early win < 1500s
            _row(["beta", "alpha"], "draw", [], 1499.5, None),                      # early draw < 1500s
        ]
        before = copy.deepcopy(rows)
        out = summarize(rows)
        self.assertEqual(rows, before)
        self.assertEqual(
            out,
            {
                "n": 10,
                "early": 2,
                "tied": 2,
                "ahead_wins": 2,
                "ahead_losses": 2,
                "draws": 1,
                "timeouts": 1,
            },
        )
        self.assertEqual(
            out["early"] + out["tied"] + out["ahead_wins"] + out["ahead_losses"] + out["draws"] + out["timeouts"],
            out["n"],
        )
        self.assertEqual(out, summarize(tuple(reversed(rows))))
        json.dumps(out, allow_nan=False)

    def test_zero_delivered_and_single_orientation_valid(self) -> None:
        rows = [_row(["X", "Y"], "timeout", [], 1500.0, [0, 0])]
        self.assertEqual(
            summarize(rows),
            {"n": 1, "early": 0, "tied": 1, "ahead_wins": 0, "ahead_losses": 0, "draws": 0, "timeouts": 0},
        )

    def test_rejects_missing_corrupt_mixed_or_non_finite_inputs(self) -> None:
        ok = _row(["D", "C"], "win", [1], 2000, [9500, 9000])
        bad_cases: list[object] = [
            [],
            "rows",
            ok,
            [123],
            [{k: v for k, v in ok.items() if k != "delivered25"}],
            [_row(["D"], "win", [1], 2000, [9500, 9000])],
            [_row(["D", "D"], "win", [1], 2000, [9500, 9000])],
            [_row(["", "C"], "win", [1], 2000, [9500, 9000])],
            [ok, _row(["D", "B"], "win", [1], 2000, [9500, 9000])],
            [_row(["D", "C"], "loss", [], 2000, [9500, 9000])],
            [_row(["D", "C"], "win", [], 2000, [9500, 9000])],
            [_row(["D", "C"], "win", [1, 2], 2000, [9500, 9000])],
            [_row(["D", "C"], "win", [3], 2000, [9500, 9000])],
            [_row(["D", "C"], "win", [True], 2000, [9500, 9000])],
            [_row(["D", "C"], "draw", [1], 2000, [9500, 9000])],
            [_row(["D", "C"], "timeout", [2], 2000, [9500, 9000])],
            [_row(["D", "C"], "win", [1], 0, None)],
            [_row(["D", "C"], "win", [1], -5, None)],
            [_row(["D", "C"], "win", [1], math.nan, None)],
            [_row(["D", "C"], "win", [1], math.inf, [9500, 9000])],
            [_row(["D", "C"], "win", [1], True, None)],
            [_row(["D", "C"], "win", [1], 1499.5, [9500, 9000])],
            [_row(["D", "C"], "win", [1], 1500, None)],
            [_row(["D", "C"], "win", [1], 2000, [9500])],
            [_row(["D", "C"], "win", [1], 2000, [-1, 9000])],
            [_row(["D", "C"], "win", [1], 2000, [math.nan, 9000])],
            [_row(["D", "C"], "win", [1], 2000, [9500, math.inf])],
            [_row(["D", "C"], "win", [1], 2000, [10**400, 9000])],
            [_row(["D", "C"], "win", [1], 2000, [False, 9000])],
        ]
        for case in bad_cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    summarize(case)


if __name__ == "__main__":
    unittest.main()
