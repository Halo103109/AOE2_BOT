"""Unit tests for tools.net_eco_series."""
from __future__ import annotations

import copy
import json
import random
import unittest

from tools.net_eco_series import BOOT_SEED, DRAWS, _quantile, summarize


def _row(seed: int, players: list[str], status: str, winners: list[int], seconds: float) -> dict[str, object]:
    return {"seed": seed, "players": players, "status": status, "winners": winners, "seconds": seconds}


class NetEcoSeriesTests(unittest.TestCase):
    def test_counts_bounds_bootstrap_symmetry_and_order_independence(self) -> None:
        rows = [
            # Seed 30: left wins as seat 1, loses as seat 2 (win=1, loss=1 -> lo=0.5, hi=0.5)
            _row(30, ["D", "C"], "win", [1], 1200.0),
            _row(30, ["C", "D"], "win", [1], 1400.0),
            # Seed 10: left wins as seat 1, timeout as seat 2 (win=1, timeout=1 -> lo=0.5, hi=1.0)
            _row(10, ["C", "D"], "timeout", [], 1500.0),
            _row(10, ["D", "C"], "win", [1], 1100.0),
            # Seed 20: draw as seat 1, left wins as seat 2 (win=1, draw=1 -> lo=0.75, hi=0.75)
            _row(20, ["D", "C"], "draw", [], 1500.0),
            _row(20, ["C", "D"], "win", [2], 1300.0),
            # Seed 40: both timeouts (timeout=2 -> lo=0.0, hi=1.0)
            _row(40, ["D", "C"], "timeout", [], 1500.0),
            _row(40, ["C", "D"], "timeout", [], 1500.0),
        ]
        snap = copy.deepcopy(rows)
        rng_state = random.getstate()
        got = summarize(rows, "D", "C")
        self.assertEqual(rows, snap)
        self.assertEqual(random.getstate(), rng_state)
        json.dumps(got, allow_nan=False)

        self.assertEqual(
            (got["left"], got["right"], got["n"], got["seeds"],
             got["wins"], got["losses"], got["draws"], got["timeouts"]),
            ("D", "C", 8, 4, 3, 1, 1, 3),
        )
        self.assertAlmostEqual(got["lower"], 3.5 / 8, places=12)
        self.assertAlmostEqual(got["upper"], 6.5 / 8, places=12)
        self.assertAlmostEqual(got["mean_seconds"], 1375.0, places=12)

        # Independent seed-block bootstrap in sorted seed order (10, 20, 30, 40).
        seed_lo = [0.5, 0.75, 0.5, 0.0]
        seed_hi = [1.0, 0.75, 0.5, 1.0]
        rng = random.Random(BOOT_SEED)
        lo_draws, hi_draws = [], []
        for _ in range(DRAWS):
            idx = rng.choices(range(4), k=4)
            lo_draws.append(sum(seed_lo[i] for i in idx) / 4)
            hi_draws.append(sum(seed_hi[i] for i in idx) / 4)
        self.assertAlmostEqual(got["lower_lo"], _quantile(sorted(lo_draws), 0.025), places=12)
        self.assertAlmostEqual(got["upper_hi"], _quantile(sorted(hi_draws), 0.975), places=12)

        # Input order independence.
        self.assertEqual(summarize(list(reversed(rows)), "D", "C"), got)

        # Swapping left/right complements bounds and intervals exactly.
        rev = summarize(rows, "C", "D")
        self.assertEqual((rev["wins"], rev["losses"], rev["draws"], rev["timeouts"]), (1, 3, 1, 3))
        self.assertAlmostEqual(rev["lower"], 1.0 - got["upper"], places=12)
        self.assertAlmostEqual(rev["upper"], 1.0 - got["lower"], places=12)
        self.assertAlmostEqual(rev["lower_lo"], 1.0 - got["upper_hi"], places=12)
        self.assertAlmostEqual(rev["upper_hi"], 1.0 - got["lower_lo"], places=12)

    def test_single_seed_returns_none_bounds(self) -> None:
        rows = [
            _row(7, ["D", "B"], "win", [2], 900),
            _row(7, ["B", "D"], "timeout", [], 1500),
        ]
        got = summarize(rows, "D", "B")
        self.assertEqual((got["n"], got["seeds"], got["wins"], got["losses"], got["timeouts"]), (2, 1, 0, 1, 1))
        self.assertAlmostEqual(got["lower"], 0.0)
        self.assertAlmostEqual(got["upper"], 0.5)
        self.assertAlmostEqual(got["mean_seconds"], 1200.0)
        self.assertIsNone(got["lower_lo"])
        self.assertIsNone(got["upper_hi"])

    def test_rejects_malformed_duplicate_missing_and_unrelated_rows(self) -> None:
        good = [
            _row(1, ["D", "C"], "win", [1], 1000.0),
            _row(1, ["C", "D"], "win", [2], 1100.0),
            _row(2, ["D", "C"], "draw", [], 1500.0),
            _row(2, ["C", "D"], "timeout", [], 1500.0),
        ]
        bad_rows = [
            [],
            "not-a-list",
            [None],
            good[:-1],                                                    # missing swapped side
            good + [_row(1, ["D", "C"], "win", [1], 1000.0)],             # duplicate side
            [_row(1, ["D", "C"], "win", [1], 1000.0), _row(1, ["D", "C"], "win", [2], 1000.0)],  # same side twice
            good + [_row(3, ["A", "B"], "win", [1], 1000.0), _row(3, ["B", "A"], "win", [1], 1000.0)],  # extra matchup
            [_row(True, ["D", "C"], "win", [1], 1000.0), good[1]],        # bool seed
            [_row(1, ["D"], "win", [1], 1000.0), good[1]],                # wrong players len
            [_row(1, ["D", "C"], "forfeit", [], 1000.0), good[1]],        # unknown status
            [_row(1, ["D", "C"], "win", [], 1000.0), good[1]],            # win without winner
            [_row(1, ["D", "C"], "win", [1, 2], 1000.0), good[1]],        # win with two winners
            [_row(1, ["D", "C"], "win", [True], 1000.0), good[1]],        # bool winner
            [_row(1, ["D", "C"], "win", [3], 1000.0), good[1]],           # invalid seat
            [_row(1, ["D", "C"], "draw", [1], 1000.0), good[1]],          # draw with winner
            [_row(1, ["D", "C"], "timeout", [2], 1000.0), good[1]],       # timeout with winner
            [_row(1, ["D", "C"], "win", [1], 0.0), good[1]],              # non-positive seconds
            [_row(1, ["D", "C"], "win", [1], -5.0), good[1]],             # negative seconds
            [_row(1, ["D", "C"], "win", [1], float("nan")), good[1]],     # nan seconds
            [_row(1, ["D", "C"], "win", [1], float("inf")), good[1]],     # inf seconds
            [_row(1, ["D", "C"], "win", [1], True), good[1]],             # bool seconds
            [_row(1, ["D", "C"], "win", [1], 1e308), _row(1, ["C", "D"], "win", [2], 1e308)],  # mean overflow
        ]
        for idx, case in enumerate(bad_rows):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                summarize(case, "D", "C")  # type: ignore[arg-type]
        for left, right in (("", "C"), ("D", " "), ("D", "D"), (1, "C")):
            with self.subTest(pair=(left, right)), self.assertRaises(ValueError):
                summarize(good, left, right)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
