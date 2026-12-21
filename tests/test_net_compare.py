"""Unit tests for tools.net_compare."""

from __future__ import annotations

import copy
import json
import math
import unittest

from tools.net_compare import pair_losses, paired

_EXPECTED_KEYS = {
    "n",
    "better",
    "tied",
    "worse",
    "mean_delta",
    "block_means",
    "improving_blocks",
}


class PairedTests(unittest.TestCase):
    def test_modulo_blocks_non_divisible_and_json_safe(self) -> None:
        # Indices modulo 3:
        # block 0: 0, 3, 6, 9 -> deltas: -4,  0, -2, -2 -> mean -2.0 (improving)
        # block 1: 1, 4, 7    -> deltas: +3, -3,  0     -> mean  0.0 (tied, not improving)
        # block 2: 2, 5, 8    -> deltas: +6, +3,  0     -> mean +3.0 (worse)
        prior = [10, 2, 0, 5, 8, 1, 4, 3, 7, 6]
        candidate = (6, 5, 6, 5, 5, 4, 2, 3, 7, 4)
        snap = copy.deepcopy((prior, candidate))

        out = paired(prior, candidate, blocks=3)
        self.assertEqual((prior, candidate), snap)
        self.assertEqual(set(out), _EXPECTED_KEYS)
        self.assertEqual(out["n"], 10)
        self.assertEqual(out["better"], 4)
        self.assertEqual(out["tied"], 3)
        self.assertEqual(out["worse"], 3)
        self.assertEqual(out["better"] + out["tied"] + out["worse"], out["n"])
        # Overall delta sum = -4 + 3 + 6 + 0 - 3 + 3 - 2 + 0 + 0 - 2 = +1 -> 0.1
        # (Unweighted mean of block_means would be (-2 + 0 + 3) / 3 = 1/3 != 0.1)
        self.assertAlmostEqual(out["mean_delta"], 0.1, places=12)
        self.assertEqual(out["block_means"], [-2.0, 0.0, 3.0])
        self.assertEqual(out["improving_blocks"], 1)
        self.assertIs(type(out["mean_delta"]), float)
        self.assertTrue(all(type(v) is float for v in out["block_means"]))
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_default_blocks_32_and_boundaries(self) -> None:
        n = 64
        prior = [10.0 + (i % 5) for i in range(n)]
        candidate = [8.0 + (i % 5) if i % 32 < 20 else 10.0 + (i % 5) for i in range(n)]
        out = paired(prior, candidate)
        self.assertEqual(out["n"], 64)
        self.assertEqual(out["better"], 40)
        self.assertEqual(out["tied"], 24)
        self.assertEqual(out["worse"], 0)
        self.assertEqual(len(out["block_means"]), 32)
        self.assertEqual(out["improving_blocks"], 20)
        self.assertAlmostEqual(out["mean_delta"], -80.0 / 64.0, places=12)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        # Boundary: blocks == len and blocks == 2
        out_min = paired([3, 1], [2, 4], blocks=2)
        self.assertEqual(
            out_min,
            {
                "n": 2,
                "better": 1,
                "tied": 0,
                "worse": 1,
                "mean_delta": 1.0,
                "block_means": [-1.0, 3.0],
                "improving_blocks": 1,
            },
        )
        out_all_tied = paired([-0.0, 0.0, 5], [0.0, -0.0, 5.0], blocks=3)
        self.assertEqual(out_all_tied["tied"], 3)
        self.assertEqual(out_all_tied["improving_blocks"], 0)
        self.assertEqual(out_all_tied["mean_delta"], 0.0)
        self.assertEqual(math.copysign(1.0, out_all_tied["mean_delta"]), 1.0)
        self.assertTrue(all(math.copysign(1.0, v) == 1.0 for v in out_all_tied["block_means"]))

    def test_precision_large_integers_and_extreme_floats(self) -> None:
        big = 10**20
        out = paired([big, big], [big, big + 1], blocks=2)
        self.assertEqual((out["better"], out["tied"], out["worse"]), (0, 1, 1))
        self.assertEqual(out["mean_delta"], 0.5)
        self.assertEqual(out["block_means"], [0.0, 1.0])
        self.assertEqual(out["improving_blocks"], 0)

        out_hi = paired([0.0, 0.0], [1e308, 1e308], blocks=2)
        self.assertEqual(out_hi["mean_delta"], 1e308)
        self.assertEqual(out_hi["block_means"], [1e308, 1e308])
        self.assertEqual(json.loads(json.dumps(out_hi, allow_nan=False)), out_hi)

    def test_strict_validation(self) -> None:
        ok = [0, 1, 2, 3]
        with self.assertRaises(TypeError):
            paired(ok, ok, 2)  # type: ignore[misc]

        for prior, cand, blocks in (
            ("0123", ok, 2),
            (ok, {0: 1}, 2),
            ((x for x in ok), ok, 2),
            (ok, None, 2),
            (ok, ok, True),
            (ok, ok, False),
            (ok, ok, 2.0),
            (ok, ok, "2"),
            (ok, ok, None),
            ([True, 1, 2, 3], ok, 2),
            (ok, [False, 1, 2, 3], 2),
            ([1 + 0j, 1, 2, 3], ok, 2),
            (ok, ["1", 1, 2, 3], 2),
            ([None, 1, 2, 3], ok, 2),
        ):
            with self.subTest(prior=prior, cand=cand, blocks=blocks), self.assertRaises(TypeError):
                paired(prior, cand, blocks=blocks)  # type: ignore[arg-type]

        for prior, cand, blocks in (
            ([], [], 2),
            ([0], [0], 2),
            ([0, 1], [0, 1, 2], 2),
            (ok, ok, 1),
            (ok, ok, 0),
            (ok, ok, -2),
            (ok, ok, 5),
            (ok, ok, 32),
            ([-1, 0, 1, 2], ok, 2),
            (ok, [0, -1e-9, 1, 2], 2),
            ([float("nan"), 0, 1, 2], ok, 2),
            (ok, [0, float("inf"), 1, 2], 2),
            ([0, float("-inf"), 1, 2], ok, 2),
            ([10**400, 0, 1, 2], ok, 2),
        ):
            with self.subTest(prior=prior, cand=cand, blocks=blocks), self.assertRaises(ValueError):
                paired(prior, cand, blocks=blocks)


class PairLossesTests(unittest.TestCase):
    def test_empty_and_default_range_pair_with_ties(self) -> None:
        self.assertEqual(pair_losses([], ()), [])

        scores = [
            [999, -50, 10, 20],       # picks col 3 -> y[3]=80, best=80 -> loss 0
            (999, 999, 10, 10),       # tie -> picks col 2 (first) -> y[2]=30, best=80 -> loss 50
            [0.0, 0.0, 2.5, 2.5],     # float tie -> picks col 2 -> y[2]=90, best=90 -> loss 0
            [0, 0, -1.2, -1.5],       # float cmp -> picks col 2 -> y[2]=-500, best=-300 -> loss 200
            [0, 0, 4, 4.0],           # int/float tie -> picks col 2 -> y[2]=40, best=40 -> loss 0
            [0, 0, 10**30, 10**30 - 1],  # large ints -> picks col 2 -> loss 10**25
        ]
        y = (
            [1000, 900, 30, 80],
            (1000, 900, 30, 80),
            [0, 0, 90, 10],
            [0, 0, -500, -300],
            [10, 20, 40, 40],
            [0, 0, -10**25, 0],
        )
        snap = copy.deepcopy((scores, y))
        got = pair_losses(scores, y)
        self.assertEqual((scores, y), snap)
        self.assertEqual(got, [0, 50, 0, 200, 0, 10**25])
        self.assertTrue(all(type(v) is int for v in got))

    def test_custom_and_reversed_column_order(self) -> None:
        scores = [[5, 5, 7, 7], [1.0, 2.0, 3.0, 4.0]]
        y = [[10, 40, 30, 80], [90, 10, 50, 20]]

        # Default (2, 3): row0 tie->col2 (loss 50); row1 col3 (loss 30)
        self.assertEqual(pair_losses(scores, y, columns=(2, 3)), [50, 30])
        # Reversed (3, 2): row0 tie->col3 (loss 0); row1 col3 (loss 30)
        self.assertEqual(pair_losses(scores, y, columns=(3, 2)), [0, 30])
        # List columns [0, 1]: row0 tie->col0 (loss 30); row1 col1 (loss 80)
        self.assertEqual(pair_losses(scores, y, columns=[0, 1]), [30, 80])
        # Reversed [1, 0]: row0 tie->col1 (loss 0); row1 col1 (loss 80)
        self.assertEqual(pair_losses(scores, y, columns=[1, 0]), [0, 80])
        # Non-adjacent (3, 0): row0 col3 (7>5, loss 0); row1 col3 (4>1, loss 70)
        self.assertEqual(pair_losses(scores, y, columns=(3, 0)), [0, 70])

    def test_end_to_end_paired_composition(self) -> None:
        n = 96
        y = [[0, 0, (i * 17) % 100, (i * 31 + 11) % 100] for i in range(n)]
        prior_scores = [[0, 0, 1, 0] for _ in range(n)]
        cand_scores = [
            [0.0, 0.0, float(row[2]), float(row[3])] if i % 3 != 0 else [0.0, 0.0, 1.0, 0.0]
            for i, row in enumerate(y)
        ]
        prior_loss = pair_losses(prior_scores, y)
        cand_loss = pair_losses(cand_scores, y)
        out = paired(prior_loss, cand_loss, blocks=32)

        self.assertEqual(out["n"], n)
        self.assertEqual(out["worse"], 0)
        self.assertGreater(out["better"], 0)
        self.assertLess(out["mean_delta"], 0.0)
        self.assertEqual(len(out["block_means"]), 32)
        self.assertGreater(out["improving_blocks"], 0)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_strict_validation(self) -> None:
        s1, y1 = [[1, 2, 3, 4]], [[10, 20, 30, 40]]
        with self.assertRaises(TypeError):
            pair_losses(s1, y1, (2, 3))  # type: ignore[misc]

        for scores, y, cols in (
            ("bad", y1, (2, 3)),
            (s1, {0: y1[0]}, (2, 3)),
            (s1, y1, {2, 3}),
            (s1, y1, "23"),
            ((r for r in s1), y1, (2, 3)),
            (["1234"], y1, (2, 3)),
            (s1, [None], (2, 3)),
            ([[True, 2, 3, 4]], y1, (2, 3)),
            ([[1, 2, False, 4]], y1, (2, 3)),
            ([[1, 2, "3", 4]], y1, (2, 3)),
            ([[1, 2, 3 + 0j, 4]], y1, (2, 3)),
            (s1, [[False, 20, 30, 40]], (2, 3)),
            (s1, [[10, 20, 30.0, 40]], (2, 3)),
            (s1, [[10, 20, True, 40]], (2, 3)),
            (s1, y1, (False, 3)),
            (s1, y1, (2, True)),
            (s1, y1, (2.0, 3)),
        ):
            with self.subTest(scores=scores, y=y, cols=cols), self.assertRaises(TypeError):
                pair_losses(scores, y, columns=cols)

        for scores, y, cols in (
            (s1, [], (2, 3)),
            (s1, y1 + y1, (2, 3)),
            ([[1, 2, 3]], y1, (2, 3)),
            ([[1, 2, 3, 4, 5]], y1, (2, 3)),
            (s1, [[10, 20, 30]], (2, 3)),
            (s1, [[10, 20, 30, 40, 50]], (2, 3)),
            (s1, y1, ()),
            (s1, y1, (2,)),
            (s1, y1, (1, 2, 3)),
            (s1, y1, (-1, 2)),
            (s1, y1, (2, 4)),
            (s1, y1, (2, 2)),
            ([], [], (0, 4)),
            ([[float("nan"), 2, 3, 4]], y1, (2, 3)),
            ([[1, 2, float("nan"), 4]], y1, (2, 3)),
            ([[1, float("inf"), 3, 4]], y1, (2, 3)),
            ([[1, 2, 3, float("-inf")]], y1, (2, 3)),
        ):
            with self.subTest(scores=scores, y=y, cols=cols), self.assertRaises(ValueError):
                pair_losses(scores, y, columns=cols)


if __name__ == "__main__":
    unittest.main()
