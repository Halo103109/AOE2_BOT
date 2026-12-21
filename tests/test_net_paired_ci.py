"""Unit tests for training.net_paired_ci."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction
import json
import math
import random
import unittest

from training.net_paired_ci import interval

_KEYS = {"groups", "group_size", "mean", "low", "high", "repeats", "seed"}


class _SubInt(int):
    pass


class _TinySeq(Sequence[float]):
    def __init__(self, items: tuple[float, ...]) -> None:
        self._items = items

    def __getitem__(self, index: int) -> float:
        return self._items[index]

    def __len__(self) -> int:
        return len(self._items)


def _reference_interval(
    gains: Sequence[float], *, group_size: int, repeats: int, seed: int
) -> dict[str, int | float]:
    n_groups = len(gains) // group_size
    group_means = [
        math.fsum(gains[i : i + group_size]) / group_size
        for i in range(0, len(gains), group_size)
    ]
    rng = random.Random(seed)
    draws = sorted(
        math.fsum(group_means[rng.randrange(n_groups)] for _ in range(n_groups))
        / n_groups
        for _ in range(repeats)
    )

    def interp(p: float) -> float:
        pos = (repeats - 1) * p
        lo = math.floor(pos)
        hi = math.ceil(pos)
        return draws[lo] + (pos - lo) * (draws[hi] - draws[lo])

    return {
        "groups": n_groups,
        "group_size": group_size,
        "mean": math.fsum(gains) / len(gains),
        "low": interp(0.025),
        "high": interp(0.975),
        "repeats": repeats,
        "seed": seed,
    }


class NetPairedCITests(unittest.TestCase):
    def test_small_sample_exact_bootstrap_and_schema(self) -> None:
        gains = [1.0, 3.0, -2.0, 0.0, 4.0, 6.0]  # group means: 2.0, -1.0, 5.0
        snapshot = list(gains)

        out = interval(gains, group_size=2, repeats=15, seed=12345)
        expected = _reference_interval(gains, group_size=2, repeats=15, seed=12345)

        self.assertEqual(gains, snapshot)
        self.assertEqual(set(out), _KEYS)
        self.assertEqual(out, expected)
        self.assertEqual(out["groups"], 3)
        self.assertEqual(out["group_size"], 2)
        self.assertEqual(out["mean"], 2.0)
        self.assertEqual(out["repeats"], 15)
        self.assertEqual(out["seed"], 12345)
        self.assertLessEqual(out["low"], out["high"])
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_defaults_and_fsum_precision(self) -> None:
        gains = [0.1] * 32 + [0.3] * 32
        out = interval(gains)
        expected = _reference_interval(gains, group_size=32, repeats=2000, seed=670041)

        self.assertEqual(out, expected)
        self.assertEqual(out["groups"], 2)
        self.assertEqual(out["group_size"], 32)
        self.assertEqual(out["repeats"], 2000)
        self.assertEqual(out["seed"], 670041)
        self.assertEqual(out["mean"], 0.2)

        # Cancellation that fails with naive sum() succeeds with math.fsum().
        cancel = [1e16, 1.0, -1e16, 1.0]
        res = interval(cancel, group_size=4, repeats=5, seed=7)
        self.assertEqual(res["mean"], 0.5)
        self.assertEqual(res["low"], 0.5)
        self.assertEqual(res["high"], 0.5)

    def test_cluster_resampling_differs_from_rowwise(self) -> None:
        # Strong within-roster correlation: 8 rosters of 32 identical rows.
        # Cluster bootstrap must yield a much wider interval than row-wise bootstrap.
        correlated = ([10.0] * 32 + [-10.0] * 32) * 4
        clustered = interval(correlated, group_size=32, repeats=2000, seed=670041)
        rowwise = interval(correlated, group_size=1, repeats=2000, seed=670041)

        self.assertEqual(clustered["groups"], 8)
        self.assertEqual(rowwise["groups"], 256)
        self.assertEqual(clustered["mean"], 0.0)
        self.assertEqual(rowwise["mean"], 0.0)
        cluster_width = clustered["high"] - clustered["low"]
        row_width = rowwise["high"] - rowwise["low"]
        self.assertGreater(cluster_width, row_width * 3.0)

        # Pure within-roster variance: every roster averages to 0.0, so whole-roster
        # resampling collapses to [0.0, 0.0] while row-wise resampling stays wide.
        balanced_rosters = ([10.0, -10.0] * 16) * 8
        bal_cluster = interval(balanced_rosters, group_size=32, repeats=500, seed=670041)
        bal_row = interval(balanced_rosters, group_size=1, repeats=500, seed=670041)

        self.assertEqual(bal_cluster["low"], 0.0)
        self.assertEqual(bal_cluster["high"], 0.0)
        self.assertLess(bal_row["low"], -0.5)
        self.assertGreater(bal_row["high"], 0.5)

    def test_boundaries_and_holdout_scale(self) -> None:
        # Single group (no artificial minimum group-count restriction).
        single = interval([1.5] * 32, group_size=32, repeats=100, seed=1)
        self.assertEqual(single["groups"], 1)
        self.assertEqual(single["mean"], 1.5)
        self.assertEqual(single["low"], 1.5)
        self.assertEqual(single["high"], 1.5)

        # Single element, single repeat.
        tiny = interval([-0.0], group_size=1, repeats=1, seed=0)
        self.assertEqual(tiny["groups"], 1)
        self.assertEqual(tiny["mean"], 0.0)
        self.assertEqual(tiny["low"], 0.0)
        self.assertEqual(tiny["high"], 0.0)
        self.assertEqual(math.copysign(1.0, tiny["mean"]), 1.0)
        self.assertEqual(math.copysign(1.0, tiny["low"]), 1.0)
        self.assertEqual(math.copysign(1.0, tiny["high"]), 1.0)

        # repeats=2 verifies exact fractional linear interpolation at 0.025 and 0.975.
        # For seed=0 on [0.0, 10.0], the two sorted bootstrap means are 5.0 and 10.0.
        two_reps = interval([0.0, 10.0], group_size=1, repeats=2, seed=0)
        self.assertEqual(two_reps["low"], 5.125)
        self.assertEqual(two_reps["high"], 9.875)
        self.assertEqual(two_reps, _reference_interval([0.0, 10.0], group_size=1, repeats=2, seed=0))

        # Extreme finite floats do not overflow to inf.
        huge = interval([1e308, 1e308, -1e308, -1e308], group_size=2, repeats=20, seed=9)
        self.assertEqual(huge["mean"], 0.0)
        self.assertTrue(math.isfinite(huge["low"]))
        self.assertTrue(math.isfinite(huge["high"]))
        self.assertEqual(json.loads(json.dumps(huge, allow_nan=False)), huge)

        # Tuple, range, Fraction, custom Sequence, and negative seed are supported.
        self.assertEqual(
            interval((1, 3, 5, 7), group_size=2, repeats=25, seed=-42),
            interval(range(1, 8, 2), group_size=2, repeats=25, seed=-42),
        )
        self.assertEqual(
            interval([Fraction(1, 2), Fraction(3, 2)], group_size=2, repeats=5, seed=0)["mean"],
            1.0,
        )
        custom = interval(_TinySeq((2.0, 4.0, 6.0, 8.0)), group_size=2, repeats=10, seed=3)
        self.assertEqual(custom["groups"], 2)
        self.assertEqual(custom["mean"], 5.0)

        # Holdout scale from docs/net-choice.md: 512 rosters * 32 = 16,384 gains.
        holdout = [float((i // 32) - 255) for i in range(512 * 32)]
        res = interval(holdout)
        self.assertEqual(res["groups"], 512)
        self.assertEqual(res["group_size"], 32)
        self.assertEqual(res["repeats"], 2000)
        self.assertEqual(res["seed"], 670041)
        self.assertLess(res["low"], res["mean"])
        self.assertGreater(res["high"], res["mean"])

    def test_reproducibility_and_within_group_order_invariance(self) -> None:
        gains = [float((i * 7) % 19 - 9) for i in range(12 * 4)]
        first = interval(gains, group_size=4, repeats=200, seed=670041)
        second = interval(gains, group_size=4, repeats=200, seed=670041)
        self.assertEqual(first, second)

        other_seed = interval(gains, group_size=4, repeats=200, seed=670042)
        self.assertEqual(other_seed["mean"], first["mean"])
        self.assertNotEqual(
            (other_seed["low"], other_seed["high"]), (first["low"], first["high"])
        )

        # Reversing order within each group leaves every group mean unchanged.
        reordered_within = [
            x
            for i in range(0, len(gains), 4)
            for x in reversed(gains[i : i + 4])
        ]
        self.assertEqual(
            interval(reordered_within, group_size=4, repeats=200, seed=670041),
            first,
        )

    def test_invalid_inputs_rejected(self) -> None:
        # Keyword-only options.
        with self.assertRaises(TypeError):
            interval([1.0, 2.0], 2)  # type: ignore[misc]

        # Non-sequence containers.
        for bad_seq in (
            None,
            1,
            "12",
            b"12",
            bytearray(b"12"),
            memoryview(b"12"),
            {1.0, 2.0},
            {0: 1.0},
            (x for x in (1.0, 2.0)),
        ):
            with self.subTest(bad_seq=bad_seq):
                with self.assertRaises(TypeError):
                    interval(bad_seq, group_size=1)  # type: ignore[arg-type]

        # Empty or incomplete grouping.
        for bad_gains, gsize in (([], 1), ((), 32), ([1.0] * 31, 32), ([1.0] * 33, 32), ([1.0, 2.0, 3.0], 2)):
            with self.subTest(n=len(bad_gains), group_size=gsize):
                with self.assertRaises(ValueError):
                    interval(bad_gains, group_size=gsize)

        # Non-finite or overflow element values.
        for bad_val in (math.nan, math.inf, -math.inf, 10**400, -(10**400)):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    interval([1.0, bad_val], group_size=2)

        # Illegal element types including bool.
        for bad_type in (True, False, "1.0", None, 1 + 0j, Decimal("1.0"), [1.0]):
            with self.subTest(bad_type=bad_type):
                with self.assertRaises(TypeError):
                    interval([1.0, bad_type], group_size=2)  # type: ignore[list-item]

        # Invalid group_size.
        for bad_gsize in (0, -1, -32):
            with self.subTest(bad_gsize=bad_gsize):
                with self.assertRaises(ValueError):
                    interval([1.0, 2.0], group_size=bad_gsize)
        for bad_gsize_t in (True, False, 2.0, "2", None, _SubInt(2)):
            with self.subTest(bad_gsize_t=bad_gsize_t):
                with self.assertRaises(TypeError):
                    interval([1.0, 2.0], group_size=bad_gsize_t)  # type: ignore[arg-type]

        # Invalid repeats.
        for bad_reps in (0, -1, -2000):
            with self.subTest(bad_reps=bad_reps):
                with self.assertRaises(ValueError):
                    interval([1.0, 2.0], group_size=2, repeats=bad_reps)
        for bad_reps_t in (True, False, 10.0, "10", None, _SubInt(10)):
            with self.subTest(bad_reps_t=bad_reps_t):
                with self.assertRaises(TypeError):
                    interval([1.0, 2.0], group_size=2, repeats=bad_reps_t)  # type: ignore[arg-type]

        # Invalid seed.
        for bad_seed in (True, False, 1.5, "670041", None, _SubInt(1)):
            with self.subTest(bad_seed=bad_seed):
                with self.assertRaises(TypeError):
                    interval([1.0, 2.0], group_size=2, seed=bad_seed)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
