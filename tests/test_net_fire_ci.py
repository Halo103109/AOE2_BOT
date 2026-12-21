"""Unit tests for training.net_fire_ci."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import json
import math
import random
import unittest

from training.net_fire_ci import interval


class _SubInt(int):
    pass


class NetFireCITests(unittest.TestCase):
    def test_hand_calculated_examples_and_schema(self) -> None:
        # seed=0, n=2, repeats=2 -> randrange(2): [1,1] (10.0), [0,1] (5.0).
        # Sorted [5.0, 10.0] -> exact linear interpolation: 5.125 and 9.875.
        pair = [0.0, 10.0]
        out = interval(pair, seed=0, repeats=2)
        self.assertIs(type(out), dict)
        self.assertEqual(pair, [0.0, 10.0])
        self.assertEqual(out, {"n": 2, "mean": 5.0, "low": 5.125, "high": 9.875, "repeats": 2, "seed": 0})
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        # seed=7, n=4, repeats=5 -> sorted means [1.5, 2.5, 2.5, 2.5, 4.0]; pos 0.1 & 3.9.
        res = interval([0.0, 2.0, 6.0, 8.0], seed=7, repeats=5)
        self.assertEqual((res["n"], res["mean"], res["repeats"], res["seed"]), (4, 4.0, 5, 7))
        self.assertAlmostEqual(res["low"], 1.6, places=12)
        self.assertAlmostEqual(res["high"], 3.85, places=12)

    def test_defaults_determinism_and_seed_sensitivity(self) -> None:
        gains = [0.05, -0.02, 0.14, 0.08, 0.01, 0.19, -0.04, 0.11]
        first = interval(gains)
        self.assertEqual(first, interval(gains))
        self.assertEqual((first["n"], first["repeats"], first["seed"]), (8, 2000, 680321))
        self.assertLess(first["low"], first["mean"])
        self.assertGreater(first["high"], first["mean"])

        rng = random.Random(680321)
        draws = sorted(math.fsum(gains[rng.randrange(8)] for _ in range(8)) / 8 for _ in range(2000))
        for key, p in (("low", 0.025), ("high", 0.975)):
            pos = 1999 * p
            lo = math.floor(pos)
            self.assertEqual(first[key], draws[lo] + (pos - lo) * (draws[lo + 1] - draws[lo]))

        other = interval(gains, seed=680322)
        self.assertEqual(other["mean"], first["mean"])
        self.assertNotEqual((other["low"], other["high"]), (first["low"], first["high"]))

    def test_precision_boundaries_and_sequence_types(self) -> None:
        self.assertEqual(interval([1e16, 1.0, -1e16, 1.0], seed=1, repeats=20)["mean"], 0.5)

        tiny = interval([-0.0], seed=0, repeats=1)
        self.assertEqual(tiny, {"n": 1, "mean": 0.0, "low": 0.0, "high": 0.0, "repeats": 1, "seed": 0})
        for key in ("mean", "low", "high"):
            self.assertEqual(math.copysign(1.0, tiny[key]), 1.0)

        huge = interval([1e308, 1e308, -1e308, -1e308], seed=9, repeats=20)
        self.assertEqual(huge["mean"], 0.0)
        self.assertTrue(math.isfinite(huge["low"]) and math.isfinite(huge["high"]))
        self.assertEqual(json.loads(json.dumps(huge, allow_nan=False)), huge)

        self.assertEqual(
            interval((1, 3, 5), seed=-42, repeats=15),
            interval(range(1, 6, 2), seed=-42, repeats=15),
        )
        self.assertEqual(interval([Fraction(1, 2), Fraction(3, 2)], repeats=5)["mean"], 1.0)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            interval([1.0], 7)  # type: ignore[misc]
        for bad in (None, 1, "12", b"12", bytearray(b"12"), memoryview(b"12"), {1.0}, {0: 1.0}, (x for x in (1.0,))):
            with self.assertRaises(TypeError):
                interval(bad)  # type: ignore[arg-type]
        for empty in ([], ()):
            with self.assertRaises(ValueError):
                interval(empty)
        for bad in (True, False, "1.0", None, 1 + 0j, Decimal("1.0"), [1.0]):
            with self.assertRaises(TypeError):
                interval([1.0, bad])  # type: ignore[list-item]
        for bad in (math.nan, math.inf, -math.inf, 10**400, -(10**400)):
            with self.assertRaises(ValueError):
                interval([1.0, bad])
        for bad in (True, False, 1.5, "7", None, _SubInt(7)):
            with self.assertRaises(TypeError):
                interval([1.0], seed=bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                interval([1.0], repeats=bad)  # type: ignore[arg-type]
        for bad in (0, -1, -2000):
            with self.assertRaises(ValueError):
                interval([1.0], repeats=bad)


if __name__ == "__main__":
    unittest.main()
