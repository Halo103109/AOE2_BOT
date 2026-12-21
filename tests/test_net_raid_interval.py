"""Unit tests for training.net_raid_interval."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import json
import math
import random
import unittest

from training.net_raid_interval import paired


class _SubInt(int):
    pass


class NetRaidIntervalTests(unittest.TestCase):
    def test_exact_interpolation_schema_and_immutability(self) -> None:
        # seed=0, n=2, draws=2 -> randrange(2) picks [1, 1] then [0, 1].
        rows = [(0.0, 0.0, 20.0), (10.0, -20.0, 0.0)]
        snapshot = list(rows)
        out = paired(rows, seed=0, draws=2)

        self.assertEqual(rows, snapshot)
        self.assertEqual(set(out), {"contexts", "value", "workers", "survival"})
        self.assertEqual(out["contexts"], 2)
        self.assertEqual(out["value"], {"mean": 5.0, "low": 5.125, "high": 9.875})
        self.assertEqual(out["workers"], {"mean": -10.0, "low": -19.75, "high": -10.25})
        self.assertEqual(out["survival"], {"mean": 10.0, "low": 0.25, "high": 9.75})
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_shared_index_coupling_and_global_rng_unchanged(self) -> None:
        # Coupled columns preserve exact linear identities only with shared indices.
        rows = [(x, 2.0 * x + 1.0, -x) for x in (-3.0, 1.0, 4.0, 9.0, 12.0, -1.0)]
        random.seed(424242)
        state_before = random.getstate()
        out = paired(rows)
        self.assertEqual(random.getstate(), state_before)
        self.assertEqual(out, paired(rows))

        v, w, s = out["value"], out["workers"], out["survival"]
        self.assertAlmostEqual(w["mean"], 2.0 * v["mean"] + 1.0, places=12)
        self.assertAlmostEqual(w["low"], 2.0 * v["low"] + 1.0, places=12)
        self.assertAlmostEqual(w["high"], 2.0 * v["high"] + 1.0, places=12)
        self.assertAlmostEqual(s["mean"], -v["mean"], places=12)
        self.assertAlmostEqual(s["low"], -v["high"], places=12)
        self.assertAlmostEqual(s["high"], -v["low"], places=12)

        other = paired(rows, seed=69024)
        self.assertEqual(other["value"]["mean"], v["mean"])
        self.assertNotEqual((other["value"]["low"], other["value"]["high"]), (v["low"], v["high"]))

    def test_reference_match_precision_and_boundaries(self) -> None:
        rows = [(1.5, 0.25, -0.5), (-0.5, -0.75, 1.0), (2.0, 0.5, 0.0), (0.0, 1.0, 0.5)]
        out = paired(rows, seed=69023, draws=200)
        rng = random.Random(69023)
        boots: list[list[float]] = [[], [], []]
        for _ in range(200):
            idxs = [rng.randrange(4) for _ in range(4)]
            for j in range(3):
                boots[j].append(math.fsum(rows[i][j] for i in idxs) / 4)
        for name, boot in zip(("value", "workers", "survival"), boots):
            boot.sort()
            for key, p in (("low", 0.025), ("high", 0.975)):
                pos = 199 * p
                lo = math.floor(pos)
                self.assertEqual(out[name][key], boot[lo] + (pos - lo) * (boot[lo + 1] - boot[lo]))

        tiny = paired([(-0.0, Fraction(1, 2), -2)], seed=1, draws=1)
        self.assertEqual(tiny["contexts"], 1)
        self.assertEqual(tiny["value"], {"mean": 0.0, "low": 0.0, "high": 0.0})
        self.assertEqual(math.copysign(1.0, tiny["value"]["mean"]), 1.0)
        self.assertEqual(tiny["workers"], {"mean": 0.5, "low": 0.5, "high": 0.5})
        self.assertEqual(tiny["survival"], {"mean": -2.0, "low": -2.0, "high": -2.0})

        huge = paired(
            [(1e308, 1e16, -1e308), (1e308, 1.0, -1e308), (-1e308, -1e16, 1e308), (-1e308, 1.0, 1e308)],
            seed=9,
            draws=20,
        )
        self.assertEqual(huge["value"]["mean"], 0.0)
        self.assertEqual(huge["workers"]["mean"], 0.5)
        self.assertTrue(math.isfinite(huge["value"]["low"]) and math.isfinite(huge["survival"]["high"]))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            paired([(1.0, 2.0, 3.0)], 7)  # type: ignore[misc]
        for bad_rows in (None, 1, "abc", b"abc", {1}, (x for x in [(1, 2, 3)])):
            with self.assertRaises(TypeError):
                paired(bad_rows)  # type: ignore[arg-type]
        for empty in ([], ()):
            with self.assertRaises(ValueError):
                paired(empty)
        for bad_row in (None, 1, "123", {1, 2, 3}):
            with self.assertRaises(TypeError):
                paired([bad_row])  # type: ignore[list-item]
        for wrong_len in ((), (1.0, 2.0), (1.0, 2.0, 3.0, 4.0)):
            with self.assertRaises(ValueError):
                paired([wrong_len])
        for bad_num in (True, False, "1.0", None, 1 + 0j, Decimal("1.0")):
            with self.assertRaises(TypeError):
                paired([(bad_num, 0.0, 0.0)])  # type: ignore[list-item]
        for non_finite in (math.nan, math.inf, -math.inf, 10**400, -(10**400)):
            with self.assertRaises(ValueError):
                paired([(0.0, non_finite, 0.0)])
        for bad_int in (True, False, 1.5, "7", None, _SubInt(7)):
            with self.assertRaises(TypeError):
                paired([(1.0, 2.0, 3.0)], seed=bad_int)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                paired([(1.0, 2.0, 3.0)], draws=bad_int)  # type: ignore[arg-type]
        for non_pos in (0, -1, -2000):
            with self.assertRaises(ValueError):
                paired([(1.0, 2.0, 3.0)], draws=non_pos)


if __name__ == "__main__":
    unittest.main()
