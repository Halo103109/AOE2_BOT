"""Unit tests for training.net_danger."""

from __future__ import annotations

import copy
from fractions import Fraction
import json
import math
import random
import unittest

from training.net_danger import summarize

_KEYS = {
    "mean",
    "sd",
    "minimum",
    "maximum",
    "loss_saved",
    "damage_forgone",
    "stable",
    "direction",
}


def _row(
    seed: int,
    reverse: bool,
    stay_loss: float,
    stay_dealt: float,
    leave_loss: float,
    leave_dealt: float,
) -> dict[str, object]:
    return {
        "seed": seed,
        "reverse": reverse,
        "stay": {"loss": stay_loss, "dealt": stay_dealt},
        "leave": {"loss": leave_loss, "dealt": leave_dealt},
    }


def _from_seed_deltas(
    deltas_per_seed: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    cost: float = 1000.0,
) -> list[dict[str, object]]:
    """Build 6 valid rows whose per-direction deltas match deltas_per_seed."""
    rows: list[dict[str, object]] = []
    for seed, (d_fwd, d_rev) in enumerate(deltas_per_seed, start=1):
        for reverse, delta in ((False, d_fwd), (True, d_rev)):
            if delta >= 0:
                rows.append(_row(seed, reverse, delta * cost, 0.0, 0.0, 0.0))
            else:
                rows.append(_row(seed, reverse, 0.0, -delta * cost, 0.0, 0.0))
    return rows


class NetDangerTests(unittest.TestCase):
    def test_exact_aggregation_schema_and_normalization(self) -> None:
        samples = [
            _row(11, False, 400, 300, 100, 100),  # ls=0.3, df=0.2, delta=0.1
            _row(11, True, 500, 300, 100, 100),   # ls=0.4, df=0.2, delta=0.2 -> seed 0.15
            _row(22, False, 200, 100, 100, 100),  # ls=0.1, df=0.0, delta=0.1
            _row(22, True, 300, 200, 0, 100),     # ls=0.3, df=0.1, delta=0.2 -> seed 0.15
            _row(33, False, 600, 200, 100, 0),    # ls=0.5, df=0.2, delta=0.3
            _row(33, True, 600, 100, 0, 100),     # ls=0.6, df=0.0, delta=0.6 -> seed 0.45
        ]
        snapshot = copy.deepcopy(samples)

        out = summarize(samples, 1000)

        self.assertEqual(samples, snapshot)
        self.assertIs(type(out), dict)
        self.assertEqual(set(out), _KEYS)
        self.assertIs(type(out["stable"]), bool)
        self.assertIs(type(out["direction"]), int)
        self.assertAlmostEqual(out["mean"], 0.25, places=15)
        self.assertAlmostEqual(out["sd"], math.sqrt(0.03), places=15)
        # minimum and maximum reflect the 3 seed means (0.15, 0.45), not raw rows (0.1, 0.6).
        self.assertAlmostEqual(out["minimum"], 0.15, places=15)
        self.assertAlmostEqual(out["maximum"], 0.45, places=15)
        self.assertAlmostEqual(out["loss_saved"], 1.10 / 3.0, places=15)
        self.assertAlmostEqual(out["damage_forgone"], 0.35 / 3.0, places=15)
        self.assertAlmostEqual(
            out["loss_saved"] - out["damage_forgone"], out["mean"], places=15
        )
        self.assertTrue(out["stable"])
        self.assertEqual(out["direction"], 1)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        # Scaling invariance: scaling all resources and cost preserves every metric.
        scale = 2.5
        scaled = [
            _row(
                row["seed"],
                row["reverse"],
                row["stay"]["loss"] * scale,
                row["stay"]["dealt"] * scale,
                row["leave"]["loss"] * scale,
                row["leave"]["dealt"] * scale,
            )
            for row in samples
        ]
        self.assertEqual(summarize(scaled, 1000 * scale), out)

        # Generator input and extra metadata keys are accepted.
        tagged = ({**row, "roster": "archers"} for row in samples)
        self.assertEqual(summarize(tagged, 1000), out)

    def test_order_independence(self) -> None:
        base = [
            _row(7, False, 120, 45, 30, 15),
            _row(7, True, 90, 60, 20, 10),
            _row(19, False, 200, 180, 50, 25),
            _row(19, True, 160, 110, 40, 35),
            _row(53, False, 80, 95, 10, 5),
            _row(53, True, 140, 75, 25, 20),
        ]
        expected = summarize(base, 400)

        self.assertEqual(summarize(list(reversed(base)), 400), expected)
        rng = random.Random(2026)
        for _ in range(24):
            shuffled = list(base)
            rng.shuffle(shuffled)
            self.assertEqual(summarize(shuffled, 400), expected)

    def test_stability_and_direction_thresholds(self) -> None:
        # All 3 seed means strictly below -0.03 -> stable=True, direction=-1.
        neg_clear = summarize(
            _from_seed_deltas(((-0.04, -0.06), (-0.10, -0.02), (-0.05, -0.05))),
            1000.0,
        )
        self.assertTrue(neg_clear["stable"])
        self.assertEqual(neg_clear["direction"], -1)
        self.assertAlmostEqual(neg_clear["mean"], -0.16 / 3.0, places=15)

        # Exact boundary at +0.03 and -0.03 does not trigger direction (+/-1).
        pos_edge = summarize(
            _from_seed_deltas(((0.03, 0.03), (0.05, 0.05), (0.08, 0.08))),
            1000.0,
        )
        self.assertTrue(pos_edge["stable"])
        self.assertEqual(pos_edge["direction"], 0)

        neg_edge = summarize(
            _from_seed_deltas(((-0.03, -0.03), (-0.05, -0.05), (-0.08, -0.08))),
            1000.0,
        )
        self.assertTrue(neg_edge["stable"])
        self.assertEqual(neg_edge["direction"], 0)

        # Positive but below threshold -> stable=True, direction=0.
        weak_pos = summarize(
            _from_seed_deltas(((0.01, 0.01), (0.02, 0.02), (0.04, 0.04))),
            1000.0,
        )
        self.assertTrue(weak_pos["stable"])
        self.assertEqual(weak_pos["direction"], 0)

        # Any zero seed mean breaks strict sign stability and avoids -0.0.
        with_zero = summarize(
            _from_seed_deltas(((0.0, 0.0), (0.1, 0.1), (0.2, 0.2))),
            1000.0,
        )
        self.assertFalse(with_zero["stable"])
        self.assertEqual(with_zero["direction"], 0)

        all_zero = summarize(
            _from_seed_deltas(((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))),
            1000.0,
        )
        self.assertFalse(all_zero["stable"])
        self.assertEqual(all_zero["direction"], 0)
        for key in ("mean", "sd", "minimum", "maximum", "loss_saved", "damage_forgone"):
            self.assertEqual(all_zero[key], 0.0)
            self.assertEqual(math.copysign(1.0, all_zero[key]), 1.0)

        # Mixed seed signs -> stable=False, direction=0.
        mixed = summarize(
            _from_seed_deltas(((-0.05, -0.05), (0.10, 0.10), (0.20, 0.20))),
            1000.0,
        )
        self.assertFalse(mixed["stable"])
        self.assertEqual(mixed["direction"], 0)

        # Direction averaging happens before stability/direction check:
        # within-seed opposite signs average to +0.04 > 0.03.
        paired_cancel = summarize(
            _from_seed_deltas(((-0.02, 0.10), (0.05, 0.05), (0.06, 0.04))),
            1000.0,
        )
        self.assertTrue(paired_cancel["stable"])
        self.assertEqual(paired_cancel["direction"], 1)
        self.assertAlmostEqual(paired_cancel["minimum"], 0.04, places=15)

    def test_domain_bounds_loss_and_dealt(self) -> None:
        # Own loss may equal cost; enemy dealt may exceed cost; negative loss_saved/damage_forgone allowed.
        samples = [
            _row(1, False, 100, 350, 100, 200),  # ls=0.0, df=1.5, delta=-1.5
            _row(1, True, 50, 250, 100, 400),    # ls=-0.5, df=-1.5, delta=1.0 -> seed -0.25
            _row(2, False, 100, 500, 0, 50),     # ls=1.0, df=4.5, delta=-3.5
            _row(2, True, 0, 300, 100, 200),     # ls=-1.0, df=1.0, delta=-2.0 -> seed -2.75
            _row(3, False, 100, 200, 50, 250),   # ls=0.5, df=-0.5, delta=1.0
            _row(3, True, 80, 180, 100, 50),     # ls=-0.2, df=1.3, delta=-1.5 -> seed -0.25
        ]
        out = summarize(samples, Fraction(100, 1))
        self.assertAlmostEqual(out["minimum"], -2.75, places=15)
        self.assertAlmostEqual(out["maximum"], -0.25, places=15)
        self.assertTrue(out["stable"])
        self.assertEqual(out["direction"], -1)
        self.assertAlmostEqual(
            out["loss_saved"] - out["damage_forgone"], out["mean"], places=15
        )

        # Own loss exceeding cost is rejected on either stay or leave.
        bad_stay = copy.deepcopy(samples)
        bad_stay[0]["stay"]["loss"] = 100.01
        with self.assertRaises(ValueError):
            summarize(bad_stay, 100)

        bad_leave = copy.deepcopy(samples)
        bad_leave[0]["leave"]["loss"] = 101
        with self.assertRaises(ValueError):
            summarize(bad_leave, 100)

        # Exact int comparison prevents float rounding bypass when loss == cost + 1.
        huge_cost = 10**20
        huge_rows = [
            _row(s, rev, huge_cost, 0, 0, 0)
            for s in (1, 2, 3)
            for rev in (False, True)
        ]
        huge_rows[0]["stay"]["loss"] = huge_cost + 1
        with self.assertRaises(ValueError):
            summarize(huge_rows, huge_cost)

    def test_rejects_duplicates_and_unpaired_directions(self) -> None:
        valid = _from_seed_deltas(((0.1, 0.1), (0.2, 0.2), (0.3, 0.3)))

        # Duplicate (seed, reverse) replacing its partner (still 6 rows).
        dup_six = copy.deepcopy(valid)
        dup_six[1]["reverse"] = False
        with self.assertRaises(ValueError):
            summarize(dup_six, 1000)

        # Extra duplicate row (7 rows).
        with self.assertRaises(ValueError):
            summarize([*valid, copy.deepcopy(valid[0])], 1000)

        # Missing one direction (5 rows).
        with self.assertRaises(ValueError):
            summarize(valid[:-1], 1000)

        # 6 rows spanning 4 seeds where two seeds are unpaired.
        four_seeds_unpaired = [
            *valid[:4],
            _row(3, False, 100, 0, 0, 0),
            _row(4, True, 100, 0, 0, 0),
        ]
        with self.assertRaises(ValueError):
            summarize(four_seeds_unpaired, 1000)

        # Wrong seed count (0, 2, or 4 complete seeds).
        with self.assertRaises(ValueError):
            summarize([], 1000)
        with self.assertRaises(ValueError):
            summarize(valid[:4], 1000)
        with self.assertRaises(ValueError):
            summarize(
                [*valid, _row(4, False, 100, 0, 0, 0), _row(4, True, 100, 0, 0, 0)],
                1000,
            )

    def test_rejects_invalid_types_and_values(self) -> None:
        valid = _from_seed_deltas(((0.1, 0.1), (0.2, 0.2), (0.3, 0.3)))

        # Invalid cost.
        for bad_cost in (0, -100, math.nan, math.inf, -math.inf, 10**400):
            with self.subTest(bad_cost=bad_cost):
                with self.assertRaises(ValueError):
                    summarize(valid, bad_cost)
        for bad_cost_t in (True, False, "1000", None):
            with self.subTest(bad_cost_t=bad_cost_t):
                with self.assertRaises(TypeError):
                    summarize(valid, bad_cost_t)  # type: ignore[arg-type]

        # Invalid samples container.
        for bad_samples in (None, 123, "samples", b"samples", valid[0]):
            with self.subTest(bad_samples=bad_samples):
                with self.assertRaises(TypeError):
                    summarize(bad_samples, 1000)  # type: ignore[arg-type]

        # Non-mapping row or branch.
        bad_row = list(valid)
        bad_row[0] = [1, False]  # type: ignore[assignment]
        with self.assertRaises(TypeError):
            summarize(bad_row, 1000)

        for branch in ("stay", "leave"):
            mutated = copy.deepcopy(valid)
            mutated[0][branch] = [0, 0]
            with self.assertRaises(TypeError):
                summarize(mutated, 1000)

        # Missing required fields.
        for key in ("seed", "reverse", "stay", "leave"):
            mutated = copy.deepcopy(valid)
            del mutated[0][key]
            with self.assertRaises(ValueError):
                summarize(mutated, 1000)
        for branch in ("stay", "leave"):
            for key in ("loss", "dealt"):
                mutated = copy.deepcopy(valid)
                del mutated[0][branch][key]
                with self.assertRaises(ValueError):
                    summarize(mutated, 1000)

        # Invalid seed.
        for bad_seed in (0, -3):
            mutated = copy.deepcopy(valid)
            mutated[0]["seed"] = bad_seed
            with self.assertRaises(ValueError):
                summarize(mutated, 1000)
        for bad_seed_t in (True, False, 1.0, "1", None):
            mutated = copy.deepcopy(valid)
            mutated[0]["seed"] = bad_seed_t
            with self.assertRaises(TypeError):
                summarize(mutated, 1000)

        # Invalid reverse.
        for bad_rev in (0, 1, "false", None):
            mutated = copy.deepcopy(valid)
            mutated[0]["reverse"] = bad_rev
            with self.assertRaises(TypeError):
                summarize(mutated, 1000)

        # Invalid loss / dealt values and types.
        for branch in ("stay", "leave"):
            for key in ("loss", "dealt"):
                for bad_val in (-0.01, math.nan, math.inf, -math.inf):
                    mutated = copy.deepcopy(valid)
                    mutated[0][branch][key] = bad_val
                    with self.assertRaises(ValueError):
                        summarize(mutated, 1000)
                for bad_t in (True, False, "0", None):
                    mutated = copy.deepcopy(valid)
                    mutated[0][branch][key] = bad_t
                    with self.assertRaises(TypeError):
                        summarize(mutated, 1000)

        # Overflow when dealt / cost exceeds finite float range.
        overflow_rows = [
            _row(s, rev, 0.0, 1e308, 0.0, 0.0)
            for s in (1, 2, 3)
            for rev in (False, True)
        ]
        with self.assertRaises(ValueError):
            summarize(overflow_rows, 1e-308)


if __name__ == "__main__":
    unittest.main()
