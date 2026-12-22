"""Unit tests for tools.net_eco_pairs (synthetic paired rows only)."""

from __future__ import annotations

import copy
import math
import random
import unittest

from tools.net_eco_pairs import _quantile, summarize


def _row(
    seed: int,
    slot: int,
    arm: str,
    metrics: dict[str, object],
    **extra: object,
) -> dict[str, object]:
    return {"seed": seed, "slot": slot, "arm": arm, "metrics": metrics, **extra}


def _paired_rows() -> list[dict[str, object]]:
    """Multi-seed, multi-slot dataset with extra arms and linear metric coupling."""
    spec = [
        (10, 1, 0.0, 1.0, 20.0, 26.0),
        (10, 2, 1.0, 1.0, 24.0, 26.0),
        (20, 3, 0.0, 0.0, 18.0, 22.0),
        (20, 7, 1.0, 0.0, 22.0, 18.0),
        (30, 1, 0.0, 1.0, 30.0, 38.0),
        (40, 2, 1.0, 1.0, 15.0, 21.0),
        (40, 4, 0.0, 1.0, 25.0, 27.0),
        (50, 1, 0.5, 0.5, 19.0, 17.0),
    ]
    rows: list[dict[str, object]] = []
    for seed, slot, b_win, d_win, b_vil, d_vil in spec:
        # shifted_vil always has delta = 2 * vil_delta + 5 to verify shared bootstrap draws.
        rows.append(_row(seed, slot, "B", {
            "win": b_win, "vills": b_vil, "shifted": 10.0,
        }, map="arabia"))
        rows.append(_row(seed, slot, "D", {
            "win": d_win, "vills": d_vil, "shifted": 10.0 + 2.0 * (d_vil - b_vil) + 5.0,
        }, map="arabia", note="extra"))
    # Ignored arms with different seeds, slots, and metrics.
    rows.append(_row(99, 1, "A", {"win": 0.0}))
    rows.append(_row(10, 1, "C", {"other": 123.0}))
    return rows


class NetEcoPairsTests(unittest.TestCase):
    def test_slot_averaging_equal_seed_weights_and_arbitrary_slots(self) -> None:
        # Seed 1 has 2 slots (mean B=15, D=18, delta=3); seed 2 has 1 slot (B=0, D=10, delta=10).
        rows = [
            _row(1, 2, "B", {"score": 10}),
            _row(1, 2, "D", {"score": 14}),
            _row(1, 9, "B", {"score": 20}),
            _row(1, 9, "D", {"score": 22}),
            _row(2, 5, "B", {"score": 0}),
            _row(2, 5, "D", {"score": 10}),
        ]
        got = summarize(rows, draws=100, seed=11)
        self.assertEqual(got["n_seeds"], 2)
        self.assertEqual(got["n_pairs"], 3)
        self.assertEqual(got["baseline"], "B")
        self.assertEqual(got["treatment"], "D")
        score = got["metrics"]["score"]
        self.assertEqual(score["control"], 7.5)
        self.assertEqual(score["mean"], 14.0)
        self.assertEqual(score["delta"], 6.5)
        self.assertGreaterEqual(score["lo"], 3.0)
        self.assertLessEqual(score["hi"], 10.0)
        self.assertLess(score["lo"], score["hi"])
        for val in score.values():
            self.assertIs(type(val), float)

    def test_defaults_and_negative_zero_normalization(self) -> None:
        rows = [
            _row(0, 1, "B", {"z": -0.0}),
            _row(0, 1, "D", {"z": -0.0}),
            _row(-3, 1, "B", {"z": 0}),
            _row(-3, 1, "D", {"z": 0}),
        ]
        got = summarize(rows)
        self.assertEqual(got, {
            "n_seeds": 2,
            "n_pairs": 2,
            "baseline": "B",
            "treatment": "D",
            "metrics": {"z": {"control": 0.0, "mean": 0.0, "delta": 0.0, "lo": 0.0, "hi": 0.0}},
        })
        self.assertEqual(got, summarize(rows, baseline="B", treatment="D", draws=2000, seed=80))
        for val in got["metrics"]["z"].values():
            self.assertEqual(math.copysign(1.0, val), 1.0)

    def test_whole_seed_resampling_cancels_within_seed_slot_swing(self) -> None:
        # Every seed has slot deltas +10 and -10, so seed-level delta is identically 0.
        rows = []
        for s in (1, 2, 3, 4):
            rows.extend([
                _row(s, 1, "B", {"m": 10.0}),
                _row(s, 1, "D", {"m": 20.0}),
                _row(s, 2, "B", {"m": 20.0}),
                _row(s, 2, "D", {"m": 10.0}),
            ])
        got = summarize(rows, draws=200)
        self.assertEqual(got["n_seeds"], 4)
        self.assertEqual(got["n_pairs"], 8)
        self.assertEqual(got["metrics"]["m"], {
            "control": 15.0, "mean": 15.0, "delta": 0.0, "lo": 0.0, "hi": 0.0,
        })

    def test_matches_independent_bootstrap_and_shares_indices(self) -> None:
        rows = _paired_rows()
        draws, rng_seed = 41, 17
        got = summarize(rows, draws=draws, seed=rng_seed)
        self.assertEqual(got["n_seeds"], 5)
        self.assertEqual(got["n_pairs"], 8)

        # Per-seed mean deltas for vills in sorted seed order (10, 20, 30, 40, 50):
        # 10: mean(6, 2)=4; 20: mean(4, -4)=0; 30: 8; 40: mean(6, 2)=4; 50: -2.
        seed_deltas = [4.0, 0.0, 8.0, 4.0, -2.0]
        rng = random.Random(rng_seed)
        means = sorted(
            sum(rng.choices(seed_deltas, k=len(seed_deltas))) / len(seed_deltas)
            for _ in range(draws)
        )
        # 40 * 0.025 = 1, 40 * 0.975 = 39.
        vills = got["metrics"]["vills"]
        self.assertAlmostEqual(vills["delta"], sum(seed_deltas) / len(seed_deltas))
        self.assertAlmostEqual(vills["lo"], means[1])
        self.assertAlmostEqual(vills["hi"], means[39])

        # Shared draw indices preserve the exact affine relationship across metrics.
        shifted = got["metrics"]["shifted"]
        self.assertAlmostEqual(shifted["delta"], 2.0 * vills["delta"] + 5.0)
        self.assertAlmostEqual(shifted["lo"], 2.0 * vills["lo"] + 5.0)
        self.assertAlmostEqual(shifted["hi"], 2.0 * vills["hi"] + 5.0)

    def test_reproducible_order_independent_pure_and_custom_arms(self) -> None:
        rows = _paired_rows()
        before = copy.deepcopy(rows)
        state = random.getstate()
        expected = summarize(rows, draws=150)
        self.assertEqual(rows, before)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(summarize(rows, draws=150, seed=80), expected)
        self.assertNotEqual(summarize(rows, draws=150, seed=81), expected)

        shuffled = [
            {**row, "metrics": dict(reversed(row["metrics"].items())), "tag": i}
            for i, row in enumerate(reversed(rows))
        ]
        self.assertEqual(summarize(shuffled, draws=150), expected)

        # Reversing baseline/treatment negates delta and swaps/negates interval bounds.
        swapped = summarize(rows, baseline="D", treatment="B", draws=150)
        self.assertEqual(swapped["baseline"], "D")
        self.assertEqual(swapped["treatment"], "B")
        for name, orig in expected["metrics"].items():
            rev = swapped["metrics"][name]
            self.assertAlmostEqual(rev["control"], orig["mean"])
            self.assertAlmostEqual(rev["mean"], orig["control"])
            self.assertAlmostEqual(rev["delta"], -orig["delta"])
            self.assertAlmostEqual(rev["lo"], -orig["hi"])
            self.assertAlmostEqual(rev["hi"], -orig["lo"])

    def test_quantile_linear_interpolation(self) -> None:
        self.assertAlmostEqual(_quantile([0.0, 10.0, 30.0], 0.025), 0.5)
        self.assertAlmostEqual(_quantile([0.0, 10.0, 30.0], 0.975), 29.0)
        self.assertEqual(_quantile([4.0], 0.975), 4.0)

    def test_rejects_missing_arm_duplicate_and_single_seed(self) -> None:
        base = [
            _row(1, 1, "B", {"m": 1}), _row(1, 1, "D", {"m": 2}),
            _row(2, 1, "B", {"m": 3}), _row(2, 1, "D", {"m": 4}),
        ]
        # Missing treatment on (2, 1) and missing baseline on (2, 1).
        with self.assertRaises(ValueError):
            summarize(base[:-1], draws=1)
        with self.assertRaises(ValueError):
            summarize(base[:2] + [base[3]], draws=1)
        # Extra unmatched slot on one arm.
        with self.assertRaises(ValueError):
            summarize(base + [_row(2, 2, "B", {"m": 5})], draws=1)
        # Duplicate (seed, slot, arm).
        with self.assertRaises(ValueError):
            summarize(base + [_row(1, 1, "B", {"m": 1})], draws=1)
        # Only one seed, even with multiple paired slots.
        one_seed = [
            _row(1, 1, "B", {"m": 1}), _row(1, 1, "D", {"m": 2}),
            _row(1, 2, "B", {"m": 3}), _row(1, 2, "D", {"m": 4}),
        ]
        with self.assertRaises(ValueError):
            summarize(one_seed, draws=1)
        # Only ignored arms present -> empty selection.
        with self.assertRaises(ValueError):
            summarize([_row(1, 1, "A", {"m": 1}), _row(2, 1, "C", {"m": 2})], draws=1)

    def test_rejects_mismatched_metrics_bad_numbers_and_bad_options(self) -> None:
        valid = [
            _row(1, 1, "B", {"a": 1.0}), _row(1, 1, "D", {"a": 2.0}),
            _row(2, 1, "B", {"a": 3.0}), _row(2, 1, "D", {"a": 4.0}),
        ]
        # Mismatched / empty / invalid metric dicts.
        for bad_metrics in ({}, [], {"b": 1.0}, {"a": 1.0, "b": 2.0}, {"": 1.0}, {1: 1.0}):
            with self.subTest(metrics=bad_metrics), self.assertRaises(ValueError):
                summarize(valid[:-1] + [_row(2, 1, "D", bad_metrics)], draws=1)

        # Illegal numeric values and overflow.
        for bad_val in (True, False, float("nan"), float("inf"), float("-inf"), 10**400, "1", None):
            with self.subTest(value=bad_val), self.assertRaises(ValueError):
                summarize(valid[:-1] + [_row(2, 1, "D", {"a": bad_val})], draws=1)
        with self.assertRaises(ValueError):
            summarize([
                _row(1, 1, "B", {"a": -1e308}), _row(1, 1, "D", {"a": 1e308}),
                _row(2, 1, "B", {"a": 0.0}), _row(2, 1, "D", {"a": 0.0}),
            ], draws=1)
        with self.assertRaises(ValueError):
            summarize([
                _row(1, 1, "B", {"a": 1e308}), _row(1, 1, "D", {"a": 1e308}),
                _row(2, 1, "B", {"a": 1e308}), _row(2, 1, "D", {"a": 1e308}),
            ], draws=1)

        # Bad container, row types, seed/slot/arm fields, and options.
        for bad_rows in (None, [], tuple(valid), [None]):
            with self.subTest(rows=bad_rows), self.assertRaises(ValueError):
                summarize(bad_rows)  # type: ignore[arg-type]
        for bad_slot in (0, -1, True, 1.0, "1", None):
            with self.subTest(slot=bad_slot), self.assertRaises(ValueError):
                summarize(valid[:-1] + [_row(2, bad_slot, "D", {"a": 4.0})], draws=1)
        for bad_seed in (True, 1.5, "2", None):
            with self.subTest(row_seed=bad_seed), self.assertRaises(ValueError):
                summarize(valid[:-1] + [_row(bad_seed, 1, "D", {"a": 4.0})], draws=1)
        for bad_arm in ("", " ", 1, None):
            with self.subTest(arm=bad_arm), self.assertRaises(ValueError):
                summarize(valid + [_row(3, 1, bad_arm, {"a": 1.0})], draws=1)
        for missing_field in ("seed", "slot", "arm", "metrics"):
            broken = dict(valid[-1])
            del broken[missing_field]
            with self.subTest(missing=missing_field), self.assertRaises(ValueError):
                summarize(valid[:-1] + [broken], draws=1)
        for kwargs in (
            {"baseline": ""}, {"treatment": " "}, {"baseline": "B", "treatment": "B"},
            {"draws": 0}, {"draws": -5}, {"draws": True}, {"draws": 1.5},
            {"seed": True}, {"seed": 1.5}, {"seed": None},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                summarize(valid, **kwargs)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
