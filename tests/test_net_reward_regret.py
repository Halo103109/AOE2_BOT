"""Unit tests for tools.net_reward_regret (synthetic rows only)."""

from __future__ import annotations

import copy
import json
import math
import unittest

from tools.net_reward_regret import summarize

RESULT_KEYS = ("rows", "total", "production", "first", "second", "optimal")


def _row(picked: object, reference: object, **extra: object) -> dict[str, object]:
    return {"picked": picked, "reference": reference, **extra}


class NetRewardRegretTests(unittest.TestCase):
    def test_normal_decomposition_and_equal_weighting(self) -> None:
        # Single row with loss in every stage: A=10, B=7, C=3, D=1.
        row1 = _row(
            "worker_attack_idle",
            {
                "army_protect_regroup": 10.0,
                "worker_regroup_protect": 7.0,
                "worker_attack_protect": 3.0,
                "worker_attack_idle": 1.0,
            },
        )
        self.assertEqual(
            summarize([row1]),
            {
                "rows": 1,
                "total": 9.0,
                "production": 3.0,
                "first": 4.0,
                "second": 2.0,
                "optimal": 0,
            },
        )

        # Row 2: optimal choice (A=B=C=D=8).
        row2 = _row(
            "save_regroup_protect",
            {
                "save_regroup_protect": 8,
                "army_attack_attack": 4,
                "worker_idle_idle": 2,
            },
        )
        # Row 3: only production loss (A=12, B=C=D=6).
        row3 = _row(
            "save_protect_attack",
            {
                "army_protect_attack": 12,
                "save_protect_attack": 6,
                "save_attack_idle": 5,
            },
        )
        # Row 4: only second-step loss (A=B=C=10, D=6).
        row4 = _row(
            "army_regroup_idle",
            {
                "army_regroup_protect": 10,
                "army_regroup_idle": 6,
                "worker_attack_attack": 1,
            },
        )
        # Totals: [9, 0, 6, 4] -> 4.75
        # Production: [3, 0, 6, 0] -> 2.25
        # First: [4, 0, 0, 0] -> 1.0
        # Second: [2, 0, 0, 4] -> 1.5
        res = summarize([row1, row2, row3, row4])
        self.assertEqual(
            res,
            {
                "rows": 4,
                "total": 4.75,
                "production": 2.25,
                "first": 1.0,
                "second": 1.5,
                "optimal": 1,
            },
        )
        self.assertAlmostEqual(
            res["total"],
            res["production"] + res["first"] + res["second"],
            places=12,
        )

    def test_missing_legal_paths_are_not_filled(self) -> None:
        rows = [
            # Single legal path: A=B=C=D=-5 -> zero regret, optimal.
            _row("save_idle_idle", {"save_idle_idle": -5.0}),
            # Subset mimicking no-troop masking where only idle postures exist
            # for save/worker, while army unlocks combat postures.
            # Picked worker_idle_idle (D=2): A=10, B=2, C=2, D=2 -> prod=8, first=0, second=0.
            _row(
                "worker_idle_idle",
                {
                    "save_idle_idle": 4.0,
                    "worker_idle_idle": 2.0,
                    "army_protect_protect": 10.0,
                },
            ),
            # Missing sibling second actions for picked (save_attack_* only has idle).
            # A=9, B=7 (save_protect_idle), C=3 (save_attack_idle), D=3 -> prod=2, first=4, second=0.
            _row(
                "save_attack_idle",
                {
                    "army_idle_idle": 9.0,
                    "save_protect_idle": 7.0,
                    "save_attack_idle": 3.0,
                },
            ),
        ]
        # Totals: [0, 8, 6] -> 14/3; prod: [0, 8, 2] -> 10/3; first: [0, 0, 4] -> 4/3; second: [0, 0, 0] -> 0
        res = summarize(rows)
        self.assertEqual(res["rows"], 3)
        self.assertEqual(res["optimal"], 1)
        self.assertAlmostEqual(res["total"], 14.0 / 3.0, places=12)
        self.assertAlmostEqual(res["production"], 10.0 / 3.0, places=12)
        self.assertAlmostEqual(res["first"], 4.0 / 3.0, places=12)
        self.assertEqual(res["second"], 0.0)

    def test_ties_across_levels_and_zero_signs(self) -> None:
        rows = [
            # Tie at A between picked and another production: optimal=1, all regrets 0.
            _row(
                "save_attack_protect",
                {
                    "save_attack_protect": 5,
                    "army_regroup_idle": 5.0,
                    "worker_protect_attack": 1,
                },
            ),
            # Tie at A with another production, and picked's production also reaches A
            # via a different second posture: A=5, B=5, C=5, D=3 -> second=2 only.
            _row(
                "save_attack_idle",
                {
                    "army_protect_protect": 5.0,
                    "save_attack_protect": 5.0,
                    "save_attack_idle": 3.0,
                },
            ),
            # Tie at B within picked's production: A=6, B=4, C=4, D=4 -> prod=2 only.
            _row(
                "worker_regroup_regroup",
                {
                    "army_attack_attack": 6.0,
                    "worker_protect_idle": 4.0,
                    "worker_regroup_regroup": 4.0,
                },
            ),
            # Signed zeros: -0.0 == 0.0 -> optimal=1 and outputs must be positive 0.0.
            _row(
                "save_idle_idle",
                {"save_idle_idle": -0.0, "worker_idle_idle": 0.0},
            ),
        ]
        res = summarize(rows)
        self.assertEqual(
            res,
            {
                "rows": 4,
                "total": 1.0,
                "production": 0.5,
                "first": 0.0,
                "second": 0.5,
                "optimal": 2,
            },
        )
        for key in ("total", "production", "first", "second"):
            self.assertGreaterEqual(res[key], 0.0)
            self.assertEqual(math.copysign(1.0, res[key]), 1.0)

        # Zero-only check specifically verifies -0.0 is normalized to +0.0.
        zero_res = summarize(
            [_row("save_idle_idle", {"save_idle_idle": -0.0, "army_idle_idle": -0.0})]
        )
        for key in ("total", "production", "first", "second"):
            self.assertEqual(zero_res[key], 0.0)
            self.assertEqual(math.copysign(1.0, zero_res[key]), 1.0)

        # Large exact integers that would collide if converted to float prematurely.
        big = summarize(
            [
                _row(
                    "save_idle_idle",
                    {"save_idle_idle": 10**18, "army_idle_idle": 10**18 + 1},
                )
            ]
        )
        self.assertEqual(big["optimal"], 0)
        self.assertEqual(big["total"], 1.0)
        self.assertEqual(big["production"], 1.0)
        self.assertEqual(big["first"], 0.0)
        self.assertEqual(big["second"], 0.0)

    def test_negative_rewards_remain_non_negative(self) -> None:
        rows = [
            # All negative: A=-1.0, B=-2.5, C=-4.0, D=-10.0
            # total=9.0, prod=1.5, first=1.5, second=6.0
            _row(
                "worker_attack_regroup",
                {
                    "army_protect_protect": -1.0,
                    "worker_protect_idle": -2.5,
                    "worker_attack_protect": -4.0,
                    "worker_attack_regroup": -10.0,
                },
            ),
            # Mixed positive/negative: A=2.5, B=-0.5, C=-0.5, D=-3.0
            # total=5.5, prod=3.0, first=0.0, second=2.5
            _row(
                "save_idle_attack",
                {
                    "army_attack_attack": 2.5,
                    "save_idle_protect": -0.5,
                    "save_idle_attack": -3.0,
                },
            ),
        ]
        res = summarize(rows)
        self.assertEqual(
            res,
            {
                "rows": 2,
                "total": 7.25,
                "production": 2.25,
                "first": 0.75,
                "second": 4.25,
                "optimal": 0,
            },
        )
        for key in ("total", "production", "first", "second"):
            self.assertGreaterEqual(res[key], 0.0)

    def test_fsum_precision_order_invariance_purity_and_json(self) -> None:
        # 8 rows of 0.25 loss plus one row of 1e16 loss: naive left-to-right sum
        # drops each 0.25 after 1e16 (ULP=2.0), whereas math.fsum sums exactly
        # to 1e16 + 2.0 and is invariant to row order.
        small_row = _row(
            "save_idle_idle",
            {"save_idle_idle": 0.0, "army_idle_idle": 0.25},
            family="quiet",
            seed=1,
        )
        big_row = _row(
            "save_idle_idle",
            {"save_idle_idle": 0.0, "army_idle_idle": 1e16},
            family="ambush",
            seed=2,
            note=None,
        )
        rows = [big_row] + [copy.deepcopy(small_row) for _ in range(8)]
        before = copy.deepcopy(rows)
        baseline = summarize(rows)
        self.assertEqual(rows, before)

        reordered = [
            {
                "picked": r["picked"],
                "reference": dict(reversed(list(r["reference"].items()))),
            }
            for r in reversed(rows)
        ]
        self.assertEqual(summarize(reordered), baseline)
        expected = (1e16 + 2.0) / 9
        self.assertEqual(baseline["total"], expected)
        self.assertEqual(baseline["production"], expected)
        self.assertEqual(baseline["first"], 0.0)
        self.assertEqual(baseline["second"], 0.0)

        # Also check 0.1 summation where naive sum drifts from exact 0.1.
        tenth_row = _row(
            "save_idle_idle",
            {"save_idle_idle": 0.0, "army_idle_idle": 0.1},
        )
        tenths = summarize([copy.deepcopy(tenth_row) for _ in range(10)])
        self.assertEqual(tenths["total"], 0.1)
        self.assertEqual(tenths["production"], 0.1)

        # Check schema, exact types, and strict JSON round-trip.
        self.assertEqual(tuple(baseline.keys()), RESULT_KEYS)
        self.assertIs(type(baseline["rows"]), int)
        self.assertIs(type(baseline["optimal"]), int)
        for key in ("total", "production", "first", "second"):
            self.assertIs(type(baseline[key]), float)
        self.assertEqual(
            json.loads(json.dumps(baseline, allow_nan=False)), baseline
        )

    def test_rejects_bad_containers_and_missing_fields(self) -> None:
        valid = _row("save_idle_idle", {"save_idle_idle": 1.0})
        for bad in (None, [], (), {}, "x", (valid,), iter([valid]), [None], [valid, []]):
            with self.subTest(rows=repr(bad)[:32]), self.assertRaises(ValueError):
                summarize(bad)  # type: ignore[arg-type]

        for bad_row in (
            {"reference": {"save_idle_idle": 1.0}},
            {"picked": "save_idle_idle"},
            _row("save_idle_idle", {}),
            _row("save_idle_idle", None),
            _row("save_idle_idle", [("save_idle_idle", 1.0)]),
        ):
            with self.subTest(bad_row=bad_row), self.assertRaises(ValueError):
                summarize([valid, bad_row])

    def test_rejects_invalid_path_formats(self) -> None:
        valid = _row("save_idle_idle", {"save_idle_idle": 1.0})
        bad_paths = (
            "",
            " ",
            "save",
            "save_idle",
            "save_idle_idle_idle",
            "save__idle_idle",
            "save-idle-idle",
            " save_idle_idle",
            "save_idle_idle ",
            "Save_idle_idle",
            "save_Idle_idle",
            "save_idle_IDLE",
            "train_idle_idle",
            "save_retreat_idle",
            "save_idle_hold",
            "attack_save_idle",
            "save_worker_idle",
            "save_idle_army",
            None,
            123,
            True,
            b"save_idle_idle",
            ("save", "idle", "idle"),
        )
        for bad_path in bad_paths:
            with self.subTest(picked=bad_path), self.assertRaises(ValueError):
                summarize([_row(bad_path, {"save_idle_idle": 1.0})])
            # Also reject malformed keys anywhere in reference, even when picked is valid.
            with self.subTest(ref_key=bad_path), self.assertRaises(ValueError):
                summarize([valid, _row("save_idle_idle", {"save_idle_idle": 1.0, bad_path: 2.0})])

    def test_rejects_non_finite_bool_non_numeric_and_overflow(self) -> None:
        valid = _row("save_idle_idle", {"save_idle_idle": 1.0})
        bad_values = (
            math.nan,
            math.inf,
            -math.inf,
            10**400,
            True,
            False,
            None,
            "1.0",
            1 + 0j,
            [1.0],
            {},
        )
        for bad_value in bad_values:
            with self.subTest(bad_value=str(bad_value)[:16]), self.assertRaises(ValueError):
                summarize([valid, _row("save_idle_idle", {"save_idle_idle": bad_value})])
            with self.subTest(other_bad_value=str(bad_value)[:16]), self.assertRaises(ValueError):
                summarize(
                    [
                        _row(
                            "save_idle_idle",
                            {"save_idle_idle": 1.0, "army_idle_idle": bad_value},
                        )
                    ]
                )

        # Overflow in per-row difference (1e308 - (-1e308) -> inf).
        with self.assertRaises(ValueError):
            summarize(
                [
                    _row(
                        "save_idle_idle",
                        {"save_idle_idle": -1e308, "army_idle_idle": 1e308},
                    )
                ]
            )

        # Overflow in fsum across rows.
        huge_diff_row = _row(
            "save_idle_idle",
            {"save_idle_idle": 0.0, "army_idle_idle": 1e308},
        )
        with self.assertRaises(ValueError):
            summarize([huge_diff_row, huge_diff_row, huge_diff_row])

    def test_rejects_picked_not_in_reference(self) -> None:
        valid = _row("save_idle_idle", {"save_idle_idle": 1.0})
        missing_pick = _row(
            "army_attack_attack",
            {"save_idle_idle": 1.0, "worker_protect_regroup": 2.0},
        )
        with self.assertRaises(ValueError):
            summarize([missing_pick])
        with self.assertRaises(ValueError):
            summarize([valid, missing_pick])


if __name__ == "__main__":
    unittest.main()
