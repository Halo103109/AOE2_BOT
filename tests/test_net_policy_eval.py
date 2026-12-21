"""Unit tests for training.net_policy_eval."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import json
import math
import unittest

from training.net_policy_eval import evaluate

_TOP_KEYS = {"n", "ties", "candidate", "baseline", "archer", "skirmisher", "change"}
_METRIC_KEYS = {"regret", "skirms", "mistakes", "worst"}
_CHANGE_KEYS = {"count", "better", "worse", "gain"}


class _SubInt(int):
    pass


class _SubFloat(float):
    pass


class NetPolicyEvalTests(unittest.TestCase):
    def test_direction_schema_and_symmetry(self) -> None:
        # Positive delta favors skirmisher (7); negative favors archer (4).
        deltas = [5.0, -3.0, 2, -6]
        predicted = [7, 4, 4, 4]  # misses +2 -> regret 2/4 = 0.5
        baseline = [4, 7, 4, 4]   # misses +5, -3, +2 -> regret 10/4 = 2.5

        out = evaluate(deltas, predicted, baseline)

        self.assertEqual(deltas, [5.0, -3.0, 2, -6])
        self.assertEqual(predicted, [7, 4, 4, 4])
        self.assertEqual(baseline, [4, 7, 4, 4])
        self.assertEqual(set(out), _TOP_KEYS)
        for key in ("candidate", "baseline", "archer", "skirmisher"):
            self.assertEqual(set(out[key]), _METRIC_KEYS)
        self.assertEqual(set(out["change"]), _CHANGE_KEYS)
        self.assertEqual(
            out,
            {
                "n": 4,
                "ties": 0,
                "candidate": {"regret": 0.5, "skirms": 1, "mistakes": 1, "worst": 2.0},
                "baseline": {"regret": 2.5, "skirms": 1, "mistakes": 3, "worst": 5.0},
                "archer": {"regret": 1.75, "skirms": 0, "mistakes": 2, "worst": 5.0},
                "skirmisher": {"regret": 2.25, "skirms": 4, "mistakes": 2, "worst": 6.0},
                "change": {"count": 2, "better": 2, "worse": 0, "gain": 2.0},
            },
        )
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

        # Swapping candidate and baseline flips gain sign and better/worse counts.
        swapped = evaluate(deltas, baseline, predicted)
        self.assertEqual(swapped["change"], {"count": 2, "better": 0, "worse": 2, "gain": -2.0})

        # Negating deltas swaps archer and skirmisher regret/mistakes/worst.
        flipped = evaluate([-d for d in deltas], predicted, baseline)
        self.assertEqual(flipped["archer"]["regret"], out["skirmisher"]["regret"])
        self.assertEqual(flipped["archer"]["mistakes"], out["skirmisher"]["mistakes"])
        self.assertEqual(flipped["archer"]["worst"], out["skirmisher"]["worst"])
        self.assertEqual(flipped["skirmisher"]["regret"], out["archer"]["regret"])
        self.assertEqual(flipped["skirmisher"]["mistakes"], out["archer"]["mistakes"])
        self.assertEqual(flipped["skirmisher"]["worst"], out["archer"]["worst"])

    def test_ties_do_not_penalize_or_score_better_worse(self) -> None:
        deltas = [0, 0.0, -0.0, 4.0]
        predicted = (7, 4, 7, 7)  # differs on ties 0 and 2, beats baseline on +4
        baseline = (4, 4, 4, 4)

        out = evaluate(deltas, predicted, baseline)
        self.assertEqual(
            out,
            {
                "n": 4,
                "ties": 3,
                "candidate": {"regret": 0.0, "skirms": 3, "mistakes": 0, "worst": 0.0},
                "baseline": {"regret": 1.0, "skirms": 0, "mistakes": 1, "worst": 4.0},
                "archer": {"regret": 1.0, "skirms": 0, "mistakes": 1, "worst": 4.0},
                "skirmisher": {"regret": 0.0, "skirms": 4, "mistakes": 0, "worst": 0.0},
                "change": {"count": 3, "better": 1, "worse": 0, "gain": 1.0},
            },
        )

        all_ties = evaluate([-0.0, 0, 0.0], [7, 4, 7], [4, 7, 7])
        self.assertEqual(all_ties["ties"], 3)
        self.assertEqual(all_ties["change"], {"count": 2, "better": 0, "worse": 0, "gain": 0.0})
        self.assertEqual(math.copysign(1.0, all_ties["change"]["gain"]), 1.0)
        for key in ("candidate", "baseline", "archer", "skirmisher"):
            self.assertEqual(all_ties[key]["mistakes"], 0)
            self.assertEqual(all_ties[key]["regret"], 0.0)
            self.assertEqual(all_ties[key]["worst"], 0.0)
            self.assertEqual(math.copysign(1.0, all_ties[key]["regret"]), 1.0)
            self.assertEqual(math.copysign(1.0, all_ties[key]["worst"]), 1.0)

    def test_precision_summation_cancellation_and_large_values(self) -> None:
        # Exact summation of repeated 0.1 avoids naive sum drift.
        tenths = evaluate([0.1] * 10, [4] * 10, [7] * 10)
        self.assertEqual(tenths["candidate"]["regret"], 0.1)
        self.assertEqual(tenths["change"]["gain"], -0.1)

        # Shared large mistake cancels cleanly in paired gain.
        cancel = evaluate([1e16, 1.0], [4, 7], [4, 4])
        self.assertEqual(cancel["change"], {"count": 1, "better": 1, "worse": 0, "gain": 0.5})

        # Exact integer precision above 2**53 and mixed int/float cancellation.
        big = 10**20
        int_cancel = evaluate([big + 1, -big], [7, 7], [4, 4])
        self.assertEqual(int_cancel["change"]["gain"], 0.5)
        mixed_cancel = evaluate([big + 1, -1e20], [7, 7], [4, 4])
        self.assertEqual(mixed_cancel["change"]["gain"], 0.5)

        # Extreme finite floats do not overflow to inf during mean computation.
        huge = evaluate([1e308, 1e308], [4, 4], [7, 7])
        self.assertEqual(huge["candidate"]["regret"], 1e308)
        self.assertEqual(huge["candidate"]["worst"], 1e308)
        self.assertEqual(huge["change"]["gain"], -1e308)
        self.assertEqual(json.loads(json.dumps(huge, allow_nan=False)), huge)

    def test_pairing_prevents_misalignment(self) -> None:
        deltas = [10.0, -1.0, 4.0, -8.0]
        predicted = [7, 4, 7, 4]  # perfect alignment -> regret 0
        baseline = [7, 7, 4, 4]   # misses -1 and +4 -> regret 5/4 = 1.25

        aligned = evaluate(deltas, predicted, baseline)
        self.assertEqual(aligned["candidate"]["mistakes"], 0)
        self.assertEqual(aligned["change"], {"count": 2, "better": 2, "worse": 0, "gain": 1.25})

        # Joint permutation of all three sequences preserves exact paired results.
        order = (3, 1, 0, 2)
        permuted = evaluate(
            [deltas[i] for i in order],
            [predicted[i] for i in order],
            [baseline[i] for i in order],
        )
        self.assertEqual(permuted, aligned)

        # Shifting predicted alone breaks alignment even though unit counts stay identical.
        shifted = predicted[1:] + predicted[:1]  # [4, 7, 4, 7] -> misses every sample
        misaligned = evaluate(deltas, shifted, baseline)
        self.assertEqual(misaligned["candidate"]["skirms"], aligned["candidate"]["skirms"])
        self.assertEqual(misaligned["candidate"]["mistakes"], 4)
        self.assertEqual(misaligned["candidate"]["regret"], 5.75)
        self.assertEqual(misaligned["change"], {"count": 2, "better": 0, "worse": 2, "gain": -4.5})

    def test_invalid_inputs_rejected(self) -> None:
        # Non-sequence containers.
        for bad_seq in (None, 4, "47", b"47", bytearray(b"47"), memoryview(b"47"), {4, 7}, {0: 4}, (x for x in (4,))):
            with self.subTest(bad_seq=bad_seq):
                with self.assertRaises(TypeError):
                    evaluate(bad_seq, [4], [4])
                with self.assertRaises(TypeError):
                    evaluate([1.0], bad_seq, [4])
                with self.assertRaises(TypeError):
                    evaluate([1.0], [4], bad_seq)

        # Empty or mismatched lengths.
        for bad_len in (([], [], []), ([1.0, 2.0], [4], [4, 7]), ([1.0], [4, 7], [4]), ([1.0], [4], [4, 7])):
            with self.subTest(bad_len=bad_len):
                with self.assertRaises(ValueError):
                    evaluate(*bad_len)

        # Non-finite or overflow deltas.
        for bad_val in (math.nan, math.inf, -math.inf, 10**400, -(10**400)):
            with self.subTest(bad_delta_val=bad_val):
                with self.assertRaises(ValueError):
                    evaluate([bad_val], [4], [7])

        # Invalid delta types (including bool and subclasses).
        for bad_type in (True, False, "1.0", None, 1 + 0j, Decimal("1"), Fraction(1, 2), _SubInt(1), _SubFloat(1.0)):
            with self.subTest(bad_delta_type=bad_type):
                with self.assertRaises(TypeError):
                    evaluate([bad_type], [4], [7])

        # Invalid unit types (including bool, float, subclass).
        for bad_u_type in (True, False, 4.0, 7.0, "4", None, _SubInt(4)):
            with self.subTest(bad_unit_type=bad_u_type):
                with self.assertRaises(TypeError):
                    evaluate([1.0], [bad_u_type], [4])
                with self.assertRaises(TypeError):
                    evaluate([1.0], [4], [bad_u_type])

        # Invalid unit IDs.
        for bad_u_val in (0, 1, 3, 5, 6, 8, -4, 38, 93):
            with self.subTest(bad_unit_val=bad_u_val):
                with self.assertRaises(ValueError):
                    evaluate([1.0], [bad_u_val], [4])
                with self.assertRaises(ValueError):
                    evaluate([1.0], [4], [bad_u_val])


if __name__ == "__main__":
    unittest.main()
