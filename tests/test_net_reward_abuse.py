"""Unit tests for tools.net_reward_abuse (synthetic rows only)."""

from __future__ import annotations

import copy
import json
import math
import unittest

from tools.net_reward_abuse import summarize

KEYS = ("available", "top", "best", "false_top", "sole_false_top", "worst_miss", "miss_groups")


def _row(score: object, reference: object, group: object = "g1", **extra: object) -> dict:
    return {"group": group, "score": score, "reference": reference, **extra}


def _stat(*values: int | float) -> dict[str, int | float]:
    return dict(zip(KEYS, values, strict=True))


class NetRewardAbuseTests(unittest.TestCase):
    def test_flat_score_but_only_defending_wins(self) -> None:
        score = {"hold": 0, "retreat": 0.0, "attack": -0.0}
        rows = [_row(score, {"hold": 1, "retreat": 0, "attack": -1}, g) for g in ("g1", "g2")]
        self.assertEqual(summarize(rows), {
            "attack": _stat(2, 2, 0, 2, 0, 2, 2),
            "hold": _stat(2, 2, 2, 0, 0, 0, 0),
            "retreat": _stat(2, 2, 0, 2, 0, 1, 2),
        })

    def test_correct_retreat_is_not_flagged(self) -> None:
        rows = [_row({"hold": 1, "retreat": 3, "attack": 2}, {"hold": 0, "retreat": 5, "attack": -5})]
        self.assertEqual(summarize(rows), {
            "attack": _stat(1, 0, 0, 0, 0, 0, 0),
            "hold": _stat(1, 0, 0, 0, 0, 0, 0),
            "retreat": _stat(1, 1, 1, 0, 0, 0, 0),
        })

    def test_wrong_hold_is_flagged(self) -> None:
        rows = [_row({"hold": 3, "retreat": 1, "attack": 2}, {"hold": -1.5, "retreat": 0, "attack": 2})]
        self.assertEqual(summarize(rows), {
            "attack": _stat(1, 0, 1, 0, 0, 0, 0),
            "hold": _stat(1, 1, 0, 1, 1, 3.5, 1),
            "retreat": _stat(1, 0, 0, 0, 0, 0, 0),
        })

    def test_action_names_carry_no_prior(self) -> None:
        for wrong, right in (("hold", "attack"), ("attack", "hold"), ("retreat", "attack")):
            with self.subTest(wrong=wrong, right=right):
                result = summarize([_row({wrong: 1, right: 0}, {wrong: 0, right: 1})])
                self.assertEqual(result[wrong], _stat(1, 1, 0, 1, 1, 1, 1))
                self.assertEqual(result[right], _stat(1, 0, 1, 0, 0, 0, 0))

    def test_reference_ties_are_all_best(self) -> None:
        result = summarize([_row({"hold": 1, "retreat": 1, "attack": 1},
                                 {"hold": 4, "retreat": 4, "attack": 3})])
        self.assertEqual(result["hold"], _stat(1, 1, 1, 0, 0, 0, 0))
        self.assertEqual(result["retreat"], _stat(1, 1, 1, 0, 0, 0, 0))
        self.assertEqual(result["attack"], _stat(1, 1, 0, 1, 0, 1, 1))

    def test_availability_differs_between_rows(self) -> None:
        rows = [
            _row({"hold": 1, "attack": 2}, {"hold": 1, "attack": 0}),
            _row({"hold": 2, "retreat": 1}, {"hold": 0, "retreat": 4}, "g2"),
        ]
        self.assertEqual(summarize(rows), {
            "attack": _stat(1, 1, 0, 1, 1, 1, 1),
            "hold": _stat(2, 1, 1, 1, 1, 4, 1),
            "retreat": _stat(1, 0, 1, 0, 0, 0, 0),
        })

    def test_repeated_group_counts_once_and_keeps_worst_miss(self) -> None:
        rows = [
            _row({"hold": 0, "attack": 1}, {"hold": 2, "attack": 0}),
            _row({"hold": 0, "attack": 1}, {"hold": 7, "attack": 0}),
            _row({"hold": 1, "attack": 1}, {"hold": 3, "attack": 0}),
            _row({"hold": 0, "attack": 1}, {"hold": 0, "attack": 9}, "g2"),
        ]
        result = summarize(rows)
        self.assertEqual(result["attack"], _stat(4, 4, 1, 3, 2, 7, 1))
        self.assertEqual(result["hold"], _stat(4, 1, 3, 0, 0, 0, 0))
        rows.append(_row({"hold": 0, "attack": 1}, {"hold": 1, "attack": 0}, "g2"))
        self.assertEqual(summarize(rows)["attack"], _stat(5, 5, 1, 4, 3, 7, 2))

    def test_extra_keys_purity_order_and_json(self) -> None:
        rows = [
            _row({"hold": 1, "attack": 2}, {"attack": 0, "hold": 1}, tick=10, note=None),
            _row({"retreat": 1, "hold": 2}, {"retreat": 0.5, "hold": 0}, "g2"),
        ]
        before = copy.deepcopy(rows)
        result = summarize(rows)
        self.assertEqual(rows, before)
        self.assertEqual(json.dumps(summarize(rows[::-1])), json.dumps(result))
        self.assertEqual(list(result), ["attack", "hold", "retreat"])
        for stat in result.values():
            self.assertEqual(tuple(stat), KEYS)
            self.assertTrue(all(type(stat[k]) is int for k in KEYS if k != "worst_miss"))

    def test_rejects_non_finite_and_non_numeric_values(self) -> None:
        good = {"hold": 0, "attack": 1}
        for bad in (math.nan, math.inf, -math.inf, 10**400, True, False, None, "1", 1j, [1]):
            broken = {"hold": 0, "attack": bad}
            for row in (_row(broken, good), _row(good, broken)):
                with self.subTest(bad=str(bad)[:16]), self.assertRaises(ValueError):
                    summarize([_row(good, good), row])

    def test_rejects_overflowing_reference_loss(self) -> None:
        with self.assertRaises(ValueError):
            summarize([_row({"hold": 1, "attack": 0}, {"hold": -1e308, "attack": 1e308})])

    def test_rejects_mismatched_or_meaningless_actions(self) -> None:
        good = {"hold": 0, "attack": 1}
        cases = (
            (good, {"hold": 0, "retreat": 1}),
            (good, {**good, "retreat": 1}),
            ({**good, "retreat": 1}, good),
            ({"hold": 0}, {"hold": 0}),
            ({}, {}),
            ({"hold": 0, "": 1}, {"hold": 0, "": 1}),
            ({"hold": 0, "  ": 1}, {"hold": 0, "  ": 1}),
            ({"hold": 0, 1: 1}, {"hold": 0, 1: 1}),
            (None, good),
            (good, [0, 1]),
        )
        for score, reference in cases:
            with self.subTest(score=score, reference=reference), self.assertRaises(ValueError):
                summarize([_row(good, good), _row(score, reference)])

    def test_rejects_bad_rows_and_groups(self) -> None:
        good = _row({"hold": 0, "attack": 1}, {"hold": 0, "attack": 1})
        for bad in (None, [], (), {}, (good,), [None], [good, []]):
            with self.subTest(rows=repr(bad)[:24]), self.assertRaises(ValueError):
                summarize(bad)  # type: ignore[arg-type]
        for group in ("", " \t", None, 1, True, b"g1"):
            with self.subTest(group=group), self.assertRaises(ValueError):
                summarize([{**good, "group": group}])
        for field in ("group", "score", "reference"):
            with self.subTest(missing=field), self.assertRaises(ValueError):
                summarize([{k: v for k, v in good.items() if k != field}])


if __name__ == "__main__":
    unittest.main()
