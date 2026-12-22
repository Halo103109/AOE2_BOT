from __future__ import annotations

import copy
import unittest

from tools.net_reward_alignment import summarize


def _row(score: object, reference: object, picked: object, **extra: object) -> dict[str, object]:
    return {"score": score, "reference": reference, "picked": picked, **extra}


def _expect(**changes: int | float) -> dict[str, int | float]:
    base: dict[str, int | float] = dict.fromkeys(
        ("rows", "agree", "proxy_only", "future_only", "neither", "unavoidable",
         "ambiguous", "proxy_gap", "future_gap"), 0)
    return {**base, "rows": 1, **changes}


class NetRewardAlignmentTests(unittest.TestCase):
    def test_disjoint_tops_classify_every_pick(self) -> None:
        score = {"attack": 5, "hold": 3, "retreat": 1}
        reference = {"attack": 10, "hold": 40, "retreat": 20}
        cases = {
            "attack": _expect(proxy_only=1, unavoidable=1, future_gap=30),
            "hold": _expect(future_only=1, unavoidable=1, proxy_gap=2),
            "retreat": _expect(neither=1, unavoidable=1, proxy_gap=4, future_gap=20),
        }
        for picked, expected in cases.items():
            with self.subTest(picked=picked):
                self.assertEqual(summarize([_row(score, reference, picked)]), expected)

    def test_model_mistake_with_sound_score(self) -> None:
        row = _row({"a": 3, "b": 2, "c": 0}, {"a": 9, "b": 1, "c": 4}, "b")
        self.assertEqual(summarize([row]), _expect(neither=1, proxy_gap=1, future_gap=8))

    def test_score_ties_are_ambiguous_whatever_is_picked(self) -> None:
        score = {"a": 2, "b": 2, "c": 0, "d": 1}
        reference = {"a": 7, "b": 4, "c": 7, "d": 0}
        cases = {
            "a": _expect(agree=1, ambiguous=1),
            "b": _expect(proxy_only=1, ambiguous=1, future_gap=3),
            "c": _expect(future_only=1, ambiguous=1, proxy_gap=2),
            "d": _expect(neither=1, ambiguous=1, proxy_gap=1, future_gap=7),
        }
        for picked, expected in cases.items():
            with self.subTest(picked=picked):
                self.assertEqual(summarize([_row(score, reference, picked)]), expected)

    def test_ties_that_are_not_ambiguous(self) -> None:
        cases = {
            "reference tie only": (_row({"a": 2, "b": 1}, {"a": 5, "b": 5}, "a"),
                                   _expect(agree=1)),
            "same tie": (_row({"a": 2, "b": 2, "c": 1}, {"a": 5, "b": 5, "c": 0}, "b"),
                         _expect(agree=1)),
            "disjoint tie": (_row({"a": 2, "b": 2, "c": 1}, {"a": 0, "b": 1, "c": 5}, "b"),
                             _expect(proxy_only=1, unavoidable=1, future_gap=4)),
        }
        for name, (row, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(summarize([row]), expected)

    def test_single_action_agrees(self) -> None:
        self.assertEqual(summarize([_row({"a": -3}, {"a": 0.5}, "a")]), _expect(agree=1))

    def test_gaps_average_over_all_rows_in_their_own_units(self) -> None:
        rows = [
            _row({"a": 0.5, "b": 0.25}, {"a": 100, "b": 400}, "a"),
            _row({"a": 0.5, "b": 0.25}, {"a": 100, "b": 400}, "b"),
            _row({"x": 1.0, "y": -1.0, "z": 0.0}, {"x": -10, "y": -50, "z": -20}, "y"),
            _row({"x": 1.0, "y": 0.0}, {"x": 3, "y": 2}, "x"),
        ]
        result = summarize(rows)
        self.assertEqual(result, {
            "rows": 4, "agree": 1, "proxy_only": 1, "future_only": 1, "neither": 1,
            "unavoidable": 2, "ambiguous": 0, "proxy_gap": 0.5625, "future_gap": 85.0,
        })
        self.assertEqual(result, summarize(rows[::-1]))

    def test_extra_fields_ignored_and_input_untouched(self) -> None:
        rows = [_row({"a": 1, "b": 2}, {"b": 1, "a": 2}, "a", group=None, note=[1])]
        before = copy.deepcopy(rows)
        self.assertEqual(summarize(rows), _expect(future_only=1, unavoidable=1, proxy_gap=1))
        self.assertEqual(rows, before)

    def test_rejects_bad_rows(self) -> None:
        for rows in (None, [], (), {}, [None], [[]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows)

    def test_rejects_missing_fields_and_bad_action_sets(self) -> None:
        good = _row({"a": 1, "b": 2}, {"a": 1, "b": 2}, "a")
        bad = [{key: value for key, value in good.items() if key != field} for field in good]
        for field in ("score", "reference"):
            bad += [{**good, field: value} for value in (
                None, [], {}, {"a": 1}, {"a": 1, "b": 2, "c": 3}, {"a": 1, "c": 2})]
        bad += [_row({name: 1}, {name: 1}, name) for name in ("", "  ", 1, None)]
        bad += [{**good, "picked": value} for value in ("c", "", None, 1, ["a"])]
        for row in bad:
            with self.subTest(row=row), self.assertRaises(ValueError):
                summarize([good, row])

    def test_rejects_non_finite_or_non_numeric_values(self) -> None:
        good = _row({"a": 1, "b": 2}, {"a": 1, "b": 2}, "a")
        for field in ("score", "reference"):
            for value in (float("nan"), float("inf"), float("-inf"), True, False, "1", None):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    summarize([{**good, field: {"a": 1, "b": value}}])

    def test_extreme_values_stay_exact_or_raise(self) -> None:
        big = 2 ** 53
        row = _row({"a": big + 1, "b": float(big)}, {"a": 1, "b": 0}, "b")
        self.assertEqual(summarize([row]), _expect(neither=1, proxy_gap=1, future_gap=1))
        with self.assertRaises(ValueError):
            summarize([_row({"a": 1e308, "b": -1e308}, {"a": 1, "b": 0}, "b")])


if __name__ == "__main__":
    unittest.main()
