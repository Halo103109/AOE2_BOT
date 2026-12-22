from __future__ import annotations

import copy
import unittest

from tools.net_credit_errors import FIELDS, summarize

OBSERVED = {"army": 10, "hold": 6, "villager": 1}


def _row(bootstrap: str, trained: str) -> dict[str, object]:
    """Row whose predictions rank the named commands first."""
    return {"observed": dict(OBSERVED),
            "bootstrap": {name: float(name == bootstrap) for name in OBSERVED},
            "trained": {name: float(name == trained) for name in OBSERVED}}


def _expect(*values: float) -> dict[str, float]:
    return dict(zip(("rows", "target_miss", "model_miss", "helped", "hurt",
                     "target_regret", "fit_delta", "policy_regret"), values, strict=True))


class NetCreditErrorsTests(unittest.TestCase):
    def test_each_error_pattern(self) -> None:
        cases = {
            ("army", "army"): _expect(1, 0, 0, 0, 0, 0, 0, 0),
            ("army", "hold"): _expect(1, 0, 1, 0, 1, 0, 4, 4),
            ("hold", "army"): _expect(1, 1, 0, 1, 0, 4, -4, 0),
            ("hold", "hold"): _expect(1, 1, 1, 0, 0, 4, 0, 4),
            ("hold", "villager"): _expect(1, 1, 1, 0, 1, 4, 5, 9),
            ("villager", "hold"): _expect(1, 1, 1, 1, 0, 9, -5, 4),
        }
        for picks, expected in cases.items():
            with self.subTest(picks=picks):
                self.assertEqual(summarize([_row(*picks)]), expected)

    def test_means_cover_all_rows_and_order_is_irrelevant(self) -> None:
        rows = [_row("army", "army"), _row("army", "hold"),
                _row("hold", "army"), _row("hold", "villager")]
        before = copy.deepcopy(rows)
        expected = _expect(4, 2, 2, 1, 2, 2.0, 1.25, 3.25)
        self.assertEqual(summarize(rows), expected)
        self.assertEqual(rows, before)
        flipped = [{field: dict(reversed(row[field].items())) for field in FIELDS}
                   for row in reversed(rows)]
        self.assertEqual(summarize(flipped), expected)

    def test_prediction_ties_use_smallest_name(self) -> None:
        row = {"observed": {"b": 5, "a": 2, "c": 9},
               "bootstrap": {"b": 1, "a": 1, "c": 0}, "trained": {"c": 3, "b": 3, "a": 0}}
        self.assertEqual(summarize([row]), _expect(1, 1, 1, 1, 0, 7, -3, 4))

    def test_equal_observed_returns_are_not_misses(self) -> None:
        row = {"observed": {"a": -2, "b": -2}, "bootstrap": {"a": 0, "b": 1},
               "trained": {"a": 1, "b": 0}}
        self.assertEqual(summarize([row]), _expect(1, 0, 0, 0, 0, 0, 0, 0))

    def test_rejects_bad_rows_and_commands(self) -> None:
        for rows in (None, [], (), {}, [None], [[]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows)
        good = _row("army", "hold")
        bad = [{name: {key: 1} for name in FIELDS} for key in ("", " ", 1, None)]
        for field in FIELDS:
            bad.append({key: value for key, value in good.items() if key != field})
            bad += [{**good, field: value} for value in (
                None, [], {}, {"army": 1}, {**OBSERVED, "extra": 1})]
            bad += [{**good, field: {**OBSERVED, "hold": value}} for value in (
                float("nan"), float("inf"), float("-inf"), True, "1", None)]
        for row in bad:
            with self.subTest(row=row), self.assertRaises(ValueError):
                summarize([good, row])

    def test_extreme_values_stay_exact_or_raise(self) -> None:
        row = {"observed": {"a": 2 ** 53 + 1, "b": float(2 ** 53)},
               "bootstrap": {"a": 0, "b": 1}, "trained": {"a": 1, "b": 0}}
        self.assertEqual(summarize([row]), _expect(1, 1, 0, 1, 0, 1, -1, 0))
        with self.assertRaises(ValueError):
            summarize([{**row, "observed": {"a": 1e308, "b": -1e308}}])


if __name__ == "__main__":
    unittest.main()
