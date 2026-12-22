"""Unit tests for tools.net_reward_production (synthetic rows only)."""

from __future__ import annotations

import copy
import json
import math
import unittest

from tools.net_reward_production import summarize

COUNT_KEYS = (
    "rows",
    "selected_army",
    "army_best",
    "army_skipped",
    "army_excess",
    "army_equal",
)
FLOAT_KEYS = ("missed_gain", "excess_cost", "regret")


def _row(
    chosen: object,
    save: object,
    worker: object,
    army: object,
    **extra: object,
) -> dict[str, object]:
    return {
        "chosen": chosen,
        "values": {"save": save, "worker": worker, "army": army},
        **extra,
    }


class NetRewardProductionTests(unittest.TestCase):
    def test_mindless_army_spam(self) -> None:
        rows = [
            _row("army", 4, 6, 10),     # army strictly best: excess 0
            _row("army", 5, 11, 7),     # worker better by 4
            _row("army", -2, -5, -10),  # save better by 8
            _row("army", 3, 3, 1),      # tied non-army better by 2
        ]
        self.assertEqual(
            summarize(rows),
            {
                "rows": 4,
                "selected_army": 4,
                "army_best": 1,
                "army_skipped": 0,
                "army_excess": 3,
                "army_equal": 0,
                "missed_gain": 0.0,
                "excess_cost": 3.5,
                "regret": 3.5,
            },
        )

    def test_never_builds_army(self) -> None:
        rows = [
            _row("worker", 2, 5, 11),  # missed_gain = 6, regret = 6
            _row("save", 1, 7, 9),     # missed_gain = 2 (9-7), regret = 8 (9-1)
            _row("worker", 4, 8, 6),   # missed_gain = 0, regret = 0
            _row("save", 0, 4, 2),     # missed_gain = 0, regret = 4 (4-0)
        ]
        self.assertEqual(
            summarize(rows),
            {
                "rows": 4,
                "selected_army": 0,
                "army_best": 2,
                "army_skipped": 2,
                "army_excess": 0,
                "army_equal": 0,
                "missed_gain": 2.0,
                "excess_cost": 0.0,
                "regret": 4.5,
            },
        )

    def test_correct_economic_choices_carry_no_penalty(self) -> None:
        rows = [
            _row("save", 12.5, 9.0, 4.0),
            _row("worker", 3.0, 15.0, 10.0),
            _row("worker", -1.0, 0.0, -5.0),
        ]
        self.assertEqual(
            summarize(rows),
            {
                "rows": 3,
                "selected_army": 0,
                "army_best": 0,
                "army_skipped": 0,
                "army_excess": 0,
                "army_equal": 0,
                "missed_gain": 0.0,
                "excess_cost": 0.0,
                "regret": 0.0,
            },
        )

    def test_ties_between_army_and_best_economic_plan(self) -> None:
        rows = [
            _row("army", 4, 8, 8.0),      # equal; chose army -> no excess
            _row("worker", 2, 6, 6),      # equal; chose tied worker -> no miss
            _row("save", 1, 5, 5),        # equal; chose inferior save -> regret 4 only
            _row("save", 0, -0.0, 0.0),   # three-way zero tie
            _row("worker", 3, 3, 5),      # save==worker < army -> army_best, not equal
        ]
        result = summarize(rows)
        self.assertEqual(
            result,
            {
                "rows": 5,
                "selected_army": 1,
                "army_best": 1,
                "army_skipped": 1,
                "army_excess": 0,
                "army_equal": 4,
                "missed_gain": 0.4,
                "excess_cost": 0.0,
                "regret": 1.2,
            },
        )
        self.assertEqual(math.copysign(1.0, result["excess_cost"]), 1.0)

    def test_extra_keys_purity_order_invariance_and_types(self) -> None:
        rows = [
            _row("army", 0.1, 0.2, 0.3, first="hold", second="kite", seed=7),
            _row("save", 0.1, 0.2, 0.3, note=None, family="open"),
            _row("army", 0.5, 0.4, 0.2, tag="frozen"),
        ]
        before = copy.deepcopy(rows)
        result = summarize(rows)
        self.assertEqual(rows, before)
        self.assertEqual(summarize(list(reversed(rows))), result)
        self.assertEqual(tuple(result), COUNT_KEYS + FLOAT_KEYS)
        for key in COUNT_KEYS:
            self.assertIs(type(result[key]), int)
        for key in FLOAT_KEYS:
            self.assertIs(type(result[key]), float)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_rejects_non_finite_and_bool_values(self) -> None:
        bad_values = (
            math.nan,
            math.inf,
            -math.inf,
            10**400,
            -(10**400),
            True,
            False,
            None,
            "1.0",
            1 + 0j,
            [1],
        )
        for bad in bad_values:
            for field in ("save", "worker", "army"):
                values: dict[str, object] = {"save": 0, "worker": 0, "army": 0}
                values[field] = bad
                with self.subTest(field=field, bad=repr(bad)[:20]), self.assertRaises(ValueError):
                    summarize([{"chosen": "save", "values": values}])
        with self.assertRaises(ValueError):
            summarize([_row("save", -1e308, -1e308, 1e308)])

    def test_rejects_invalid_inputs_and_key_sets(self) -> None:
        valid = _row("army", 1, 2, 3)
        for bad_rows in (None, [], (), {}, "x", (valid,), iter([valid]), [None], [valid, []]):
            with self.subTest(rows=repr(bad_rows)[:24]), self.assertRaises(ValueError):
                summarize(bad_rows)  # type: ignore[arg-type]

        bad_rows_list = [
            {"values": {"save": 1, "worker": 2, "army": 3}},
            {"chosen": "save"},
            {"chosen": "", "values": {"save": 1, "worker": 2, "army": 3}},
            {"chosen": "villager", "values": {"save": 1, "worker": 2, "army": 3}},
            {"chosen": "ARMY", "values": {"save": 1, "worker": 2, "army": 3}},
            {"chosen": None, "values": {"save": 1, "worker": 2, "army": 3}},
            {"chosen": True, "values": {"save": 1, "worker": 2, "army": 3}},
            {"chosen": ["army"], "values": {"save": 1, "worker": 2, "army": 3}},
            {"chosen": "save", "values": None},
            {"chosen": "save", "values": [1, 2, 3]},
            {"chosen": "save", "values": {}},
            {"chosen": "save", "values": {"save": 1, "worker": 2}},
            {"chosen": "save", "values": {"save": 1, "worker": 2, "army": 3, "tech": 4}},
            {"chosen": "save", "values": {"save": 1, "villager": 2, "army": 3}},
        ]
        for idx, bad_row in enumerate(bad_rows_list):
            with self.subTest(bad_row=idx), self.assertRaises(ValueError):
                summarize([valid, bad_row])


if __name__ == "__main__":
    unittest.main()
