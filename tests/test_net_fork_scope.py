"""Unit tests for tools.net_fork_scope."""

from __future__ import annotations

import copy
import json
import math
import random
import unittest

from tools.net_branch_gain import summarize as branch_gain
from tools.net_fork_scope import summarize


def row(group: str, gain: float, rule: bool, take: bool, **extra: object) -> dict[str, object]:
    return {"group": group, "gain": gain, "rule": rule, "take": take, **extra}


def mixed_rows() -> list[dict[str, object]]:
    return [
        row("a", -8.0, True, False),   # veto of a bad switch: restricted +8
        row("a", 4.0, False, True),    # good new switch: expansion +4
        row("b", 6.0, True, False),    # veto of a good switch: restricted -6
        row("b", -2.0, False, True),   # bad new switch: expansion -2
        row("b", 50.0, True, True),    # agreement never counts
        row("b", -50.0, False, False),
        row("c", 9.0, False, True),    # expansion +9
    ]


class ScopeTest(unittest.TestCase):
    def test_each_decision_pair_is_attributed_to_one_part(self) -> None:
        # (rule, take, gain) -> restricted mean, expansion mean
        cases = [
            (True, False, -5.0, 5.0, 0.0), (True, False, 5.0, -5.0, 0.0),
            (False, True, 5.0, 0.0, 5.0), (False, True, -5.0, 0.0, -5.0),
            (True, True, 5.0, 0.0, 0.0), (False, False, 5.0, 0.0, 0.0),
        ]
        for rule, take, gain, restricted, expansion in cases:
            with self.subTest(rule=rule, take=take, gain=gain):
                out = summarize([row("g", gain, rule, take)])
                self.assertEqual(set(out), {"restricted", "expansion", "total"})
                for part, mean in (("restricted", restricted), ("expansion", expansion),
                                   ("total", restricted + expansion)):
                    changed = int(rule != take) if part == "total" else int(mean != 0)
                    self.assertEqual(out[part], {"orders_changed": changed, "groups_changed": changed,
                                                 "mean": mean, "ci95": None})

    def test_mixed_groups_counts_means_and_additivity(self) -> None:
        rows = mixed_rows()
        snapshot, state = copy.deepcopy(rows), random.getstate()
        out = summarize(rows, draws=200)
        self.assertEqual(rows, snapshot)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        # Group means over all orders: restricted 8/2, -6/4, 0; expansion 4/2, -2/4, 9.
        self.assertAlmostEqual(out["restricted"]["mean"], (4.0 - 1.5 + 0.0) / 3)
        self.assertAlmostEqual(out["expansion"]["mean"], (2.0 - 0.5 + 9.0) / 3)
        self.assertAlmostEqual(out["total"]["mean"], out["restricted"]["mean"] + out["expansion"]["mean"])
        self.assertEqual([(p["orders_changed"], p["groups_changed"]) for p in out.values()],
                         [(2, 2), (3, 3), (5, 3)])
        self.assertEqual(out["total"]["orders_changed"],
                         out["restricted"]["orders_changed"] + out["expansion"]["orders_changed"])

    def test_total_equals_candidate_minus_rule_policy_gain(self) -> None:
        rows = mixed_rows()
        candidate = branch_gain(rows, draws=1)["vs_never"]["mean"]
        rule = branch_gain([{**r, "take": r["rule"]} for r in rows], draws=1)["vs_never"]["mean"]
        self.assertAlmostEqual(summarize(rows, draws=1)["total"]["mean"], candidate - rule)

    def test_untouched_orders_stay_in_the_denominator(self) -> None:
        rows = [row("a", 10.0, False, True)] + [row("a", 99.0, True, True) for _ in range(9)]
        rows += [row(f"zero-{i}", -99.0, False, False) for i in range(9)]
        out = summarize(rows)
        self.assertEqual((out["expansion"]["orders_changed"], out["expansion"]["groups_changed"]), (1, 1))
        self.assertAlmostEqual(out["expansion"]["mean"], 10.0 / 10 / 10)
        self.assertEqual(out["expansion"]["ci95"][0], 0.0)
        self.assertEqual(out["restricted"], {"orders_changed": 0, "groups_changed": 0,
                                             "mean": 0.0, "ci95": [0.0, 0.0]})

    def test_groups_weigh_equally_regardless_of_order_count(self) -> None:
        rows = [row("big", 1.0, False, True) for _ in range(99)] + [row("small", -3.0, False, True)]
        out = summarize(rows)
        self.assertAlmostEqual(out["expansion"]["mean"], -1.0)  # pooling orders would give +0.96
        self.assertEqual((out["expansion"]["orders_changed"], out["expansion"]["groups_changed"]), (100, 2))
        self.assertEqual(out["expansion"]["ci95"], [-3.0, 1.0])

    def test_consistently_negative_parts_have_negative_intervals(self) -> None:
        rows = [r for i in range(1, 7) for r in (row(f"g{i}", float(i), True, False),
                                                 row(f"g{i}", -float(i), False, True))]
        for name, part in summarize(rows).items():
            with self.subTest(part=name):
                self.assertLess(part["mean"], 0.0)
                self.assertLessEqual(part["ci95"][0], part["mean"])
                self.assertLess(part["ci95"][1], 0.0)

    def test_defaults_order_invariance_and_extra_keys(self) -> None:
        rows = mixed_rows()
        base = summarize(rows)
        self.assertEqual(base, summarize(rows, seed=75, draws=2000))
        self.assertEqual(base, summarize([{**r, "note": object()} for r in reversed(rows)]))
        self.assertNotEqual(summarize(rows, seed=75, draws=15), summarize(rows, seed=76, draws=15))

    def test_rejects_illegal_input(self) -> None:
        for bad in ([], (), None, "abc", {"group": "a"}, tuple(mixed_rows()), [None], [[]]):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                summarize(bad)  # type: ignore[arg-type]
        for key, values in (("rule", (0, 1, None, "true")), ("take", (0, 1, None, "true")),
                            ("group", ("", "  ", 7, None)),
                            ("gain", (math.nan, math.inf, -math.inf, True, "1", None))):
            for value in values:
                for rule in (True, False):
                    with self.subTest(key=key, value=value, rule=rule), self.assertRaises(ValueError):
                        summarize([{**row("g", 1.0, rule, not rule), key: value}])
            missing = row("g", 1.0, True, False)
            del missing[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                summarize([missing])
        for kwargs in ({"seed": True}, {"seed": 1.5}, {"draws": 0}, {"draws": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                summarize(mixed_rows(), **kwargs)


if __name__ == "__main__":
    unittest.main()
