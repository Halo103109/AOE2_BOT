"""Synthetic strategy scores only. The tests need no third-party material or game data."""
import json
import math
import unittest

from tools import teacher_counters as review
from tools import teacher_counters_run as runner


def fake_axes():
    cols = [chr(67 + i) for i in range(16)]
    units = [f"test{i}" for i in range(16)]
    header = {"A": "enemy unit", **dict(zip(cols, units))}
    return [{"B": "my unit"}, header] + [
        {"B": unit, **{col: str(100 * i + j) for j, col in enumerate(cols)}}
        for i, unit in enumerate(units)
    ]


class TeacherCounterTests(unittest.TestCase):
    def test_axis_order_and_nonfinite_cells(self):
        source = fake_axes()
        values = review.axes(source)
        self.assertEqual(values["test1"]["test2"], 102)
        self.assertEqual(values["test2"]["test1"], 201)
        source[2], source[3] = source[3], source[2]
        self.assertRaisesRegex(ValueError, "axis", review.axes, source)
        source = fake_axes()
        source[0]["B"] = "enemy unit"
        self.assertRaisesRegex(ValueError, "axes", review.axes, source)
        source = fake_axes()
        source[-1]["C"] = math.inf
        self.assertRaisesRegex(ValueError, "finite", review.axes, source)

    def test_contrasts_are_within_enemy_rows(self):
        matrix = {"a": {"a": 100, "b": 99}, "b": {"a": -11, "b": -12}}
        self.assertEqual(review.preferences(matrix, "a", "b"), ("strict", 1))
        self.assertEqual(review.preferences(matrix, "b", "a"), ("strict", -1))
        matrix["a"]["b"] = 101
        self.assertEqual(review.preferences(matrix, "a", "b"), ("same_sign", None))
        matrix["a"]["b"] = 100
        self.assertEqual(review.preferences(matrix, "a", "b"), ("one_tied", None))
        matrix["b"]["a"] = -12
        self.assertEqual(review.preferences(matrix, "a", "b"), ("both_tied", None))

    def test_headcount_budget_and_gold_are_distinct(self):
        self.assertEqual(runner.count([4, 0, 3, 0], {"members": 8}), 8)
        self.assertEqual(runner.count([4, 0, 3, 0], {"budget": 20}), 2)
        self.assertEqual(runner.count([4, 0, 3, 0], {"budget": 20, "gold_limit": 4}), 1)
        self.assertEqual(runner.count([4, 0, 0, 0], {"budget": 20, "gold_limit": 0}), 5)
        self.assertRaises(ValueError, runner.count, [1, 0, 3, 0], {"budget": 20, "gold_limit": 1})

    def test_timeout_censors_pair_and_tie_is_retained(self):
        row = dict(nominal=8, share_numerator=-5, outcome=-1)
        valid = review.pair_result([row])
        self.assertTrue(review.opposition(valid["nominal"], valid["share"]))
        tie = review.pair_result([row, dict(row, nominal=-8)])
        self.assertEqual(tie["nominal"], 0)
        self.assertFalse(tie["stable"])
        incomplete = review.pair_result([row, dict(row, outcome=None)])
        self.assertIsNone(incomplete["nominal"])
        self.assertIsNone(incomplete["share"])
        matrix = {"a": {"a": 2, "b": 1}, "b": {"a": 2, "b": 1}}
        for case, field in [(valid, "higher_agrees"), (tie, "tie"), (incomplete, "incomplete")]:
            totals = review.compare({(1, 2): case}, matrix, {1: "a", 2: "b"})
            self.assertEqual(totals[field], 1)

    def test_physical_vs_owner_swaps(self):
        trials = [dict(seed=s, side=reverse, swap=i > j)
                  for i, j, s, reverse in runner.keys([1, 2], [3, 5]) if i != j]
        paired = list(review.owner_swaps(dict(trials=trials)))
        self.assertEqual(len(paired), 4)
        for a, b in paired:
            self.assertEqual(a["seed"], b["seed"])
            self.assertNotEqual(a["side"], b["side"])
            self.assertNotEqual(a["swap"], b["swap"])
        self.assertRaises(ValueError, list, review.owner_swaps(dict(trials=trials + trials)))

    def test_disallow_inconsistent_losses(self):
        condition = {"members": 3, "tactic": "charge"}
        row = dict(settings=dict(left=dict(roster=[["id7", 3]], tactic="charge", techs=[])),
                   players={"1": dict(lost={"id7": 1}, alive={"id7": 2}, loss_value=8)})
        result = review.seat(row, 1, 7, condition, {7: [1, 2, 3, 2]})
        self.assertEqual(result["losses"], [1, 2, 3, 2])
        row["players"]["1"]["loss_value"] += 1
        self.assertRaises(ValueError, review.seat, row, 1, 7, condition, {7: [1, 2, 3, 2]})

    def test_shared_support_requires_directions_in_both_tables_and_budgets(self):
        tables = {"regular": {"a": {"a": 1, "b": 0}, "b": {"a": 3, "b": 2}},
                  "low_g": {"a": {"a": 0, "b": 1}, "b": {"a": 2, "b": 3}}}
        cases = {"nominal": {(1, 2): {"nominal": 1}}, "capped": {(1, 2): {"nominal": -1}}}
        out = review.common_support(cases, tables, {1: "a", 2: "b"})
        self.assertEqual(out["nominal_regular_agrees"], 1)
        self.assertEqual(out["capped_low_g_agrees"], 1)
        cases["capped"][1, 2]["nominal"] = None
        self.assertEqual(review.common_support(cases, tables, {1: "a", 2: "b"}), {})

    def test_published_summary_obeys_the_frozen_denominators(self):
        design = json.loads(runner.DESIGN.read_bytes())
        result = json.loads(runner.REPORT.read_bytes())
        self.assertEqual(result["plan_sha256"], runner.PIN)
        self.assertEqual(result["sim_commit"], design["sim_commit"])
        self.assertEqual(result["training_updates"], 0)
        self.assertEqual(result["native_trials"], 0)
        runs = 0
        for group, profiles in result["groups"].items():
            self.assertEqual(set(profiles), {v["tag"] for v in design["conditions"]})
            for data in profiles.values():
                runs += data["games"]
                self.assertEqual(data["pairs"], design["pair_counts"][group])
                self.assertEqual(data["physical_pairs"] * 2, data["games"])
                for stats in data["rank_checks"].values():
                    self.assertEqual(sum(stats[k] for k in ("strict", "same_sign", "one_tied", "both_tied")),
                                     data["pairs"])
                    self.assertEqual(sum(stats[k] for k in ("higher_agrees", "lower_agrees", "tie", "incomplete")),
                                     stats["strict"])
        self.assertEqual(runs, design["expected_games"])


if __name__ == "__main__":
    unittest.main()
