"""Synthetic unit tests for tools.net_team_payoff."""

from __future__ import annotations

import ast
import copy
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from tools import net_team_payoff
from tools.net_team_payoff import score


def seat(team, hp=0, loss=0, stock=(0, 0, 0, 0)):
    return {"team": team, "hp_value": hp, "loss_value": loss, "stock": list(stock),
            "pop": 3, "produced": {"villager": 2}, "lost": {"militia": 1}, "civ": "x"}


def two_vs_one(status="win", winners=(1, 2)):
    """Two humans on team 1 against one AI on team 2 (asymmetric)."""
    return {
        "status": status, "winners": list(winners), "time": 900, "seed": 7,
        "players": {
            "1": seat(1, hp=100, loss=30, stock=(10, 20, 0, 0)),
            "2": seat(1, hp=50, loss=10, stock=(0, 0, 5, 5)),
            "3": seat(2, hp=60, loss=120, stock=(40, 0, 0, 0)),
        },
    }


class ScoreTest(unittest.TestCase):
    def test_asymmetric_win_divides_by_own_team_size(self):
        got = score(two_vs_one(), 2)
        self.assertEqual((got["team"], got["seats"], got["enemy_seats"]), (1, [1, 2], [3]))
        self.assertEqual((got["outcome"], got["won"], got["timeout"]), (1.0, True, False))
        self.assertEqual(got["utility"], (120 - 40) / 2)
        self.assertEqual(got["balance"], (150 + 40 - 100) / 2)
        self.assertEqual((got["own_loss"], got["enemy_loss"]), (40, 120))

    def test_losing_side_sees_mirror_per_own_seat(self):
        got = score(two_vs_one(), 3)
        self.assertEqual((got["outcome"], got["won"], got["status"]), (0.0, False, "win"))
        self.assertEqual(got["utility"], (40 - 120) / 1)
        self.assertEqual(got["balance"], (100 - 190) / 1)

    def test_draw_and_timeout_are_half_but_only_timeout_flagged(self):
        draw = score(two_vs_one("draw", ()), 1)
        late = score(two_vs_one("timeout", ()), 3)
        self.assertEqual((draw["outcome"], draw["won"], draw["timeout"]), (0.5, False, False))
        self.assertEqual((late["outcome"], late["won"], late["timeout"]), (0.5, False, True))

    def test_outcome_ignores_resource_exchange(self):
        report = two_vs_one(winners=(3,))
        got = score(report, 1)
        self.assertEqual(got["outcome"], 0.0)
        self.assertGreater(got["utility"], 0)
        self.assertNotIn("score", got)

    def test_one_vs_one_baseline_and_tuple_stock(self):
        report = {"status": "timeout", "winners": [], "players": {
            "1": seat(1, hp=10.5, loss=2, stock=(1, 1, 1, 1)),
            "2": dict(seat(2, hp=0, loss=0.5), stock=(0, 0, 0, 0))}}
        got = score(report, 1)
        self.assertEqual((got["utility"], got["balance"]), (-1.5, 14.5))

    def test_input_is_not_mutated(self):
        report = two_vs_one()
        before = copy.deepcopy(report)
        score(report, 1)
        self.assertEqual(report, before)


class RejectTest(unittest.TestCase):
    def bad(self, report, slot=1):
        with self.assertRaises(ValueError):
            score(report, slot)

    def test_bad_slot(self):
        for slot in (True, 0, 4, "1", 1.0):
            self.bad(two_vs_one(), slot)

    def test_bad_status_and_winners(self):
        for status, winners in (("loss", ()), ("win", ()), ("win", (1,)), ("win", (1, 1, 2)),
                                ("win", (1, 3)), ("win", (1, 2, 3)), ("draw", (3,)),
                                ("timeout", (1, 2)), ("win", (1, 2, 9)), ("win", (True, 2))):
            self.bad(two_vs_one(status, winners))
        self.bad(dict(two_vs_one(), winners="12"))

    def test_bad_seat_keys(self):
        for key in ("0", "01", "-1", "a", " 3", "3.0"):
            report = two_vs_one()
            report["players"][key] = report["players"].pop("3")
            self.bad(report)
        report = two_vs_one()
        report["players"][3] = report["players"].pop("3")
        self.bad(report)

    def test_team_count_must_be_two(self):
        report = two_vs_one("draw", ())
        report["players"]["4"] = seat(3)
        self.bad(report)
        report = two_vs_one("draw", ())
        del report["players"]["3"]
        self.bad(report)
        self.bad({"status": "draw", "winners": [], "players": {}})

    def test_bad_player_fields(self):
        cases = [("team", 0), ("team", True), ("team", 1.0), ("hp_value", -1),
                 ("hp_value", float("nan")), ("hp_value", float("inf")), ("hp_value", True),
                 ("loss_value", float("-inf")), ("loss_value", "3"), ("loss_value", None),
                 ("stock", [1, 2, 3]), ("stock", [1, 2, 3, -1]), ("stock", [1, 2, 3, float("nan")]),
                 ("stock", [1, 2, 3, False]), ("stock", "abcd"), ("pop", -1), ("pop", 1.5),
                 ("pop", True), ("produced", {"villager": -1}), ("lost", {"villager": True}),
                 ("lost", {1: 2}), ("produced", [])]
        for field, value in cases:
            report = two_vs_one()
            report["players"]["2"][field] = value
            with self.subTest(field=field, value=value):
                self.bad(report)
        report = two_vs_one()
        del report["players"]["1"]["loss_value"]
        report["players"]["3"] = []
        self.bad(report)
        self.bad([two_vs_one()])
        huge = two_vs_one()
        huge["players"]["1"]["hp_value"] = huge["players"]["2"]["hp_value"] = 1e308
        self.bad(huge)


class CliAndIsolationTest(unittest.TestCase):
    def test_cli_rejects_duplicate_json_seat(self):
        text = json.dumps(two_vs_one())
        dup = text.replace('"3": {', '"1": {"team": 2}, "3": {', 1)
        with tempfile.TemporaryDirectory() as root:
            good, bad = os.path.join(root, "good.json"), os.path.join(root, "bad.json")
            for path, body in ((good, text), (bad, dup)):
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(body)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(net_team_payoff.main([good, "3"]), 0)
            self.assertEqual(json.loads(out.getvalue())["outcome"], 0.0)
            with self.assertRaises(ValueError):
                net_team_payoff.load(bad)

    def test_imports_only_standard_library(self):
        with open(net_team_payoff.__file__, encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertEqual(names, {"__future__", "json", "math", "sys"})


if __name__ == "__main__":
    unittest.main()
