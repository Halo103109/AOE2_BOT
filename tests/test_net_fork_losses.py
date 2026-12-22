"""Synthetic unit tests for tools.net_fork_losses."""
from __future__ import annotations

import ast
from copy import deepcopy
import math
import unittest

import tools.net_fork_losses as mod
from tools.net_branch_value import evaluate
from tools.net_fork_losses import FIELDS, METRICS, parts, summarize


def seat(team, loss=0, hp=50):
    return {
        "team": team, "hp_value": hp, "loss_value": loss,
        "stock": [0, 0, 0, 0], "pop": 4,
        "produced": {"villager": 2}, "lost": {}, "alive": {"villager": 4},
    }


def two_vs_two(losses=(30, 10, 100, 20), status="timeout", winners=(), time=300.0, seed=7):
    return {
        "status": status, "winners": list(winners), "time": time, "seed": seed,
        "players": {
            "1": seat(1, loss=losses[0]),
            "2": seat(1, loss=losses[1]),
            "3": seat(2, loss=losses[2]),
            "4": seat(2, loss=losses[3]),
        },
    }


def make_row(group="g1", enemy_extra=10.0, own_saved=5.0, exchange=15.0,
             take=True, base=False, **extra):
    return {
        "group": group, "enemy_extra": enemy_extra, "own_saved": own_saved,
        "exchange": exchange, "take": take, "base": base, **extra,
    }


class PartsTest(unittest.TestCase):
    def test_two_vs_two_normalization_and_signed_components(self):
        bow = two_vs_two((30, 10, 100, 20))
        # Own team saves 24 total (12 per seat); enemy loses 10 LESS (-5 per seat)
        skirm = two_vs_two((10, 6, 95, 15))
        before = deepcopy((bow, skirm))
        got = parts(bow, skirm, slot=1)
        self.assertEqual((bow, skirm), before)
        self.assertEqual(got, {"enemy_extra": -5.0, "own_saved": 12.0, "exchange": 7.0})
        self.assertEqual(got["exchange"], evaluate(bow, skirm, slot=1)["exchange"])
        # Teammate sees identical team-normalized values
        self.assertEqual(parts(bow, skirm, slot=2), got)
        # Enemy seat sees negated signs (enemy_extra and own_saved swap roles)
        self.assertEqual(
            parts(bow, skirm, slot=3),
            {"enemy_extra": -12.0, "own_saved": 5.0, "exchange": -7.0},
        )

    def test_positive_enemy_extra_with_negative_own_saved_and_asymmetric_2v1(self):
        bow = {
            "status": "timeout", "winners": [], "time": 240.0, "seed": 9,
            "players": {"1": seat(1, 20), "2": seat(1, 10), "3": seat(2, 40)},
        }
        skirm = {
            "status": "timeout", "winners": [], "time": 240.0, "seed": 9,
            "players": {"1": seat(1, 35), "2": seat(1, 15), "3": seat(2, 90)},
        }
        # Team 1 (size 2): enemy_extra=(90-40)/2=25, own_saved=(30-50)/2=-10, exchange=15
        self.assertEqual(
            parts(bow, skirm, slot=1),
            {"enemy_extra": 25.0, "own_saved": -10.0, "exchange": 15.0},
        )
        # Team 2 (size 1): enemy_extra=(50-30)/1=20, own_saved=(40-90)/1=-50, exchange=-30
        self.assertEqual(
            parts(bow, skirm, slot=3),
            {"enemy_extra": 20.0, "own_saved": -50.0, "exchange": -30.0},
        )

    def test_same_time_decided_and_floating_cancellation(self):
        bow = two_vs_two((0.1, 0.0, 100.0, 0.0), status="win", winners=(3, 4), time=300.0)
        skirm = two_vs_two((0.2, 0.0, 100.1, 0.0), status="win", winners=(1, 2), time=300.0)
        got = parts(bow, skirm, slot=1)
        self.assertTrue(math.isclose(got["enemy_extra"] + got["own_saved"], got["exchange"], abs_tol=1e-12))
        same = parts(two_vs_two(), two_vs_two(), slot=1)
        self.assertEqual(same, {"enemy_extra": 0.0, "own_saved": 0.0, "exchange": 0.0})
        for key in METRICS:
            self.assertEqual(math.copysign(1.0, same[key]), 1.0)

    def test_rejects_different_times_and_invalid_reports(self):
        full = two_vs_two(time=300.0)
        early_win = two_vs_two(status="win", winners=(1, 2), time=200.0)
        early_draw = two_vs_two(status="draw", winners=(), time=250.0)
        gap_timeout = two_vs_two(time=299.0)
        for pair in ((full, early_win), (early_win, full), (full, early_draw),
                     (early_win, early_draw), (full, gap_timeout), (gap_timeout, full)):
            with self.subTest(pair=(pair[0]["status"], pair[0]["time"], pair[1]["time"])):
                with self.assertRaises(ValueError):
                    parts(*pair, slot=1)

        bad_seed = two_vs_two(seed=8)
        bad_team = two_vs_two()
        bad_team["players"]["2"]["team"] = 2
        bad_loss = two_vs_two()
        bad_loss["players"]["1"]["loss_value"] = -1
        for bad in (bad_seed, bad_team, bad_loss, []):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(ValueError):
                parts(full, bad, slot=1)
        for bad_slot in (0, 5, True, "1"):
            with self.subTest(slot=bad_slot), self.assertRaises(ValueError):
                parts(full, full, slot=bad_slot)
        with self.assertRaises(TypeError):
            parts(full, full, 1)


class SummarizeTest(unittest.TestCase):
    def test_unequal_group_sizes_flip_direction_and_sign_logic(self):
        # g1 (3 rows): +1*(15,-3,12), -1*(-12,0,-12), 0*(99,1,100) -> mean (+9, -1, +8)
        # g2 (1 row):  +1*(-24,6,-18)                              -> mean (-24, +6, -18)
        # Order-weighted exchange is (+12+12+0-18)/4 = +1.5 (> 0),
        # while equal-group-weighted exchange is (+8-18)/2 = -5.0 (< 0).
        rows = [
            make_row("g1", 15, -3, 12, take=True, base=False, mode="2v2", extra="x"),
            make_row("g1", -12.0, 0.0, -12.0, take=False, base=True, tick=10),
            make_row("g1", 99.0, 1.0, 100.0, take=True, base=True),
            make_row("g2", -24.0, 6.0, -18.0, take=True, base=False),
        ]
        before = deepcopy(rows)
        got = summarize(rows)
        self.assertEqual(rows, before)
        self.assertEqual(got, {
            "enemy_extra": -7.5, "own_saved": 2.5, "exchange": -5.0,
            "orders": 4, "groups": 2,
        })
        self.assertEqual(summarize(list(reversed(rows))), got)

    def test_parts_feeds_summarize_and_handles_agreement_and_extremes(self):
        p1 = parts(two_vs_two((30, 10, 100, 20)), two_vs_two((10, 6, 95, 15)), slot=1)
        p2 = parts(two_vs_two((10, 10, 10, 10)), two_vs_two((10, 10, 10, 10)), slot=1)
        got = summarize([
            {**p1, "group": "m1", "take": False, "base": False, "ignored": [1, 2]},
            {**p2, "group": "m2", "take": True, "base": False},
        ])
        self.assertEqual(got, {
            "enemy_extra": 0.0, "own_saved": 0.0, "exchange": 0.0,
            "orders": 2, "groups": 2,
        })
        for key in METRICS:
            self.assertEqual(math.copysign(1.0, got[key]), 1.0)
        # Exact cancellation & extreme finite values
        hi = [
            make_row("a", 1e16, 0.1, 1e16 + 0.1),
            make_row("a", -1e16, 0.2, -1e16 + 0.2),
            make_row("a", 0.0, 0.0, 0.0),
        ]
        self.assertAlmostEqual(summarize(hi)["own_saved"], 0.1, places=12)
        big = [make_row("a", 1e308, 0.0, 1e308), make_row("b", 1e308, 0.0, 1e308)]
        self.assertEqual(summarize(big)["enemy_extra"], 1e308)

    def test_rejects_invalid_inputs_and_sum_mismatch(self):
        good = make_row()
        for bad in ([], None, {}, "rows", (good,), [None], ["x"]):
            with self.subTest(bad=str(bad)[:16]), self.assertRaises(ValueError):
                summarize(bad)
        for key in FIELDS:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                summarize([{k: v for k, v in good.items() if k != key}])
        bad_vals = {
            "group": ("", "   ", None, 1, True),
            "take": (0, 1, None, "true", 1.0),
            "base": (0, 1, None, "false", 0.0),
            "enemy_extra": (True, False, None, "1", math.nan, math.inf, -math.inf, 10**400),
            "own_saved": (True, None, math.nan, math.inf, -math.inf, 10**400),
            "exchange": (False, None, math.nan, math.inf, -math.inf, 10**400),
        }
        for key, values in bad_vals.items():
            for val in values:
                with self.subTest(key=key, val=str(val)[:16]), self.assertRaises(ValueError):
                    summarize([good, {**good, key: val}])
        # Float rounding tolerance accepted, tiny nonzero mismatch rejected
        self.assertAlmostEqual(
            summarize([make_row("g", 0.1, 0.2, 0.3)])["exchange"], 0.3, places=15
        )
        # Sum mismatch rejected even when take == base
        for take, base in ((True, False), (True, True), (False, False)):
            with self.subTest(mismatch=(take, base)), self.assertRaises(ValueError):
                summarize([make_row(enemy_extra=10.0, own_saved=-4.0, exchange=5.0, take=take, base=base)])
        with self.assertRaises(ValueError):
            summarize([make_row(enemy_extra=0.0, own_saved=0.0, exchange=1e-12)])
        with self.assertRaises(ValueError):
            summarize([make_row(enemy_extra=1e308, own_saved=1e308, exchange=1e308)])

    def test_module_size_and_imports(self):
        with open(mod.__file__, encoding="utf-8") as handle:
            src = handle.read()
        self.assertLessEqual(len(src.splitlines()), 60)
        tree = ast.parse(src)
        mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertEqual(mods, {"__future__", "fractions", "math",
                                "tools.net_branch_value", "tools.net_team_payoff"})


if __name__ == "__main__":
    unittest.main()
