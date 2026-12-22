"""Unit tests for tools.net_siege_coverage."""
from copy import deepcopy
import json
import unittest
from tools import net_league as lab, net_siege_coverage as cov


def _seat(age=2, built=None, produced=None, alive=None, **extra):
    return dict(age=age, built=built or {}, produced=produced or {}, alive=alive or {}, **extra)


def _row(game, players, status="timeout", time=2100, **extra):
    return dict(source="simulation", game=game,
                report=dict(status=status, time=time, players=players, extra_r=1), **extra)


class SiegeCoverageTest(unittest.TestCase):
    def test_single_synthetic_and_sparse_zeros(self):
        game = dict(block="b1", arm="candidate", map="open", seed=1, slot=1,
                    players=["sim-a", "sim-b"], teams=[1, 2], extra_g=True)
        p1 = _seat(age=2, built={"workshop": 0}, produced={"ram": 0}, alive={"town_center": 1}, team=1)
        p2 = _seat(age=4, built={"workshop": 1}, produced={"capped_ram": 2, "siege_ram": 1},
                   alive={"town_center": 0}, team=2)
        rows = [_row(game, {"1": p1, "2": p2}, slot=1, time=0, extra_row="ok")]
        before = deepcopy(rows)
        out = cov.summarize(rows)
        self.assertEqual(rows, before)
        json.dumps(out, allow_nan=False)
        self.assertTrue(out["diagnostic_only"])
        self.assertIn("without attributing", out["note"])
        arm = out["modes"]["1v1"]["arms"]["sim-a"]
        self.assertEqual((arm["matches"], arm["timeouts"]), (1, 1))
        self.assertEqual(arm["tested_seats"], dict(seats=1, castle_age=0, built_workshop=0,
                         produced_ram=0, no_town_center_alive=0, rams_produced=0))
        self.assertEqual(arm["all_seats"], dict(seats=2, castle_age=1, built_workshop=1,
                         produced_ram=1, no_town_center_alive=1, rams_produced=3))

    def test_real_league_schedule_and_subsets(self):
        batch = lab.games([741000])
        self.assertEqual(len(batch), 18)
        rows = []
        for g in batch:
            arm, players = lab.identify(g), {}
            for i, team in enumerate(g["teams"], 1):
                if i == g["slot"] and arm == lab.REFERENCE:
                    players[str(i)] = _seat(age=2, alive={"town_center": 1}, team=team)
                elif i == g["slot"] and arm == lab.NETWORK:
                    players[str(i)] = _seat(age=3, built={"workshop": 1}, alive={"town_center": 1}, team=team)
                elif i == g["slot"] and arm == lab.RULE:
                    players[str(i)] = _seat(age=3, built={"workshop": 2}, produced={"ram": 2, "capped_ram": 1},
                                            alive={"town_center": 1}, team=team)
                else:
                    players[str(i)] = _seat(age=3, alive={"town_center": 0 if arm == lab.RULE else 1}, team=team)
            status = "win" if arm == lab.RULE else ("draw" if arm == lab.NETWORK and g["slot"] == 1 else "timeout")
            rows.append(_row(g, players, status=status, time=1500.5 if status != "timeout" else 2100))
        out = cov.summarize(rows)
        self.assertEqual(out, cov.summarize(rows[::-1]))
        self.assertEqual((out["matches"], out["timeouts"]), (18, 10))
        for mode, n_games, n_seats in (("1v1", 2, 4), ("2v2", 4, 16)):
            arms = out["modes"][mode]["arms"]
            self.assertEqual(sorted(arms), sorted(lab.net_match_policy.ARMS))
            self.assertEqual(arms[lab.REFERENCE]["tested_seats"]["castle_age"], 0)
            self.assertEqual((arms[lab.NETWORK]["timeouts"], arms[lab.NETWORK]["tested_seats"]["built_workshop"],
                              arms[lab.NETWORK]["tested_seats"]["produced_ram"]), (n_games - 1, n_games, 0))
            rule = arms[lab.RULE]
            self.assertEqual((rule["matches"], rule["timeouts"], rule["tested_seats"]["rams_produced"]),
                             (n_games, 0, 3 * n_games))
            self.assertEqual((rule["all_seats"]["seats"], rule["all_seats"]["no_town_center_alive"]),
                             (n_seats, n_seats - n_games))
        self.assertEqual(cov.summarize([rows[1], rows[-1]])["matches"], 2)

    def test_rejects_bad_inputs(self):
        g = lab.games([741001])[0]
        ok = _row(g, {"1": _seat(age=3, alive={"town_center": 1}), "2": _seat(age=2)})
        rep = lambda **kw: [dict(ok, report=dict(ok["report"], **kw))]
        p1 = lambda **kw: rep(players={"1": _seat(**kw), "2": _seat()})
        bad_cases = [
            [], {}, "bad", [{k: v for k, v in ok.items() if k != "source"}], [dict(ok, source="game")],
            [ok, deepcopy(ok)], [ok, dict(ok, game=dict(g, block="other"))], [dict(ok, slot=2)],
            [dict(ok, game=dict(g, slot=3))], [dict(ok, game=dict(g, players=["a", "b", "c"]))],
            rep(status="loss"), rep(time=-1), rep(time=float("nan")), rep(time=float("inf")),
            rep(time=True), rep(seed=999), rep(players={"1": _seat()}), rep(players={1: _seat(), 2: _seat()}),
            rep(players={"01": _seat(), "2": _seat()}), p1(age=5), p1(age=True), p1(team=2),
            p1(built={"workshop": -1}), p1(produced={1: 1}), p1(alive={"town_center": True}),
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError, msg=bad):
                cov.summarize(bad)
