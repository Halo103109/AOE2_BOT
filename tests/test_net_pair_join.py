"""Unit tests for tools.net_pair_join."""

from __future__ import annotations

import copy
import json
import random
import unittest

from tools.net_pair_delta import summarize
from tools.net_pair_join import join
from tools.net_pair_schedule import plan


def _team_seats(game: dict[str, object], own: bool) -> list[int]:
    teams: list[int] = game["teams"]  # type: ignore[assignment]
    side = teams[game["slot"] - 1]  # type: ignore[index]
    return [i + 1 for i, t in enumerate(teams) if (t == side) is own]


def _make_result(game: dict[str, object], i: int) -> dict[str, object]:
    cand, rem = game["arm"] == "candidate", i % 4
    status, winners = (
        ("win", _team_seats(game, own=cand)) if rem == 0 else
        ("win", list(reversed(_team_seats(game, own=True)))) if rem == 1 else
        ("draw", []) if rem == 2 else ("timeout", None)
    )
    rec: dict[str, object] = {
        "game": copy.deepcopy(game), "source": "simulation", "status": status,
        "utility": 10.0 + i + (2.5 if cand else 0.0), "opportunities": 6,
        "changes": 2 if cand else 0, "ticks": 1200 + i,
        "block": "decoy", "arm": "decoy", "cluster": "decoy", "mode": "decoy", "outcome": 99,
    }
    if winners is not None:
        rec["winners"] = winners
    return rec


class JoinTest(unittest.TestCase):
    def test_one_v_one_order_outcomes_and_summarize(self) -> None:
        sched = plan(reference="ref", candidate="cand", opponents=[("e1",), ("e2",)],
                     maps=["arabia"], seeds=[1, 2])
        results = [_make_result(g, i) for i, g in enumerate(sched)]
        results[3]["winners"] = None
        results.reverse()
        snap = (copy.deepcopy(sched), copy.deepcopy(results))

        rows = join(sched, results)
        self.assertEqual((sched, results), snap)
        self.assertEqual([(r["block"], r["arm"]) for r in rows], [(g["block"], g["arm"]) for g in sched])
        self.assertEqual({r["mode"] for r in rows}, {"1v1"})
        self.assertEqual({r["cluster"] for r in rows}, {'["arabia",1]', '["arabia",2]'})
        self.assertEqual([r["outcome"] for r in rows[:4]], [0.0, 1.0, 0.5, 0.5])

        out = summarize(rows, draws=200, seed=7)
        self.assertEqual(list(out["modes"]), ["1v1"])
        self.assertEqual((out["modes"]["1v1"]["blocks"], out["modes"]["1v1"]["clusters"]), (8, 2))
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_two_v_two_rotations_and_team_outcomes(self) -> None:
        sched = plan(reference="ref", candidate="cand", opponents=[("a", "b")],
                     maps=["arena"], seeds=[0, 9], allies=["mate", "pal"])
        results = [_make_result(g, i) for i, g in enumerate(sched)]
        # Verify slot 1/2 vs 3/4 outcome from winning team [1, 2]
        for r in results[:8]:
            r["status"], r["winners"] = "win", [2, 1]
        random.Random(11).shuffle(results)

        rows = join(sched, results)
        self.assertEqual([(r["block"], r["arm"]) for r in rows], [(g["block"], g["arm"]) for g in sched])
        self.assertEqual({r["mode"] for r in rows}, {"2v2"})
        self.assertEqual({r["cluster"] for r in rows}, {'["arena",0]', '["arena",9]'})
        self.assertEqual([r["outcome"] for r in rows[:8]], [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

        out = summarize(rows, draws=200, seed=7)
        self.assertEqual(list(out["modes"]), ["2v2"])
        self.assertEqual((out["modes"]["2v2"]["blocks"], out["modes"]["2v2"]["clusters"]), (16, 2))

    def test_cross_map_composite_modes_and_cluster_json(self) -> None:
        sched = plan(reference="ref", candidate="cand", opponents=[("e",), ("a", "b")],
                     maps=["a,b", "név ✓"], seeds=[3, 8], allies=["mate"])
        results = [_make_result(g, i) for i, g in enumerate(sched)]
        for r in results:
            r["utility"] = int(r["utility"])
        rows = join(sched, list(reversed(results)))
        for row, game in zip(rows, sched):
            self.assertEqual(json.loads(row["cluster"]), [game["map"], game["seed"]])
        out = summarize(rows, draws=200, seed=7)
        self.assertEqual(list(out["modes"]), ["1v1", "2v2"])
        self.assertEqual((out["overall"]["blocks"], out["overall"]["clusters"]), (24, 4))

    def test_rejections(self) -> None:
        sched = plan(reference="ref", candidate="cand", opponents=[("e",), ("a", "b")],
                     maps=["arabia"], seeds=[1], allies=["mate"])
        base = [_make_result(g, i) for i, g in enumerate(sched)]
        i1 = next(i for i, r in enumerate(base) if len(r["game"]["players"]) == 2)
        i2 = next(i for i, r in enumerate(base) if len(r["game"]["players"]) == 4)
        ref_i = next(i for i, r in enumerate(base) if r["game"]["arm"] == "reference")
        cand_i = next(i for i, r in enumerate(base) if r["game"]["arm"] == "candidate")

        for bad_s, bad_r, exc in (
            (sched[:-1], base, ValueError), (tuple(sched), base, TypeError),
            (sched, tuple(base), TypeError), (sched, [None] + base[1:], TypeError),
            (sched, [], ValueError), (sched, base[:-1], ValueError),
            (sched, base + [copy.deepcopy(base[0])], ValueError),
        ):
            with self.assertRaises(exc):
                join(bad_s, bad_r)  # type: ignore[arg-type]

        dup = copy.deepcopy(base)
        dup[1] = copy.deepcopy(dup[0])
        with self.assertRaises(ValueError):
            join(sched, dup)

        mutations = [
            lambda r: r[0].__setitem__("source", "native"),
            lambda r: r[0].__setitem__("source", "stock"),
            lambda r: r[0].pop("source"),
            lambda r: r[0].__setitem__("game", "bad"),
            lambda r: r[0]["game"]["players"].reverse(),
            lambda r: r[0]["game"].__setitem__("map", "arena"),
            lambda r: r[0]["game"].__setitem__("seed", True),
            lambda r: r[0]["game"].__setitem__("seed", 1.0),
            lambda r: r[0]["game"].__setitem__("slot", True),
            lambda r: r[0]["game"].__setitem__("teams", [True, 2]),
            lambda r: r[0]["game"].__setitem__("extra", 1),
            lambda r: r[0]["game"].__setitem__("block", ["unhashable"]),
            lambda r: r[i1].update(status="loss", winners=[1]),
            lambda r: r[i1].update(status="win", winners=[]),
            lambda r: (r[i1].update(status="win"), r[i1].pop("winners", None)),
            lambda r: r[i1].update(status="win", winners=[3]),
            lambda r: r[i1].update(status="win", winners=[True]),
            lambda r: r[i1].update(status="win", winners=(1,)),
            lambda r: r[i2].update(status="win", winners=[1]),
            lambda r: r[i2].update(status="win", winners=[1, 1]),
            lambda r: r[i2].update(status="win", winners=[1, 3]),
            lambda r: r[i2].update(status="win", winners=[1, 2, 3]),
            lambda r: r[i1].update(status="draw", winners=[1]),
            lambda r: r[i1].update(status="timeout", winners=[2]),
            lambda r: r[i2].update(status="timeout", winners="none"),
            lambda r: r[cand_i].__setitem__("utility", float("nan")),
            lambda r: r[cand_i].__setitem__("utility", float("inf")),
            lambda r: r[cand_i].__setitem__("utility", True),
            lambda r: r[cand_i].__setitem__("utility", 10**400),
            lambda r: r[cand_i].__setitem__("opportunities", -1),
            lambda r: r[cand_i].__setitem__("opportunities", True),
            lambda r: r[cand_i].__setitem__("changes", -1),
            lambda r: r[cand_i].__setitem__("changes", 7),
            lambda r: r[ref_i].__setitem__("changes", 1),
        ]
        for idx, fn in enumerate(mutations):
            with self.subTest(mutation=idx):
                res = copy.deepcopy(base)
                fn(res)
                with self.assertRaises(ValueError):
                    join(sched, res)


if __name__ == "__main__":
    unittest.main()
