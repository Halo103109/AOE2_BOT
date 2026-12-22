"""Unit tests for tools.net_pair_schedule."""

from __future__ import annotations

import copy
import json
import unittest

from tools.net_pair_schedule import plan, validate

KEYS = {"block", "arm", "map", "seed", "slot", "players", "teams"}


def _base(**changes):
    args = dict(
        reference="ref",
        candidate="cand",
        opponents=[("enemy",), ("a", "b")],
        maps=["arabia", "arena"],
        seeds=[7, 0, 42],
        allies=["mate", "pal"],
    )
    args.update(changes)
    return args


def _pairs(games):
    blocks = {}
    for game in games:
        blocks.setdefault(game["block"], {})[game["arm"]] = game
    return blocks


class PlanShapeTest(unittest.TestCase):
    def test_one_v_one_mirrors_both_seats(self):
        games = plan(
            reference="ref", candidate="cand", opponents=[("enemy",)],
            maps=["arabia"], seeds=[3],
        )
        self.assertEqual(
            [(g["arm"], g["slot"], g["players"], g["teams"]) for g in games],
            [
                ("reference", 1, ["ref", "enemy"], [1, 2]),
                ("candidate", 1, ["cand", "enemy"], [1, 2]),
                ("reference", 2, ["enemy", "ref"], [1, 2]),
                ("candidate", 2, ["enemy", "cand"], [1, 2]),
            ],
        )
        for game in games:
            self.assertEqual(set(game), KEYS)
            self.assertEqual((game["map"], game["seed"]), ("arabia", 3))
        self.assertEqual(games[0]["block"], games[1]["block"])
        self.assertEqual(games[2]["block"], games[3]["block"])
        self.assertNotEqual(games[0]["block"], games[2]["block"])

    def test_two_v_two_rotates_slot_and_side_with_fixed_mate(self):
        games = plan(
            reference="ref", candidate="cand", opponents=[("a", "b")],
            maps=["arena"], seeds=[1], allies=["mate"],
        )
        self.assertEqual(len(games), 8)
        self.assertEqual(
            [(g["slot"], g["players"]) for g in games if g["arm"] == "candidate"],
            [
                (1, ["cand", "mate", "a", "b"]),
                (2, ["mate", "cand", "a", "b"]),
                (3, ["a", "b", "cand", "mate"]),
                (4, ["a", "b", "mate", "cand"]),
            ],
        )
        for game in games:
            self.assertEqual(game["teams"], [1, 1, 2, 2])
        sides = {g["teams"][g["slot"] - 1] for g in games}
        self.assertEqual(sides, {1, 2})
        for pair in _pairs(games).values():
            ref, cand = pair["reference"], pair["candidate"]
            slot = ref["slot"]
            self.assertEqual(ref["players"][slot - 1], "ref")
            self.assertEqual(cand["players"][slot - 1], "cand")
            diff = [i for i in range(4) if ref["players"][i] != cand["players"][i]]
            self.assertEqual(diff, [slot - 1])

    def test_counts_cover_maps_seeds_lineups_and_allies(self):
        games = plan(**_base())
        # per map/seed: 1v1 has 2 seats x 2 arms; 2v2 has 2 allies x 4 slots x 2 arms
        self.assertEqual(len(games), 2 * 3 * (4 + 16))
        blocks = _pairs(games)
        self.assertEqual(len(blocks), len(games) // 2)
        self.assertTrue(all(set(p) == {"reference", "candidate"} for p in blocks.values()))
        layouts = {(g["map"], g["seed"], g["slot"], tuple(g["players"])) for g in games}
        self.assertEqual(len(layouts), len(games))
        self.assertEqual({g["seed"] for g in games}, {7, 0, 42})

    def test_stable_and_fresh_output(self):
        first = plan(**_base())
        second = plan(**_base())
        self.assertEqual(first, second)
        first[0]["players"].append("x")
        self.assertNotEqual(first[0]["players"], second[0]["players"])
        self.assertEqual(plan(**_base()), second)

    def test_special_characters_round_trip(self):
        odd = ['he said "hi"', "a,b", "név ✓", "line\nbreak", '["json"]', "pair:x"]
        games = plan(
            reference=odd[0], candidate=odd[1], opponents=[(odd[2],), (odd[3], odd[4])],
            maps=[odd[5], "m\\ap"], seeds=[0, 2**40], allies=[" "],
        )
        names = {p for g in games for p in g["players"]}
        self.assertTrue(set(odd[:5]) <= names)
        self.assertEqual(len(_pairs(games)), len(games) // 2)
        for game in games:
            self.assertTrue(game["block"].isascii())
        validate(json.loads(json.dumps(games)))

    def test_same_names_are_checked_by_position(self):
        games = plan(
            reference="ref", candidate="cand",
            opponents=[("cand",), ("ref",), ("x", "x"), ("ref", "cand")],
            maps=["m"], seeds=[5], allies=["ref", "cand"],
        )
        validate(games)
        mirror = [g for g in games if g["players"] == ["ref", "ref", "x", "x"]]
        self.assertEqual(sorted(g["slot"] for g in mirror), [1, 2])
        self.assertEqual(len(_pairs(games)), len(games) // 2)

    def test_reordered_enemies_are_distinct_lineups(self):
        games = plan(
            reference="ref", candidate="cand", opponents=[("a", "b"), ("b", "a")],
            maps=["m"], seeds=[0], allies=["mate"],
        )
        self.assertEqual(len(games), 16)


class PlanInputTest(unittest.TestCase):
    def check(self, error, **changes):
        with self.assertRaises(error):
            plan(**_base(**changes))

    def test_keyword_only(self):
        with self.assertRaises(TypeError):
            plan("ref", "cand", [("e",)], ["m"], [0])  # type: ignore[misc]

    def test_identifiers(self):
        self.check(ValueError, reference="")
        self.check(TypeError, candidate=3)
        self.check(ValueError, candidate="ref")
        self.check(ValueError, maps=["m", ""])
        self.check(TypeError, maps="arabia")
        self.check(ValueError, opponents=[("",)])
        self.check(TypeError, opponents=[("e", None)])
        self.check(TypeError, opponents=["ab"])
        self.check(TypeError, allies=[b"mate"])

    def test_collections(self):
        self.check(ValueError, maps=[])
        self.check(ValueError, seeds=[])
        self.check(ValueError, opponents=[])
        self.check(ValueError, opponents=[()])
        self.check(ValueError, opponents=[("a", "b", "c")])
        self.check(ValueError, opponents=[("e",), ("e",)])
        self.check(ValueError, maps=["m", "m"])
        self.check(ValueError, allies=["mate", "mate"])

    def test_seeds(self):
        self.check(ValueError, seeds=[1, 2, 1])
        self.check(ValueError, seeds=[-1])
        self.check(TypeError, seeds=[True])
        self.check(TypeError, seeds=[1.0])
        self.check(TypeError, seeds=["1"])
        self.check(TypeError, seeds={1, 2})

    def test_teammates(self):
        self.check(ValueError, allies=())
        self.check(ValueError, opponents=[("e",)])
        games = plan(**_base(opponents=[("e",)], allies=()))
        self.assertEqual(len(games), 2 * 3 * 4)


class ValidateTest(unittest.TestCase):
    def setUp(self):
        self.games = plan(**_base())

    def reject(self, games, error=ValueError):
        with self.assertRaises(error):
            validate(games)

    def find(self, **match):
        for index, game in enumerate(self.games):
            if all(game[k] == v for k, v in match.items()):
                return index
        raise AssertionError(match)

    def test_accepts_plan_and_json(self):
        self.assertIsNone(validate(self.games))
        validate(json.loads(json.dumps(self.games)))
        validate(list(reversed(self.games)))

    def test_container_and_fields(self):
        self.reject(tuple(self.games), TypeError)
        self.reject([])
        self.reject([None], TypeError)
        for key in ("block", "players", "teams"):
            games = copy.deepcopy(self.games)
            del games[0][key]
            self.reject(games)

    def test_planned_games_are_not_results(self):
        games = copy.deepcopy(self.games)
        games[0]["winner"] = 1
        self.reject(games)
        games = copy.deepcopy(self.games)
        games[5]["result"] = "win"
        self.reject(games)

    def test_missing_game_breaks_pair(self):
        games = copy.deepcopy(self.games)
        del games[3]
        self.reject(games)

    def test_missing_seat_or_rotation(self):
        index = self.find(slot=2, players=["enemy", "ref"])
        games = [g for g in self.games if g["block"] != self.games[index]["block"]]
        self.reject(games)
        index = self.find(slot=3, players=["a", "b", "ref", "pal"])
        games = [g for g in self.games if g["block"] != self.games[index]["block"]]
        self.reject(games)

    def test_missing_lineup_for_one_seed(self):
        drop = {g["block"] for g in self.games
                if g["seed"] == 42 and g["map"] == "arena" and len(g["players"]) == 2}
        games = [g for g in self.games if g["block"] not in drop]
        self.reject(games)

    def test_duplicates(self):
        self.reject(self.games + [copy.deepcopy(self.games[0])])
        self.reject(self.games + copy.deepcopy(self.games[:2]))
        games = copy.deepcopy(self.games)
        games[1] = copy.deepcopy(games[0])
        self.reject(games)

    def test_non_distinct_seeds(self):
        games = copy.deepcopy(self.games)
        for game in games:
            if game["seed"] == 42:
                game["seed"] = 7
        self.reject(games)
        games = copy.deepcopy(self.games)
        games[0]["seed"] = True
        self.reject(games, TypeError)
        games[0]["seed"] = -1
        self.reject(games)

    def test_pair_must_differ_only_at_slot(self):
        index = self.find(arm="candidate", slot=1, players=["cand", "mate", "a", "b"])
        games = copy.deepcopy(self.games)
        games[index]["players"][3] = "z"
        self.reject(games)
        games = copy.deepcopy(self.games)
        games[index]["players"][1] = "pal"
        self.reject(games)
        games = copy.deepcopy(self.games)
        games[index]["map"] = "arabia" if games[index]["map"] == "arena" else "arena"
        self.reject(games)

    def test_misplaced_slot(self):
        index = self.find(arm="candidate", slot=1, players=["cand", "enemy"])
        games = copy.deepcopy(self.games)
        games[index - 1]["slot"] = 2
        games[index]["slot"] = 2
        self.reject(games)
        games = copy.deepcopy(self.games)
        games[index]["slot"] = 9
        self.reject(games)
        games[index]["slot"] = 0
        self.reject(games)

    def test_swapped_rotation_positions(self):
        games = copy.deepcopy(self.games)
        index = self.find(arm="reference", slot=1, players=["ref", "mate", "a", "b"])
        for game in games[index:index + 2]:
            game["players"][0], game["players"][1] = game["players"][1], game["players"][0]
        self.reject(games)

    def test_forged_control(self):
        index = self.find(arm="reference", slot=2, players=["enemy", "ref"])
        games = copy.deepcopy(self.games)
        games[index]["players"][1] = "other"
        self.reject(games)
        games = copy.deepcopy(self.games)
        games[index]["arm"] = "candidate"
        self.reject(games)
        games = copy.deepcopy(self.games)
        for game in games:
            if game["arm"] == "candidate":
                game["players"][game["slot"] - 1] = "ref"
        self.reject(games)
        games = copy.deepcopy(self.games)
        games[index]["arm"] = "control"
        self.reject(games)

    def test_tampered_block_label(self):
        games = copy.deepcopy(self.games)
        games[0]["block"] = games[1]["block"] = "renamed"
        self.reject(games)
        games = copy.deepcopy(self.games)
        games[0]["block"] = games[2]["block"]
        self.reject(games)

    def test_two_v_two_needs_teammate_layout(self):
        index = self.find(arm="reference", slot=1, players=["ref", "mate", "a", "b"])
        for teams in ([1, 2, 2, 2], [1, 2, 1, 2], [1, 1, 2], [True, 1, 2, 2]):
            games = copy.deepcopy(self.games)
            games[index]["teams"] = teams
            games[index + 1]["teams"] = list(teams)
            self.reject(games, (TypeError, ValueError))
        games = copy.deepcopy(self.games)
        for game in games[index:index + 2]:
            del game["players"][1]
            game["teams"] = [1, 2, 2]
        self.reject(games)
        games = copy.deepcopy(self.games)
        games[index]["players"][1] = ""
        self.reject(games)

    def test_same_ai_on_other_positions_is_allowed(self):
        games = plan(**_base(opponents=[("ref",), ("cand", "ref")], allies=["cand"]))
        validate(games)
        self.assertTrue(any(g["players"].count("ref") == 2 for g in games))


if __name__ == "__main__":
    unittest.main()
