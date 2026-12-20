"""Synthetic census checks: only commands the work conversion consumes count as selected."""
from __future__ import annotations

from copy import deepcopy
import random
import unittest

from tools import sim_catalog_effects as cfx, sim_data, sim_work as w, sim_work_effects as fx

FIELDS = {"multipliers": {"16": 1.0}}
# Synthetic civilization ids and names. Only aztecs, koreans and slavs are fixed by the converter.
CIVS = {1: "herders", 2: "foragers", 3: "goths", 5: "japanese", 12: "hunters", 15: "aztecs",
        18: "koreans", 23: "slavs", 40: "dravidians", 43: "romans"}
HIDDEN = {  # tid: (civ, trigger, commands), values are synthetic
    383: (1, None, [[5, 592, -1, 13, 1.5], [5, 590, -1, 13, 1.5]]),
    389: (12, None, [[5, 122, -1, 13, 1.2], [5, 216, -1, 13, 1.2]]),
    524: (2, None, [[5, 120, -1, 13, 1.1], [5, 354, -1, 13, 1.1]]),
    887: (43, None, [[5, -1, 4, 13, 1.05], [5, 259, -1, 13, 1.1], [5, 214, -1, 13, 1.1],
                     [5, 50, -1, 13, 1.2], [5, 1187, -1, 13, 1.2]]),
    844: (40, None, [[4, -1, 21, 14, 5], [4, 56, -1, 14, 3], [4, 57, -1, 14, 3]]),
    402: (3, None, [[4, 122, -1, 14, 15], [4, 216, -1, 14, 15]]),
    306: (5, 104, [[5, -1, 21, 13, 1.05], [5, -1, 21, 0, 2.0]]),
    422: (5, 101, [[5, -1, 21, 13, 1.1]]),
    423: (5, 102, [[5, -1, 21, 13, 1.1]]),
    424: (5, 103, [[5, -1, 21, 13, 1.1]]),
}
TREES = {15: [[4, -1, 4, 14, 3]], 18: [[5, 124, -1, 13, 1.2], [5, 220, -1, 13, 1.2]],
         23: [[5, 259, -1, 13, 1.1], [5, 214, -1, 13, 1.1], [5, 50, -1, 13, 1.15], [5, 1187, -1, 13, 1.15]]}
PUBLIC = {  # tid: (key, commands) of shared research
    213: ("wheelbarrow", [[5, -1, 4, 14, 1.25], [5, -1, 4, 5, 1.1]]),
    249: ("hand_cart", [[5, -1, 4, 14, 1.5], [5, -1, 4, 5, 1.1]]),
    13: ("heavy_plow", [[4, 259, -1, 14, 1], [4, 214, -1, 14, 1], [1, 36, 1, -1, 125]]),
    906: ("fishing_lines", [[5, -1, 21, 13, 1.2], [4, -1, 21, 14, 5]]),
    65: ("gillnets", [[5, -1, 21, 13, 1.1], [4, -1, 21, 14, 5]]),
    202: ("double_bit_axe", [[5, 123, -1, 13, 1.2], [5, 218, -1, 13, 1.2]]),
    101: ("feudal_age", []), 102: ("castle_age", []), 103: ("imperial_age", []),
}


def fixture():
    eid = iter(range(500, 600))
    cache = {"civs": {}, "techs": {}, "effects": {}, "units": {}, "economy": {"workers": {}}}
    index = {"civilizations": {}, "techs": {}, "tech_keys": {}, "types": {"fishing_ship": {"id": 13}}}

    def grant(commands):
        if not commands:
            return -1
        key = next(eid)
        cache["effects"][str(key)] = deepcopy(commands)
        return key

    for cid, name in CIVS.items():
        index["civilizations"][name] = {"id": cid}
        cache["civs"][str(cid)] = {"id": cid, "tree": name.title(), "tree_effect_id": grant(TREES.get(cid)),
                                   "team_effect_id": -1}
    for tid, (cid, trigger, commands) in HIDDEN.items():
        cache["techs"][str(tid)] = {"civ_id": cid, "producer_id": -1, "name": f"C-Bonus {tid}",
                                    "required": [] if trigger is None else [trigger],
                                    "required_count": int(trigger is not None), "effect_id": grant(commands)}
    for tid, (key, commands) in PUBLIC.items():
        index["techs"][key] = {"id": tid}
        index["tech_keys"][f"tech{tid}"] = key
        cache["techs"][str(tid)] = {"civ_id": -1, "effect_id": grant(commands)}
    workers = cache["economy"]["workers"]
    for uid in (122, 216, 56, 57, 259, 214):
        workers[str(uid)] = {"capacity": 10}
    for uid, role in ((123, "VMLUM"), (218, "VFLUM")):
        workers[str(uid)] = {"capacity": 10, "role": role,
                             "tasks": [{"input": sim_data.RESOURCES.index("wood")}]}
    workers["13"] = {"capacity": 15}
    cache["units"]["13"] = {"class_id": 21, "capacity": 15}
    return cache, index


def convert(cache, index):
    """Run the existing converters on the fixture so it holds only commands they accept."""
    sources = {name: {} for name in w.SOURCES}
    w.effects.workers(sources, w.SOURCES, cache, index)
    w.effects.growth(cache, index, {"farm": {"rate": 0.4, "capacity": 175}, "fish_trap": {"capacity": 15}})
    doc = {"civilizations": {n: {"effects": []} for n in CIVS.values()},
           "types": {"fishing_ship": {"capacity": 15}},
           "techs": {n: {"effects": [{"targets": ["fishing_ship"], "add": {"capacity": 5}}]}
                     for n in ("fishing_lines", "gillnets")}}
    w.effects.unit_effects(doc, cache, index)
    w.boat_upgrades(doc, cache, index)
    return cfx.farm_bonus(cache, 13), cfx.worker_rate(cache, 202)


def census(cache, index, roles=w.SOURCES):
    return fx.coverage(cache, index, roles, FIELDS)


def add(cache, origin, key, row):
    eid = (cache["civs"][str(key)][origin + "_effect_id"] if origin in ("tree", "team")
           else cache["techs"][str(key)]["effect_id"])
    cache["effects"][str(eid)].append(row)


class AppliedCommandCensus(unittest.TestCase):
    def setUp(self):
        self.cache, self.index = fixture()
        self.assertEqual(convert(self.cache, self.index), ({"farm": 125}, {"wood": 1.2}))

    def test_converted_fixture_counts_only_selected(self):
        res = census(self.cache, self.index)
        self.assertEqual((res["selected"], res["neutral"], res["deferred"], res["total"]), (38, 0, 0, 38))
        self.assertEqual(res["command_groups"], 19)
        self.assertEqual(res["by_deferred_source"], {})

    def test_extra_command_in_whitelisted_source_is_deferred(self):
        # The converters still accept every source, but nothing consumes the added commands.
        for origin, key, row, scope in (
                ("tree", 15, [5, 120, -1, 13, 1.5], "civilization"),    # new rate in an applied tree
                ("research", 887, [4, 259, -1, 14, 2], "civilization"),  # right target, other attribute
                ("research", 389, [5, 120, -1, 13, 1.2], "civilization"),  # rate on another source's forms
                ("research", 213, [5, -1, 4, 13, 1.1], "unassigned"),   # same class, work speed
                ("research", 13, [1, 36, 0, -1, 50], "unassigned"),     # farm store set, not added
        ):
            with self.subTest(origin=origin, key=key):
                cache = deepcopy(self.cache)
                add(cache, origin, key, row)
                convert(cache, self.index)
                res = census(cache, self.index)
                self.assertEqual((res["selected"], res["deferred"]), (38, 1))
                self.assertEqual(res["by_deferred_source"], {f"{origin}:{key}": 1})
                name = CIVS[key] if origin == "tree" else CIVS.get(self.cache["techs"][str(key)]["civ_id"])
                expected = {"civilization": {}, "team": {}, "unassigned": 0}
                if scope == "unassigned":
                    expected["unassigned"] = 1
                else:
                    expected[scope] = {name: 1}
                self.assertEqual(res["by_deferred_scope"], expected)

    def test_applied_command_in_other_origin_or_source_stays_deferred(self):
        cache = deepcopy(self.cache)
        cache["civs"]["15"]["team_effect_id"] = 700
        cache["effects"]["700"] = [[4, -1, 4, 14, 3]]  # tree:15 command granted as a team bonus
        cache["techs"]["765"] = {"civ_id": -1, "effect_id": 701}
        self.index["techs"]["shared"] = {"id": 765}
        cache["effects"]["701"] = [[5, -1, 4, 14, 1.25]]  # research:213 command in another research
        res = census(cache, self.index)
        self.assertEqual((res["selected"], res["deferred"]), (38, 2))
        self.assertEqual(res["by_deferred_scope"], {"civilization": {}, "team": {"aztecs": 1}, "unassigned": 1})

    def test_excluded_goths_rate_and_resource_commands_stay_deferred(self):
        cache = deepcopy(self.cache)
        add(cache, "research", 402, [5, 122, -1, 13, 0.8])
        add(cache, "research", 402, [1, 16, 1, -1, 5])
        convert(cache, self.index)
        res = census(cache, self.index)
        self.assertEqual((res["selected"], res["deferred"]), (38, 2))
        self.assertEqual(res["by_deferred_scope"]["civilization"], {"goths": 2})

    def test_neutral_commands_including_resource_multiplier(self):
        cache = deepcopy(self.cache)
        cache["civs"]["15"]["team_effect_id"] = 700
        cache["effects"]["700"] = [[6, 16, -1, -1, 1.0], [4, 120, -1, 14, 0], [6, 16, -1, -1, 1.1]]
        res = census(cache, self.index)
        self.assertEqual((res["selected"], res["neutral"], res["deferred"]), (38, 2, 1))

    def test_no_effect_marker_is_empty(self):
        cache, index = fixture()
        for civ in cache["civs"].values():
            civ["tree_effect_id"] = civ["team_effect_id"] = -1
        for tech in cache["techs"].values():
            tech["effect_id"] = -1
        res = census(cache, index)
        self.assertEqual((res["total"], res["command_groups"]), (0, 0))

    def test_missing_or_malformed_sources_fail(self):
        def broken(change):
            cache, index = deepcopy(self.cache), deepcopy(self.index)
            change(cache, index)
            return cache, index

        cases = {
            "missing tree effect": lambda c, i: c["effects"].pop(str(c["civs"]["15"]["tree_effect_id"])),
            "missing team effect": lambda c, i: c["civs"]["15"].update(team_effect_id=999),
            "missing research effect": lambda c, i: c["techs"]["213"].update(effect_id=999),
            "missing hidden effect": lambda c, i: c["effects"].pop(str(c["techs"]["887"]["effect_id"])),
            "indexed tech absent": lambda c, i: c["techs"].pop("249"),
            "string identifier": lambda c, i: c["techs"]["213"].update(effect_id="501"),
            "null identifier": lambda c, i: c["civs"]["18"].update(team_effect_id=None),
            "below marker": lambda c, i: c["civs"]["18"].update(team_effect_id=-2),
        }
        for name, change in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                census(*broken(change))

    def test_repeated_or_invalid_applied_commands_are_rejected(self):
        cases = {
            "repeated tree": ("tree", 15, [4, -1, 4, 14, 3]),
            "repeated farm store": ("research", 13, [1, 36, 1, -1, 125]),
            "repeated neutral": ("research", 213, [5, -1, 4, 14, 1]),
            "fractional capacity": None,
            "negative rate": None,
            "non-finite deferred": ("research", 389, [5, 120, -1, 13, float("nan")]),
            "text amount": ("tree", 23, [5, 124, -1, 13, "1.2"]),
        }
        for name, row in cases.items():
            cache = deepcopy(self.cache)
            if name == "fractional capacity":
                cache["effects"][str(cache["civs"]["15"]["tree_effect_id"])] = [[4, -1, 4, 14, 2.5]]
            elif name == "negative rate":
                cache["effects"][str(cache["techs"]["524"]["effect_id"])][0][4] = -1.1
            else:
                add(cache, *row)
            with self.subTest(name), self.assertRaises(ValueError):
                census(cache, self.index)

    def test_shuffled_rows_and_sources_give_the_same_census(self):
        expected = census(self.cache, self.index)
        cache = deepcopy(self.cache)
        add(cache, "tree", 15, [5, 120, -1, 13, 1.5])
        add(cache, "research", 402, [5, 122, -1, 13, 0.8])
        reference = census(cache, self.index)
        for seed in (0, 7, 17):
            rng = random.Random(seed)
            mixed = deepcopy(cache)
            for rows in mixed["effects"].values():
                rng.shuffle(rows)
            mixed["techs"] = dict(sorted(mixed["techs"].items(), key=lambda kv: rng.random()))
            with self.subTest(seed=seed):
                self.assertEqual(census(mixed, self.index), reference)
        self.assertEqual(reference["deferred"] - expected["deferred"], 2)

    def test_reduced_roles_drop_only_role_targets(self):
        roles = {"berry": w.SOURCES["berry"]}
        res = census(self.cache, self.index, roles)
        # Class-wide (4, 21), field and berry commands stay relevant and selected.
        self.assertEqual((res["selected"], res["deferred"]), (20, 0))

    def test_applied_table_keeps_the_reviewed_source_scope(self):
        research = {k for o, k in fx.APPLIED if o == "research"}
        self.assertEqual({k for o, k in fx.APPLIED if o == "tree"}, {15, 18, 23})
        self.assertEqual(research, {12, 13, 14, 55, 65, 182, 202, 203, 213, 221, 249, 278, 279, 300, 306,
                                    383, 385, 389, 402, 422, 423, 424, 524, 637, 844, 887, 906})
        self.assertTrue(set(cfx.WORK) <= research)
        self.assertNotIn(("team", 15), fx.APPLIED)


if __name__ == "__main__":
    unittest.main()
