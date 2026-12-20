"""Synthetic compiler checks plus optional local cache validation. Never start a game or AI."""
from __future__ import annotations

from copy import deepcopy
import json
import unittest

from sim.civilizations import derive
from tools import sim_catalog as catalog
from tools import sim_catalog_effects as effects
from tools import sim_data as data
from tools import sim_profile as base


def tiny_cache(commands):
    return {"techs": {"202": {"id": 202, "effect_id": 7}}, "effects": {"7": commands}}


class CatalogTests(unittest.TestCase):
    def test_primary_damage_class_only(self):
        melee = dict(attack=7, armors={"3": 2, "4": 1}, pierce=False)
        self.assertEqual(effects.component(melee, 4, 9, 4 * 256 + 2), ("add", "attack", 2))
        self.assertIsNone(effects.component(melee, 4, 9, 3 * 256 + 1))
        self.assertIsNone(effects.component(melee, 4, 8, 11 * 256 + 1))
        self.assertEqual(effects.component(melee, 4, 8, 3 * 256 + 1), ("add", "shield", 1))
        self.assertIsNone(effects.component(melee, 4, 8, 4 * 256 + 255))
        self.assertIsNone(effects.component(melee, 5, 9, 1.2))
        self.assertRaises(ValueError, effects.component, melee, 4, 1, float("inf"))

    def test_exact_class_expansion_and_unsupported_commands(self):
        cache = tiny_cache([[4, -1, 6, 9, 1025], [5, 1, -1, 104, 0.5], [3, 1, 2, -1, 0],
                            [4, 999, -1, 1, 10], [4, 2, -1, 9, 3000]])
        cache["units"] = {"1": {"class_id": 6}, "2": {"class_id": 12}}
        specs = {name: {"attack": 7, "cost": {"wood": 10}} for name in ["alpha", "beta"]}
        patches, omitted = effects.translate(cache, {1: "alpha", 2: "beta"}, specs, 202)
        self.assertEqual(patches, [{"targets": ["alpha"], "add": {"attack": 1}, "cost": {"wood": 0.5}}])
        self.assertEqual(sum(omitted.values()), 3)
        self.assertEqual(specs["alpha"]["attack"], 7)

    def test_two_worker_records_are_one_modifier(self):
        cache = tiny_cache([[5, 1, -1, 13, 1.2], [5, 2, -1, 13, 1.2]])
        cache["economy"] = {"workers": {str(i): dict(role=role, tasks=[{"input": 1}])
                                         for i, role in enumerate(("VMLUM", "VFLUM"), 1)}}
        self.assertEqual(effects.worker_rate(cache, 202), {"wood": 1.2})
        cache["effects"]["7"][1][-1] = 1.1
        self.assertRaises(ValueError, effects.worker_rate, cache, 202)
        cache["effects"]["7"].pop()
        self.assertRaises(ValueError, effects.worker_rate, cache, 202)

    def test_civ_gold_cost_is_not_stone(self):
        cache = {"effects": {"1": [[101, 4, 3, 2, 0.75], [103, 4, -1, 2, 0.5],
                                   [101, 4, 0, 0, 0], [102, -1, -1, -1, 4]]}}
        specs = {"example": dict(cost={"food": 50, "stone": 10, "gold": 20})}
        rows = effects.civ_research(cache, {"tree_effect_id": 1}, {4: "example"}, specs)
        self.assertEqual(rows, [{"targets": ["example"], "cost": {"gold": 0.75}, "multiply": {"seconds": 0.5}}])

    def test_shadow_tech_and_conversion_evidence(self):
        cache = tiny_cache([[3, 1, 2, -1, 0]])
        cache["techs"]["202"].update(producer_id=-1, required_count=1, required=[8])
        cache["triggers"] = {"2": dict(trigger=202, via=[202], relation="upgrade")}
        self.assertEqual(catalog.upgrade(cache, {1: "a", 2: "b"}, 2), (8, [8, 202], [1]))
        cache["effects"]["7"][0][2] = 5
        self.assertRaisesRegex(ValueError, "no supported source", catalog.upgrade, cache, {1: "a", 2: "b"}, 2)
        cache["techs"]["202"]["required"].append(9)
        self.assertRaisesRegex(ValueError, "ambiguous", catalog.upgrade, cache, {1: "a", 2: "b"}, 2)

    def test_alternative_site_does_not_leak_between_civilizations(self):
        entry = dict(kind="tech", id=3, building_id=2)
        site = dict(kind="building", id=2, building_id=2)
        cache = dict(civs={"1": dict(id=1, entries=[site, entry]),
                           "2": dict(id=2, entries=[site, dict(entry, building_id=1)])},
                     techs={"3": dict(id=3, research_locations=[[1, 5], [2, 5]])})
        techs = {"item": dict(producer="normal", seconds=5)}
        args = cache, {1: "normal", 2: "other"}, techs, {3: "item"}
        notes = catalog.extra_producers(*args)
        self.assertEqual(notes[0]["reason"], "civilization_specific_only")
        self.assertNotIn("producers", techs["item"])
        del cache["civs"]["2"]
        catalog.extra_producers(*args)
        self.assertEqual(techs["item"]["producers"], ["other"])

    def test_dependency_closure_honors_alternates_and_bypass(self):
        types = {k: {} for k in ["town_center", "villager", "a", "b", "fort"]}
        techs = {"next": dict(age=1, new_age=2, producer="town_center", requires_any=["a", "b"],
                              min_required=2, bypass_any=["fort"]),
                 "craft": dict(age=2, producer="a", producers=["b"])}
        self.assertEqual(catalog.reachable(types, techs, ["a"]), (2, []))
        self.assertEqual(catalog.reachable(types, techs, ["a", "fort"]), (1, ["craft", "next"]))
        self.assertEqual(catalog.reachable(types, techs, ["a", "b"]), (2, ["craft"]))

    def test_local_outputs_only(self):
        self.assertEqual(catalog.destination(catalog.DEFAULT), catalog.DEFAULT)
        for folder in (data.ROOT, data.WORK, data.WORK / ".." / "other", data.ROOT / "experiments"):
            self.assertRaises(ValueError, catalog.destination, folder)

    def test_public_summary_has_counts_only(self):
        doc = data.load(catalog.PUBLIC)
        self.assertEqual(doc["schema"], "sim.catalog.coverage.v1")
        self.assertEqual(doc["objects"]["retained_names"], len(base.ALIASES))
        self.assertEqual(doc["research"]["retained_names"], len(base.TECHS))
        self.assertEqual(doc["civilizations"]["indexed"], doc["civilizations"]["derived_through_age_four"])
        self.assertFalse(doc["calibrated"])
        self.assertFalse(doc["civilizations"]["complete_bonuses"])
        for key in ("units", "unit_keys", "tech_keys", "entries", "name_zh", "cost", "attacks"):
            self.assertNotIn(f'"{key}":', json.dumps(doc))


@unittest.skipUnless(data.LOCAL_RULES.is_file(), "private normalized Build cache is not installed")
class LocalCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = data.load(data.LOCAL_RULES)
        data.checked(cls.cache, data.load(data.PIN), data.load(data.BASELINE))
        cls.doc, cls.index = catalog.convert(cls.cache, data.load(base.REFERENCE))
        cls.rules = catalog.validate(cls.doc, cls.index)

    def test_hash_and_complete_alias_lookup(self):
        self.assertEqual(data.load(catalog.PUBLIC), catalog.coverage(self.doc, self.index))
        self.assertEqual(self.index["unit_keys"]["id1258"], "ram")
        self.assertEqual(self.index["unit_keys"]["id141"], "town_center")
        self.assertEqual(self.index["tech_keys"]["tech197"], "pikes")
        self.assertEqual(set(self.index["lines"]), set(self.cache["lines"]))
        self.assertEqual(set(self.index["units"]), set(self.cache["units"]))
        self.assertEqual(set(self.index["research"]), set(self.cache["techs"]))
        self.assertNotIn("gate", self.rules.types)
        changed = deepcopy(self.doc)
        changed["types"]["knight"]["hp"] += 1
        self.assertRaisesRegex(ValueError, "checksum", catalog.validate, changed, self.index)

    def test_progression_and_multiple_upgrade_lines(self):
        before = self.rules.types["town_center"]
        techs = ["feudal", "castle_age", "imperial", "medium_warships", "heavy_warships",
                 "crossbows", "upgrade_arbalester", "forging", "fletching"]
        units, _, _, _, aliases, _ = derive(self.rules, "", techs)
        self.assertEqual(aliases["galley"], "galleon")
        self.assertEqual(aliases["fire_galley"], "fast_fire_ship")
        self.assertEqual(aliases["archer"], "arbalester")
        self.assertEqual(units["town_center"].shield, self.cache["units"]["142"]["armors"]["3"])
        self.assertGreater(units["town_center"].shield, before.shield)
        self.assertEqual(units["crossbowman"].attack, self.rules.types["crossbowman"].attack + 1)
        self.assertEqual(units["knight"].attack, self.rules.types["knight"].attack + 1)
        self.assertEqual(dict(units["knight"].attacks)[4], units["knight"].attack)
        self.assertEqual(units["villager"].producer, "town_center")
        self.assertEqual(self.rules.types["town_center"], before)

    def test_economy_and_variants_are_seat_local(self):
        r = self.rules
        _, _, rates, supplies, _, _ = derive(r, "celts", ["double_bit_axe", "horse_collar"])
        self.assertGreater(rates["wood"], r.rates["wood"])
        self.assertGreater(supplies["farm"][1], r.supplies["farm"][1])
        self.assertTrue(r.civilizations["huns"].free_housing)
        self.assertIn("knight", r.civilizations["incas"].disabled)
        self.assertNotIn("knight", r.civilizations["franks"].disabled)
        self.assertIn("settlement", r.techs["double_bit_axe"].producers)
        self.assertNotIn("double_bit_axe", r.civilizations["incas"].disabled)
        self.assertIn("double_bit_axe", r.civilizations["armenians"].disabled)
        self.assertEqual(dict(r.civilizations["georgians"].replacements)["monastery"], "fortified_church")
        _, byz, _, _, _, _ = derive(r, "byzantines")
        self.assertLess(byz["imperial"].cost[2], r.techs["imperial"].cost[2])
        self.assertEqual(byz["imperial"].cost[3], r.techs["imperial"].cost[3])

    def test_all_civilizations_compose_without_disabled_targets(self):
        # Check modifier composition only. This list is not an executable research order.
        rules = self.rules
        sequence = sorted(rules.techs, key=lambda k: (rules.techs[k].age, k))
        self.assertEqual(len(rules.civilizations), len(self.cache["civs"]))
        for key, civ in rules.civilizations.items():
            with self.subTest(civ=key):
                active = [k for k in sequence if k not in civ.disabled]
                types, techs, _, _, aliases, off = derive(rules, key, active)
                self.assertTrue(set(aliases.values()).isdisjoint(off))
                for name, item in {**types, **techs}.items():
                    if name in off or not item.producer:
                        continue
                    self.assertTrue({item.producer, *item.producers} - off)
                    if name in types and item.attack:
                        self.assertAlmostEqual(dict(item.attacks)[3 if item.pierce else 4], item.attack)


if __name__ == "__main__":
    unittest.main()
