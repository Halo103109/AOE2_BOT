"""Reproduce gathering and research with synthetic inputs, plus optional private verification."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from sim import Rules
from sim.harvest import default_config
from tools import sim_work as w, sim_work_effects as effects

ROOT = w.sim_data.ROOT


def fleet():
    doc = json.loads((ROOT / "sim/reference.json").read_text(encoding="utf-8"))
    doc["types"]["fishing_ship"]["capacity"] = 11
    doc["civilizations"] = {"test": {"label": "lab", "effects": [
        {"targets": ["fishing_ship"], "add": {"capacity": 2}}]}}
    cache = {"units": {"13": {"class_id": 21, "capacity": 11}},
             "economy": {"workers": {"13": {"capacity": 11}}},
             "techs": {}, "effects": {}}
    index = {"types": {"fishing_ship": {"id": 13}}, "techs": {}}
    for i, (name, tid) in enumerate((("fishing_lines", 906), ("gillnets", 65))):
        doc["techs"][name] = dict(producer="dock", age=2+i, seconds=3+i, cost=[0, 25, 5, 0],
                                  requires=["fishing_lines"] if i else [], effects=[
                                      {"targets": ["fishing_ship"], "add": {"capacity": 3+i}}])
        index["techs"][name] = {"id": tid}
        cache["techs"][str(tid)] = {"effect_id": i}
        cache["effects"][str(i)] = [[4, -1, 21, 14, 3+i], [5, -1, 21, 13, 1.25]]
    return doc, cache, index


class Sources(unittest.TestCase):
    def setUp(self):
        self.plan = ((1, 2), 7, -1, 16)
        task = dict(action=5, target_id=-1, target_class=7, input=16,
                    work=2, secondary_work=0, multiplier=64)
        self.workers = {str(k): dict(id=k, tasks=[deepcopy(task)], work_rate=.25, capacity=8)
                        for k in (1, 2)}

    def test_form_task_and_resource_multiply_once(self):
        self.assertEqual(w.work(self.workers, self.plan, {"64": 1.5}), (.75, 8))
        self.workers["2"]["capacity"] += 1
        with self.assertRaises(ValueError):
            w.work(self.workers, self.plan, {"64": 1.5})

    def test_ambiguous_task_and_invalid_rates(self):
        v = self.workers["1"]
        for value in (True, -1.0, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                w.work(self.workers, self.plan, {"64": value})
        for key, value in (("input", 15), ("secondary_work", 1), ("multiplier", -1),
                           ("target_id", 21), ("action", 101), ("work", True), ("work", float("inf"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                copy = deepcopy(self.workers)
                copy["1"]["tasks"][0][key] = value
                w.work(copy, self.plan, {"64": 1})
        v["tasks"].append(deepcopy(v["tasks"][0]))
        with self.assertRaises(ValueError):
            w.work(self.workers, self.plan, {"64": 1})

    def test_hidden_research_requires_the_correct_civilization_and_trigger(self):
        cache = {"techs": {"42": dict(civ_id=5, producer_id=-1, name="C-Bonus fixture",
                                      required=[11], required_count=1)},
                 "civs": {"5": {"id": 5, "tree": "TEST", "tree_effect_id": 88}},
                 "effects": {"88": [[4, -1, 4, 14, 7]]}}
        index = {"civilizations": {"test": {"id": 5}}}
        self.assertEqual(effects.hidden(cache, index, 42, 5, 11), "test")
        self.assertEqual(effects.select(effects.tree(cache, index, "test", 5), 4, -1, 4, 14), 7)
        with self.assertRaises(ValueError):
            effects.hidden(cache, index, 42, 5)
        index["civilizations"]["test"]["id"] = 3
        with self.assertRaises(ValueError):
            effects.tree(cache, index, "test", 5)
        with self.assertRaises(ValueError):
            effects.hidden(cache, index, 42, 5, 11)

    def test_per_role_effect_requires_both_forms(self):
        rows = [[5, 12, -1, 13, 1.15], [5, 13, -1, 13, 1.15]]
        self.assertEqual(effects.per_role(rows, (12, 13), 5, 13), 1.15)
        for broken in (rows[:1], rows + rows, rows[:1] + [[5, 13, -1, 13, 1.1]]):
            with self.assertRaises(ValueError):
                effects.per_role(broken, (12, 13), 5, 13)


class Fleet(unittest.TestCase):
    def test_paid_research_and_first_trips(self):
        doc, cache, index = fleet()
        original = deepcopy(doc)
        data, upgrades = w.boat_upgrades(doc, cache, index)
        self.assertEqual(original, doc)
        rules = Rules.from_dict(data)
        self.assertEqual(w.verify_upgrades(rules, upgrades), 4)
        cfg = default_config()
        cfg["sources"]["deep_fish"]["rate_multiplier"] = 1.0
        cfg["sources"]["deep_fish"]["gatherer_multipliers"] = {"fishing_ship": 1.0}
        book = {"systems": {"harvest": cfg}}
        self.assertEqual(w.paid_research(rules, book, upgrades), 2)
        for i, load in enumerate((11, 14, 18)):
            active = tuple(upgrades)[:i]
            base = w.trip(rules, book, "deep_fish", "fishing_ship", techs=active)
            self.assertEqual(base["work"], round(rules.rates["food"] * 1.25**i * 1_000_000))
            self.assertEqual(base["quantity"], load)
            self.assertGreaterEqual(base["delivered"], base["loaded"])
            extra = w.trip(rules, book, "deep_fish", "fishing_ship", techs=active, civ="test")
            self.assertEqual(extra["quantity"], load+2)
            self.assertEqual(extra["work"], base["work"])

    def test_harbor_repairs_do_not_spend_cargo_and_upgrades_take_effect_at_sea(self):
        doc, cache, index = fleet()
        doc["techs"]["fishing_lines"]["seconds"] = 8
        doc["techs"]["gillnets"]["seconds"] = 25
        data, upgrades = w.boat_upgrades(doc, cache, index)
        rules = Rules.from_dict(data)
        book = {"systems": {"harvest": default_config(), "construction": {}}}
        for hz in (1, 4):
            row = w.harbor_trial(rules, book, upgrades, hz)
            self.assertEqual(row["trained"], 40 * hz)
            self.assertEqual(row["loads"], [14, 18])
            self.assertEqual(row["repaired"], (0, 4, 0, 0))
            self.assertEqual([r[0] for r in row["upgrades"]], [48 * hz, 73 * hz])
        book["systems"]["construction"]["repair_cost_ratio"] = .25
        with self.assertRaisesRegex(ValueError, "payment differs"):
            w.harbor_trial(rules, book, upgrades, 2)

    def test_no_double_apply_or_ambiguity(self):
        doc, cache, index = fleet()
        updated, _ = w.boat_upgrades(doc, cache, index)
        with self.assertRaises(ValueError):
            w.boat_upgrades(updated, cache, index)
        for case in ("member", "capacity", "duplicate", "extra", "target"):
            bad = deepcopy(cache)
            if case == "member":
                bad["units"]["14"] = {"class_id": 21}
            if case == "capacity":
                bad["economy"]["workers"]["13"]["capacity"] = 12
            if case == "duplicate":
                bad["effects"]["1"] *= 2
            if case == "extra":
                bad["effects"]["1"].append([4, 1, -1, 14, 5])
            if case == "target":
                bad["effects"]["1"][1][2] = 20
            with self.subTest(case=case), self.assertRaises(ValueError):
                w.boat_upgrades(doc, bad, index)

    def test_outputs_cannot_be_written_to_sim_or_a_published_directory(self):
        for dest in (ROOT / "sim", w.PUBLIC.parent, w.sim_data.WORK):
            with self.subTest(dest=dest), self.assertRaises(ValueError):
                w.publish(dest)


class SupplyInputs(unittest.TestCase):
    @staticmethod
    def source():
        def field(uid, resource, speed, cap):
            return SimpleNamespace(id=uid, class_=49, resource_capacity=cap,
                                   resource_storages=[SimpleNamespace(type=resource, amount=float(cap))],
                                   bird=SimpleNamespace(work_rate=speed))

        template = SimpleNamespace(units={50: field(50, 0, .25, 6), 1187: field(1187, 0, .25, 6),
                                          199: field(199, 17, 1.0, 9)}, resources={88: 500.0})
        return SimpleNamespace(civs=[None, template, deepcopy(template)])

    def test_matches_all_templates_excluding_gaia(self):
        raw = self.source()
        self.assertEqual(w.field_data(raw), {"farm": {"rate": .25, "capacity": 6},
                                             "fish_trap": {"rate": 1, "capacity": 9},
                                             "water_reserve": 500})

    def test_different_sources_and_effect_layers_are_detected(self):
        for problem in ("reserve", "depleted", "storage", "type", "template"):
            raw = self.source()
            last = raw.civs[-1]
            if problem == "reserve":
                last.resources[88] = 501.0
            elif problem == "depleted":
                last.units[199].bird.work_rate = 0
            elif problem == "storage":
                last.units[50].resource_storages[0].amount = 4.0
            elif problem == "type":
                last.units[199].resource_storages[0].type = 0
            elif problem == "template":
                for civ in raw.civs[1:]:
                    civ.units[1187].bird.work_rate = .50
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                w.field_data(raw)

    def test_command_census_separates_neutral_omitted_and_out_of_scope(self):
        index = {"civilizations": {"a": {"id": 15}}, "techs": {"t": {"id": 213}}}
        role = {"food": {"villager": ((10, 11), -1, 99, 0)}}
        cache = dict(civs={"15": {"tree_effect_id": 21, "team_effect_id": 22}},
                     techs={"213": {"effect_id": 4}},
                     effects={"21": [[4, -1, 4, 14, 2]],
                              "22": [[5, 10, -1, 13, .8], [4, 11, -1, 14, 0]],
                              "4": [[5, -1, 4, 14, 1.5], [5, 998, -1, 13, 1.2]]})
        result = effects.coverage(cache, index, role, {"multipliers": {}})
        self.assertEqual((result["total"], result["command_groups"]), (4, 3))
        self.assertEqual((result["neutral"], result["selected"], result["deferred"]), (1, 2, 1))
        self.assertEqual(result["by_deferred_source"], {"team:15": 1})
        self.assertEqual(result["by_deferred_scope"], dict(team={"a": 1}, civilization={}, unassigned=0))
        cache["techs"]["506"] = {"effect_id": 23, "civ_id": 15}
        cache["techs"]["765"] = {"effect_id": 23, "civ_id": -1}
        cache["effects"]["23"] = [[5, 10, -1, 13, .9]]
        index["techs"]["u"] = {"id": 765}
        result = effects.coverage(cache, index, role, {"multipliers": {}})
        self.assertEqual(result["by_deferred_scope"], dict(team={"a": 1}, civilization={"a": 1}, unassigned=1))
        index["civilizations"]["ambiguous"] = {"id": 15}
        with self.assertRaisesRegex(ValueError, "ambiguous civilization"):
            effects.coverage(cache, index, role, {"multipliers": {}})

    def test_only_known_absent_hooks_are_omitted_from_the_control_book(self):
        rules = SimpleNamespace(types={"other": None})
        index = {"excluded_units": {"125": "special", "280": "splash"}}
        book = w.match.openings(w.OPENING)
        before = deepcopy(book)
        cleaned = w.catalog_book(book, rules, index)
        self.assertEqual(book, before)
        self.assertEqual(cleaned["systems"]["battlefield"],
                         {"elevation": book["systems"]["battlefield"]["elevation"]})
        for extra in ("monk", "mangonel"):
            with self.subTest(unit=extra), self.assertRaises(ValueError):
                w.catalog_book(book, SimpleNamespace(types={extra: None}), index)
        book["systems"]["battlefield"]["weapons"]["unknown"] = {}
        with self.assertRaisesRegex(ValueError, "unresolved"):
            w.catalog_book(book, rules, index)

    def test_published_reports_do_not_allow_a_different_sidecar(self):
        from unittest.mock import patch
        with patch.object(w, "catalog_book", return_value={}), \
                patch.object(w.sim_numeric_audit, "verified", return_value=(None, None)), \
                patch.object(w.sim_data, "load", return_value={}), \
                patch.object(w, "extract", return_value={"build": "changed"}), \
                patch.object(w, "generate") as convert:
            with self.assertRaisesRegex(ValueError, "sidecar"):
                w.publish(w.OUT, game=ROOT)
            convert.assert_not_called()


@unittest.skipUnless((w.OUT / "inputs.json").is_file(), "requires a local verified work cache")
class PrivateProfile(unittest.TestCase):
    def test_profile_verified_from_local_source(self):
        report = w.publish(w.OUT, check=True, summary=True)
        self.assertFalse(report["calibrated"])
        self.assertEqual(report["training_updates"], 0)
        self.assertEqual(report["seat_upgrade_checks"], 2 * (1 + report["civs"]))
        self.assertEqual(report["paid_research"], 2)
        self.assertEqual(report["trials"]["count"], 19)
        self.assertEqual(report["special_trips"]["count"], 49)
        self.assertEqual(report["field_orders"]["count"], 3)
        self.assertEqual(report["harbors"]["count"], 4)
        self.assertEqual(report["included_types"], report["numeric_fields"]["objects"]["cost"])
        self.assertEqual(report["techs"], report["numeric_fields"]["research"]["seconds"])
        self.assertEqual(report["roles"], 11)
        self.assertEqual(report["sources"], 10)
        census = report["worker_commands"]
        self.assertEqual(census["total"], census["selected"] + census["neutral"] + census["deferred"])
        self.assertEqual(census["deferred"], sum(census["by_deferred_source"].values()))
        scope = census["by_deferred_scope"]
        self.assertEqual(scope["unassigned"], 0)
        self.assertEqual(scope["team"], {"muisca": 3})
        self.assertEqual(scope["civilization"], dict(mayans=25, armenians=14, goths=3,
                                                     khmer=2, tatars=3, indians=2))
        self.assertEqual(sum(scope["civilization"].values()) + sum(scope["team"].values()), census["deferred"])
        self.assertEqual(report["inputs"], w.INPUT_DIGEST)
        self.assertNotIn("work_rate", json.dumps(report))
        from sim import viewer
        cfg = w.match.openings(w.OUT / "combined.json")["systems"]["harvest"]
        sources = w.Harvest.from_settings(cfg)
        self.assertEqual(report["rules"], viewer.WORK_RULES)
        self.assertEqual(viewer.harvest_fingerprint(sources), viewer.WORK_HARVEST)
        self.assertNotEqual(report["harvest"], viewer.WORK_HARVEST)
        self.assertEqual(report["base_openings"], w.digest(w.match.openings(w.OUT / "catalog.json")))
