"""Offline synthetic edge tests for work profile conversion, harvest mechanics and attribution.

Exercises tools/sim_work.py, tools/sim_work_effects.py, and sim/harvest.py using small,
self-contained synthetic fixtures (no private DAT, local cache, or game installation).
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sim import Grid, Order, Rules, Slot, World, accounting
from sim.economy import audit
from sim.harvest import Harvest, MICRO, default_config
from tools import sim_work as w, sim_work_effects as fx

ROOT = w.sim_data.ROOT
REFERENCE = ROOT / "sim" / "reference.json"


def _base_doc() -> dict:
    doc = json.loads(REFERENCE.read_text(encoding="utf-8"))
    doc["label"] = "synthetic-work-profile-edges"
    # Match 3x3 farm footprint expected by tools/sim_work.py:trip() and set clean rates.
    doc["types"]["farm"]["footprint"] = 3
    doc["types"]["farm"]["seconds"] = 2.0
    doc["types"]["fishing_ship"]["capacity"] = 15
    doc["types"]["fishing_ship"]["hp"] = 60
    doc["supplies"]["farm"] = ["food", 175]
    doc["rates"] = {"food": 0.40, "wood": 0.40, "gold": 0.40, "stone": 0.40}
    return doc


def _boat_upgrade_fixture():
    """Minimal synthetic doc/cache/index for boat_upgrades and unit_effects."""
    doc = _base_doc()
    doc["civilizations"] = {
        "aztecs": {"label": "Aztecs", "effects": []},
        "romans": {"label": "Romans", "effects": []},
        "dravidians": {"label": "Dravidians", "effects": []},
        "japanese": {"label": "Japanese", "effects": []},
    }
    doc["techs"]["fishing_lines"] = {
        "producer": "dock",
        "age": 2,
        "seconds": 4.0,
        "cost": [0, 20, 10, 0],
        "effects": [{"targets": ["fishing_ship"], "add": {"capacity": 5}}],
    }
    doc["techs"]["gillnets"] = {
        "producer": "dock",
        "age": 3,
        "seconds": 6.0,
        "cost": [0, 30, 15, 0],
        "requires": ["fishing_lines"],
        "effects": [{"targets": ["fishing_ship"], "add": {"capacity": 5}}],
    }
    cache = {
        "units": {"13": {"class_id": 21, "capacity": 15}},
        "economy": {"workers": {"13": {"capacity": 15}}},
        "civs": {
            "5": {"id": 5, "tree": "JAPANESE", "tree_effect_id": 500, "team_effect_id": -1},
            "15": {"id": 15, "tree": "AZTECS", "tree_effect_id": 501, "team_effect_id": -1},
            "40": {"id": 40, "tree": "DRAVIDIANS", "tree_effect_id": 502, "team_effect_id": -1},
            "43": {"id": 43, "tree": "ROMANS", "tree_effect_id": 503, "team_effect_id": -1},
        },
        "techs": {
            "906": {"effect_id": 1, "civ_id": -1},
            "65": {"effect_id": 2, "civ_id": -1},
            "887": {"effect_id": 3, "civ_id": 43, "producer_id": -1, "name": "C-Bonus Romans", "required": [], "required_count": 0},
            "844": {"effect_id": 4, "civ_id": 40, "producer_id": -1, "name": "C-Bonus Dravidians", "required": [], "required_count": 0},
            "306": {"effect_id": 5, "civ_id": 5, "producer_id": -1, "name": "C-Bonus JP Dark", "required": [104], "required_count": 1},
            "422": {"effect_id": 6, "civ_id": 5, "producer_id": -1, "name": "C-Bonus JP Feudal", "required": [101], "required_count": 1},
            "423": {"effect_id": 7, "civ_id": 5, "producer_id": -1, "name": "C-Bonus JP Castle", "required": [102], "required_count": 1},
            "424": {"effect_id": 8, "civ_id": 5, "producer_id": -1, "name": "C-Bonus JP Imp", "required": [103], "required_count": 1},
        },
        "effects": {
            "1": [[4, -1, 21, 14, 5], [5, -1, 21, 13, 1.1]],
            "2": [[4, -1, 21, 14, 5], [5, -1, 21, 13, 1.1]],
            "3": [[5, -1, 4, 13, 1.05]],
            "4": [[4, -1, 21, 14, 15]],
            "5": [[5, -1, 21, 13, 1.05], [5, -1, 21, 0, 2.0]],
            "6": [[5, -1, 21, 13, 1.047619]],
            "7": [[5, -1, 21, 13, 1.045455]],
            "8": [[5, -1, 21, 13, 1.043478]],
            "500": [],
            "501": [[4, -1, 4, 14, 3]],
            "502": [],
            "503": [],
        },
    }
    index = {
        "types": {"fishing_ship": {"id": 13}},
        "civilizations": {
            "japanese": {"id": 5},
            "aztecs": {"id": 15},
            "dravidians": {"id": 40},
            "romans": {"id": 43},
        },
        "techs": {
            "fishing_lines": {"id": 906},
            "gillnets": {"id": 65},
            "feudal": {"id": 101},
            "castle_age": {"id": 102},
            "imperial": {"id": 103},
        },
        "tech_keys": {
            "tech101": "feudal",
            "tech102": "castle_age",
            "tech103": "imperial",
        },
    }
    return doc, cache, index


def _deliveries(world: World, actor: int | None = None) -> list[dict]:
    return [
        ev
        for ev in world.events
        if ev["event"] == "delivery" and (actor is None or ev["actor"] == actor)
    ]


class CivilizationStackingAndResearchOrderTests(unittest.TestCase):
    def test_farm_role_capacity_research_order_with_civ_stacking(self):
        """Add/multiply role capacity techs on farm are order-sensitive in real World deliveries."""
        doc = _base_doc()
        doc["rates"]["food"] = 1.0
        doc["civilizations"] = {
            "aztecs": {
                "label": "Aztecs",
                "effects": [{"targets": ["villager"], "add": {"capacity": 3}}],
            }
        }
        doc["techs"]["heavy_plow"] = {
            "producer": "mill",
            "age": 1,
            "seconds": 1.0,
            "cost": [0, 0, 0, 0],
            "supplies": {"farm": 75},
        }
        doc["techs"]["wheelbarrow"] = {
            "producer": "town_center",
            "age": 1,
            "seconds": 1.0,
            "cost": [0, 0, 0, 0],
            "effects": [{"targets": ["villager"], "multiply": {"capacity": 1.25}}],
        }
        doc["techs"]["hand_cart"] = {
            "producer": "town_center",
            "age": 1,
            "seconds": 1.0,
            "cost": [0, 0, 0, 0],
            "effects": [{"targets": ["villager"], "multiply": {"capacity": 1.5}}],
        }
        rules = Rules.from_dict(doc)
        cfg = default_config()
        cfg["farm_sources"] = {"farm": "farm"}
        cfg["sources"]["farm"]["rate_multiplier"] = 1.0
        cfg["sources"]["farm"]["gatherer_capacities"] = {"villager": 10}
        cfg["sources"]["farm"]["worker_effects"] = {
            "villager": {
                "civilizations": {"aztecs": {"add_capacity": 3}},
                "technologies": {
                    "heavy_plow": {"add_capacity": 1},
                    "wheelbarrow": {"multiply_capacity": 1.25},
                    "hand_cart": {"multiply_capacity": 1.5},
                },
            }
        }
        cfg["sources"]["berry"]["rate_multiplier"] = 1.0
        book = {"systems": {"harvest": cfg}}

        # Farm: Aztecs (10+3=13): (heavy_plow, wheelbarrow) -> (13+1)*1.25 = 17.5 -> 18,
        # whereas (wheelbarrow, heavy_plow) -> floor(13*1.25+0.5)=16 -> 16+1 = 17.
        az_plow_first = w.trip(rules, book, "farm", "villager", civ="aztecs", age=1,
                               techs=("heavy_plow", "wheelbarrow"))
        az_wheel_first = w.trip(rules, book, "farm", "villager", civ="aztecs", age=1,
                                techs=("wheelbarrow", "heavy_plow"))
        self.assertEqual(az_plow_first["quantity"], 18)
        self.assertEqual(az_wheel_first["quantity"], 17)

        # Farm: generic civ (10): (heavy_plow, hand_cart) -> 11*1.5 = 16.5 -> 17,
        # whereas (hand_cart, heavy_plow) -> 10*1.5 = 15 -> 15+1 = 16.
        gen_plow_first = w.trip(rules, book, "farm", "villager", civ="", age=1,
                                techs=("heavy_plow", "hand_cart"))
        gen_cart_first = w.trip(rules, book, "farm", "villager", civ="", age=1,
                                techs=("hand_cart", "heavy_plow"))
        self.assertEqual(gen_plow_first["quantity"], 17)
        self.assertEqual(gen_cart_first["quantity"], 16)

        # Berry (no explicit gatherer_capacities): heavy_plow must not leak from farm onto berry.
        berry_a = w.trip(rules, book, "berry", "villager", civ="aztecs", age=1,
                         techs=("heavy_plow", "wheelbarrow"))
        berry_b = w.trip(rules, book, "berry", "villager", civ="aztecs", age=1,
                         techs=("wheelbarrow", "heavy_plow"))
        self.assertEqual(berry_a["quantity"], 16)
        self.assertEqual(berry_b["quantity"], 16)

    def test_unit_effects_age_triggers_and_boat_upgrade_stacking_order(self):
        """unit_effects + boat_upgrades isolate villager vs fishing_ship and commute on pure multipliers."""
        doc, cache, index = _boat_upgrade_fixture()
        updated, upgrades = w.boat_upgrades(doc, cache, index)
        fx.unit_effects(updated, cache, index)
        rules = Rules.from_dict(updated)

        # verify_upgrades covers neutral + all 4 civs across 2 boat upgrades = 10 checks.
        self.assertEqual(w.verify_upgrades(rules, upgrades), 2 * (1 + len(rules.civilizations)))

        # Japanese age triggers multiply cumulatively with fishing_lines and gillnets regardless of order.
        order_a = rules.profile("japanese", ("feudal", "fishing_lines", "castle_age", "gillnets"))[0]
        order_b = rules.profile("japanese", ("fishing_lines", "gillnets", "feudal", "castle_age"))[0]
        expected_wm = 1.05 * 1.047619 * 1.045455 * 1.1 * 1.1
        self.assertAlmostEqual(order_a["fishing_ship"].work_multiplier, expected_wm, places=9)
        self.assertAlmostEqual(order_b["fishing_ship"].work_multiplier, expected_wm, places=9)
        self.assertEqual(order_a["fishing_ship"].capacity, 25)
        self.assertEqual(order_b["fishing_ship"].capacity, 25)
        self.assertEqual(order_a["fishing_ship"].hp, 120)
        self.assertEqual(order_a["villager"].work_multiplier, 1.0)
        self.assertEqual(order_a["villager"].capacity, 10)

        # Dravidians: +15 ship capacity stacks with +5/+5 upgrades; villager capacity unchanged.
        drav = rules.profile("dravidians", ("fishing_lines", "gillnets"))[0]
        self.assertEqual(drav["fishing_ship"].capacity, 40)
        self.assertEqual(drav["villager"].capacity, 10)

        # Romans: villager work_multiplier = 1.05, fishing_ship untouched at 1.0.
        rom = rules.profile("romans")[0]
        self.assertAlmostEqual(rom["villager"].work_multiplier, 1.05)
        self.assertEqual(rom["fishing_ship"].work_multiplier, 1.0)

        # Negative cases on unit_effects: fractional capacity increase & wrong trigger must fail.
        bad_frac = deepcopy(cache)
        bad_frac["effects"]["4"] = [[4, -1, 21, 14, 15.5]]
        with self.assertRaisesRegex(ValueError, "fractional capacity"):
            fx.unit_effects(deepcopy(doc), bad_frac, index)

        bad_trigger = deepcopy(cache)
        bad_trigger["techs"]["422"]["required"] = [102]
        with self.assertRaisesRegex(ValueError, "ambiguous civilization effect"):
            fx.unit_effects(deepcopy(doc), bad_trigger, index)

    @unittest.expectedFailure
    def test_accounting_on_research_age_start_reconciliation(self):
        """Defect #1: accounting._initial_techs omits civ.on_research age triggers added by World.__init__.

        On rulesets where age techs have no global effects (such as sim/reference.json or
        sim/standard.json), starting at age>=2 with an age-triggered civ (as created by
        sim_work_effects.unit_effects for Japanese) causes accounting.summarize() to fail
        with techs_mismatch and breaks sim_work.trip().
        """
        doc, cache, index = _boat_upgrade_fixture()
        updated, _ = w.boat_upgrades(doc, cache, index)
        fx.unit_effects(updated, cache, index)
        rules = Rules.from_dict(updated)
        cfg = default_config()
        cfg["sources"]["deep_fish"]["rate_multiplier"] = 1.0
        book = {"systems": {"harvest": cfg}}
        # World.__init__ registers 'feudal' in player.techs because it triggers japanese.on_research.
        # Expected contract: trip() and accounting.summarize() reconcile cleanly at age=2.
        res = w.trip(rules, book, "deep_fish", "fishing_ship", civ="japanese", age=2, hz=4)
        self.assertEqual(res["quantity"], 15)


class SharedResourceDivergentWorkTests(unittest.TestCase):
    @staticmethod
    def _shore_profile():
        doc, cache, index = _boat_upgrade_fixture()
        doc["techs"]["wheelbarrow"] = {
            "producer": "town_center",
            "age": 1,
            "seconds": 2.0,
            "cost": [0, 0, 0, 0],
            "effects": [{"targets": ["villager"], "multiply": {"capacity": 1.25}}],
        }
        updated, upgrades = w.boat_upgrades(doc, cache, index)
        fx.unit_effects(updated, cache, index)
        rules = Rules.from_dict(updated)

        # Synthetic DAT-like task selection through sim_work.work().
        workers = {
            "56": {"id": 56, "work_rate": 0.43, "capacity": 10,
                   "tasks": [{"action": 5, "target_id": -1, "target_class": 33, "input": 17,
                              "work": 1.0, "secondary_work": 0, "multiplier": 17}]},
            "57": {"id": 57, "work_rate": 0.43, "capacity": 10,
                   "tasks": [{"action": 5, "target_id": -1, "target_class": 33, "input": 17,
                              "work": 1.0, "secondary_work": 0, "multiplier": 17}]},
            "13": {"id": 13, "work_rate": 0.24, "capacity": 15,
                   "tasks": [{"action": 5, "target_id": -1, "target_class": 33, "input": 17,
                              "work": 1.0, "secondary_work": 0, "multiplier": 17}]},
        }
        v_rate, v_cap = w.work(workers, w.SOURCES["shore_fish"]["villager"], {"17": 1.0})
        s_rate, s_cap = w.work(workers, w.SOURCES["shore_fish"]["fishing_ship"], {"17": 1.0})
        cfg = default_config()
        cfg["farm_sources"] = {"farm": "farm"}
        cfg["sources"]["farm"]["rate_multiplier"] = 1.0
        cfg["sources"]["farm"]["gatherer_multipliers"] = {"villager": 0.53 / rules.rates["food"]}
        cfg["sources"]["farm"]["growth"] = {"rate": 0.4, "capacity": 15, "initial": 0}
        cfg["sources"]["shore_fish"].update({
            "rate_multiplier": 1.0,
            "gatherer_multipliers": {
                "villager": v_rate / rules.rates["food"],
                "fishing_ship": s_rate / rules.rates["food"],
            },
            "gatherer_capacities": {"villager": v_cap},
            "worker_effects": {
                "villager": {
                    "civilizations": {"dravidians": {"add_capacity": 15}},
                    "technologies": {"wheelbarrow": {"multiply_capacity": 1.25}},
                }
            },
        })
        return rules, cfg, upgrades, (v_rate, v_cap), (s_rate, s_cap)

    def test_shore_fish_shared_node_distinct_rates_capacities_and_tech_isolation(self):
        rules, cfg, _, (v_rate, v_cap), (s_rate, s_cap) = self._shore_profile()
        self.assertEqual((v_rate, v_cap), (0.43, 10))
        self.assertEqual((s_rate, s_cap), (0.24, 15))

        def run_shared(civ: str, techs: tuple[str, ...]):
            world = World(
                Grid.plain(24, 16, water_y=8),
                [Slot(1, age=3, civ=civ, techs=techs)],
                rules=rules,
                hz=4,
                limit_s=240,
                trace=True,
                systems={"harvest": cfg},
            )
            tc = world.spawn(1, "town_center", (5, 5))
            dock = world.spawn(1, "dock", (5.5, 10.5))
            vil = world.spawn(1, "villager", (9.5, 7.6))
            ship = world.spawn(1, "fishing_ship", (9.5, 9.0))
            shore = world.resource("food", (9.5, 8.3), 200, medium="water", source="shore_fish")
            handle = world.resource_handle(1, shore)
            replies = world.issue({1: [Order(vil, "gather", handle), Order(ship, "gather", handle)]})
            self.assertFalse(any(r[-1] for r in replies), replies)

            # Tick 1 measures per-tick micro-work on the exact same node simultaneously.
            world.step()
            v_work_t1 = world.units[vil].work
            s_work_t1 = world.units[ship].work

            while not (_deliveries(world, vil) and _deliveries(world, ship)) and not world.outcome:
                world.step()
            v_del = _deliveries(world, vil)[0]
            s_del = _deliveries(world, ship)[0]
            self.assertEqual(v_del["target"], tc)
            self.assertEqual(s_del["target"], dock)
            audit(world)
            self.assertTrue(accounting.summarize(world)["reconciliation"]["ok"])
            return v_work_t1, v_del["amount"], s_work_t1, s_del["amount"]

        # Baseline: villager faster (430k) & carries 10; ship slower (240k) & carries 15.
        self.assertEqual(run_shared("", ()), (430_000, 10, 240_000, 15))

        # Boat upgrades only affect fishing_ship on the shared node.
        self.assertEqual(
            run_shared("", ("fishing_lines", "gillnets")),
            (430_000, 10, round(0.24 * 1.1 * 1.1 * MICRO), 25),
        )

        # Wheelbarrow only affects villager capacity on shore_fish (10 -> 13); ship unaffected.
        self.assertEqual(run_shared("", ("wheelbarrow",)), (430_000, 13, 240_000, 15))

        # Dravidians: villager 10+15=25 (*1.25 -> 31); ship 15+15=30 (+5 -> 35).
        self.assertEqual(
            run_shared("dravidians", ("fishing_lines", "wheelbarrow")),
            (430_000, 31, round(0.24 * 1.1 * MICRO), 35),
        )

        # Negative check: without Harvest source registration, villager cannot gather water food node.
        w_unreg = World(
            Grid.plain(20, 14, water_y=8),
            [Slot(1)],
            rules=rules,
            hz=4,
            systems={"harvest": cfg},
        )
        v_bad = w_unreg.spawn(1, "villager", (9.5, 7.6))
        s_ok = w_unreg.spawn(1, "fishing_ship", (9.5, 9.0))
        plain_water = w_unreg.resource("food", (9.5, 8.3), 50, medium="water")  # no source=
        h_plain = w_unreg.resource_handle(1, plain_water)
        r_v, r_s = w_unreg.issue({1: [Order(v_bad, "gather", h_plain), Order(s_ok, "gather", h_plain)]})
        self.assertEqual(r_v[-1], "unknown_resource")
        self.assertEqual(r_s[-1], "")

    def test_shared_shore_fish_and_farm_growth_cross_hz_comparison(self):
        rules, cfg, _, _, _ = self._shore_profile()
        book = {"systems": {"harvest": cfg}}

        # 1) Equal-time shared shore_fish contention before any delivery trip (T=10.0s):
        #    villager: 10s * 0.43 = 4.3 -> 4 cargo; ship: 10s * 0.24 = 2.4 -> 2 cargo.
        shared_by_hz = {}
        for hz in (1, 2, 4, 8):
            world = World(
                Grid.plain(20, 14, water_y=8),
                [Slot(1, age=3)],
                rules=rules,
                hz=hz,
                limit_s=60,
                systems={"harvest": cfg},
            )
            vil = world.spawn(1, "villager", (9.5, 7.6))
            ship = world.spawn(1, "fishing_ship", (9.5, 9.0))
            shore = world.resource("food", (9.5, 8.3), 100, medium="water", source="shore_fish")
            h_shore = world.resource_handle(1, shore)
            world.advance({1: [Order(vil, "gather", h_shore), Order(ship, "gather", h_shore)]}, until=10.0)
            audit(world)
            self.assertTrue(accounting.summarize(world)["reconciliation"]["ok"])
            shared_by_hz[hz] = (
                world.units[vil].cargo,
                world.units[ship].cargo,
                world.nodes[shore].amount,
                world.harvest.state()["nodes"][str(shore)]["collected"],
            )
        for hz in (1, 2, 4, 8):
            self.assertEqual(shared_by_hz[hz], (4, 2, 94, 6), f"hz={hz}")

        # 2) Full delivery trips via sim_work.trip across hz=(1, 2, 4, 8):
        #    work rate and quantity are hz-invariant; farm growth loaded time is exact 25.0s across hz.
        farm_delivered_s = []
        for hz in (1, 2, 4, 8):
            v_trip = w.trip(rules, book, "shore_fish", "villager", hz=hz)
            s_trip = w.trip(rules, book, "shore_fish", "fishing_ship", techs=("fishing_lines",), hz=hz)
            f_trip = w.trip(rules, book, "farm", "villager", hz=hz)
            self.assertEqual((v_trip["work"], v_trip["quantity"]), (430_000, 10))
            self.assertEqual((s_trip["work"], s_trip["quantity"]), (round(0.24 * 1.1 * MICRO), 20))
            self.assertEqual((f_trip["work"], f_trip["quantity"]), (400_000, 10))
            self.assertEqual(f_trip["loaded"], 25 * hz)
            farm_delivered_s.append(f_trip["delivered"] / hz)
        # Delivery step quantization shrinks monotonically as hz increases (within [25, 27]s).
        self.assertEqual(farm_delivered_s, sorted(farm_delivered_s, reverse=True))
        self.assertGreaterEqual(min(farm_delivered_s), 25.0)
        self.assertLessEqual(max(farm_delivered_s), 27.0)


class MidHaulAndReturnTechTests(unittest.TestCase):
    @staticmethod
    def _boat_rules():
        doc, cache, index = _boat_upgrade_fixture()
        doc["types"]["fishing_ship"]["capacity"] = 10
        cache["units"]["13"]["capacity"] = 10
        cache["economy"]["workers"]["13"]["capacity"] = 10
        doc["rates"]["food"] = 1.0
        doc["techs"]["fishing_lines"]["seconds"] = 3.0
        doc["techs"]["gillnets"]["seconds"] = 3.0
        updated, upgrades = w.boat_upgrades(doc, cache, index)
        return Rules.from_dict(updated), upgrades

    def test_boat_upgrade_half_loaded_vs_returning_and_cross_hz(self):
        rules, _ = self._boat_rules()
        cfg = default_config()
        cfg["sources"]["deep_fish"]["rate_multiplier"] = 1.0

        def run_case(mode: str, hz: int):
            world = World(
                Grid.plain(28, 16, water_y=4),
                [Slot(1, age=3, stock=(0, 200, 100, 0))],
                rules=rules,
                hz=hz,
                limit_s=180,
                trace=True,
                systems={"harvest": cfg},
            )
            dock = world.spawn(1, "dock", (4.5, 9.5))
            # Place fish far enough from dock so return sailing spans > 3.0s (tech duration).
            fish_x = 18.5 if mode == "returning" else 7.5
            ship = world.spawn(1, "fishing_ship", (fish_x - 0.5, 9.5))
            fish = world.resource("food", (fish_x, 9.5), 120, medium="water", source="deep_fish")
            world.issue({1: [Order(ship, "gather", world.resource_handle(1, fish))]})
            actor = world.units[ship]

            if mode == "half_loaded":
                while actor.cargo < 4:
                    world.step()
                self.assertFalse(actor.returning)
            else:
                while not actor.returning:
                    world.step()
                self.assertEqual(actor.cargo, 10)

            start_tick = world.tick
            receipt, = world.issue({1: [Order(dock, "research", item="fishing_lines")]})
            self.assertEqual(receipt[-1], "")
            while "fishing_lines" not in world.players[1].techs:
                world.step()
            tech_tick = world.tick
            self.assertEqual(tech_tick, start_tick + world.ticks(3.0))
            state_at_tech = (actor.cargo, actor.returning)

            # Capture next gathering tick's speed after upgrade.
            post_work = 0
            target_deliveries = 1 if mode == "half_loaded" else 2
            while len(_deliveries(world, ship)) < target_deliveries and not world.outcome:
                prev = actor.work + actor.cargo * hz * MICRO
                world.step()
                delta = actor.work + actor.cargo * hz * MICRO - prev
                if delta > 0:
                    post_work = max(post_work, delta)

            audit(world)
            self.assertTrue(accounting.summarize(world)["reconciliation"]["ok"])
            loads = [ev["amount"] for ev in _deliveries(world, ship)]
            return state_at_tech, post_work, loads

        for hz in (1, 2, 4, 8):
            with self.subTest(hz=hz):
                (cargo_h, ret_h), work_h, loads_h = run_case("half_loaded", hz)
                self.assertTrue(0 < cargo_h < 10)
                self.assertFalse(ret_h)
                self.assertEqual(work_h, round(1.0 * 1.1 * MICRO))
                self.assertEqual(loads_h, [15])

                (cargo_r, ret_r), work_r, loads_r = run_case("returning", hz)
                self.assertEqual(cargo_r, 10)
                self.assertTrue(ret_r)
                self.assertEqual(work_r, round(1.0 * 1.1 * MICRO))
                self.assertEqual(loads_r, [10, 15])

    def test_villager_role_tech_mid_haul_and_return_on_farm_with_growth(self):
        doc = _base_doc()
        doc["rates"]["food"] = 1.0
        doc["techs"]["heavy_plow"] = {
            "producer": "mill",
            "age": 1,
            "seconds": 2.0,
            "cost": [0, 0, 0, 0],
            "supplies": {"farm": 75},
        }
        doc["techs"]["wheelbarrow"] = {
            "producer": "town_center",
            "age": 1,
            "seconds": 2.0,
            "cost": [0, 0, 0, 0],
            "effects": [{"targets": ["villager"], "multiply": {"capacity": 1.25}}],
        }
        rules = Rules.from_dict(doc)
        cfg = default_config()
        cfg["scale_existing_supplies"] = True
        cfg["farm_sources"] = {"farm": "farm"}
        cfg["sources"]["farm"].update({
            "rate_multiplier": 1.0,
            "gatherer_capacities": {"villager": 10},
            "growth": {"rate": 1.0, "capacity": 20, "initial": 0},
            "worker_effects": {
                "villager": {
                    "technologies": {
                        "heavy_plow": {"add_capacity": 1},
                        "wheelbarrow": {"multiply_capacity": 1.25},
                    }
                }
            },
        })
        world = World(
            Grid.plain(28, 16),
            [Slot(1, age=1)],
            rules=rules,
            hz=4,
            limit_s=180,
            trace=True,
            systems={"harvest": cfg},
        )
        tc = world.spawn(1, "town_center", (4, 8))
        mill = world.spawn(1, "mill", (18, 4))
        farm = world.spawn(1, "farm", (14.5, 8.5))
        nid = world.units[farm].resource_id
        # Farm is far from TC so returning spans > 2.0s; mill is adjacent only for research.
        vil = world.spawn(1, "villager", (13.0, 8.5))
        actor = world.units[vil]
        world.issue({1: [Order(vil, "gather", world.resource_handle(1, nid))]})

        # 1) heavy_plow finishes while villager is half-loaded (cargo ~ 4..6 < 10):
        #    same trip delivers 11 AND farm's remaining supply scales proportionally.
        while actor.cargo < 4:
            world.step()
        world.issue({1: [Order(mill, "research", item="heavy_plow")]})
        while "heavy_plow" not in world.players[1].techs:
            world.step()
        self.assertTrue(0 < actor.cargo < 10)
        self.assertFalse(actor.returning)
        up_ev, = [e for e in world.events if e["event"] == "harvest_supply_upgraded"]
        self.assertEqual(up_ev["after"], (2 * up_ev["before"] * 250 + 175) // (2 * 175))

        while not actor.returning:
            world.step()
        self.assertEqual(actor.cargo, 11)

        # 2) wheelbarrow finishes while villager is ALREADY returning to TC:
        #    delivers 11 first, then Trip 2 delivers floor(11 * 1.25 + 0.5) = 14.
        world.issue({1: [Order(tc, "research", item="wheelbarrow")]})
        while "wheelbarrow" not in world.players[1].techs:
            world.step()
        self.assertTrue(actor.returning)
        self.assertEqual(actor.cargo, 11)
        while len(_deliveries(world, vil)) < 2:
            world.step()
        self.assertEqual([e["amount"] for e in _deliveries(world, vil)], [11, 14])
        audit(world)
        self.assertTrue(accounting.summarize(world)["reconciliation"]["ok"])


class PostTechFieldScalingRatioTests(unittest.TestCase):
    def test_partially_harvested_existing_and_post_tech_fields_across_two_upgrades(self):
        doc = _base_doc()
        doc["rates"]["food"] = 4.0
        doc["types"]["villager"]["capacity"] = 25
        doc["types"]["farm"]["seconds"] = 1.0
        doc["civilizations"] = {
            "agrarian": {
                "label": "Agrarian",
                "starting_supplies": {"farm": 200},
            }
        }
        doc["techs"]["collar"] = {
            "producer": "mill",
            "age": 1,
            "seconds": 1.0,
            "cost": [0, 0, 0, 0],
            "supplies": {"farm": 75},
        }
        doc["techs"]["heavy_plow"] = {
            "producer": "mill",
            "age": 1,
            "seconds": 1.0,
            "cost": [0, 0, 0, 0],
            "requires": ["collar"],
            "supplies": {"farm": 125},
        }
        rules = Rules.from_dict(doc)
        cfg = default_config()
        cfg["scale_existing_supplies"] = True
        cfg["farm_sources"] = {"farm": "farm"}

        world = World(
            Grid.plain(36, 22),
            [
                Slot(1, stock=(0, 400, 0, 0)),
                Slot(2, civ="agrarian", stock=(0, 400, 0, 0)),
            ],
            rules=rules,
            hz=4,
            limit_s=480,
            trace=True,
            systems={"harvest": cfg},
        )
        world.spawn(1, "town_center", (4, 6))
        mill1 = world.spawn(1, "mill", (11, 8))
        f_old = world.spawn(1, "farm", (14.5, 6.5))
        n_old = world.units[f_old].resource_id
        v1 = world.spawn(1, "villager", (13.0, 6.5))
        v_builder = world.spawn(1, "villager", (12.5, 10.5))

        # Seat 2 (starting_supplies farm=200) has one partially harvested farm at exact midpoint (100/200).
        world.spawn(2, "town_center", (4, 16))
        mill2 = world.spawn(2, "mill", (11, 16))
        f_civ = world.spawn(2, "farm", (14.5, 16.5))
        n_civ = world.units[f_civ].resource_id
        v2 = world.spawn(2, "villager", (13.0, 16.5))

        # Harvest f_old down to 100/175 and f_civ down to 100/200.
        world.issue({
            1: [Order(v1, "gather", world.resource_handle(1, n_old))],
            2: [Order(v2, "gather", world.resource_handle(2, n_civ))],
        })
        while (world.nodes[n_old].amount > 100 or world.nodes[n_civ].amount > 100) and not world.outcome:
            world.step()
            stops = {}
            if world.nodes[n_old].amount == 100 and world.units[v1].order.verb != "idle":
                stops[1] = [Order(v1, "idle")]
            if world.nodes[n_civ].amount == 100 and world.units[v2].order.verb != "idle":
                stops[2] = [Order(v2, "idle")]
            if stops:
                world.issue(stops)
        self.assertEqual(world.nodes[n_old].amount, 100)
        self.assertEqual(world.nodes[n_civ].amount, 100)

        # Research collar on both seats:
        # Seat 1: 175 -> 250, 100 * 250 / 175 = 142.857 -> 143 (+43).
        # Seat 2: 200 -> 275, 100 * 275 / 200 = 137.5 -> 138 (+38, round half up on civ base 200).
        world.issue({
            1: [Order(mill1, "research", item="collar")],
            2: [Order(mill2, "research", item="collar")],
        })
        while "collar" not in world.players[1].techs and not world.outcome:
            world.step()
        self.assertEqual(world.nodes[n_old].amount, 143)
        self.assertEqual(world.nodes[n_civ].amount, 138)

        # Post-collar new farm built by Seat 1 starts at 250 (no double collar bonus).
        receipt, = world.issue({1: [Order(v_builder, "build", point=(14.5, 10.5), item="farm")]})
        self.assertEqual(receipt[-1], "")
        f_post = next(u.id for u in world.units.values() if u.owner == 1 and u.kind == "farm" and u.id != f_old)
        while world.units[f_post].builders_needed and not world.outcome:
            world.step()
        n_post = world.units[f_post].resource_id
        self.assertEqual(world.nodes[n_post].amount, 250)
        self.assertNotIn("upgraded", world.harvest.state()["nodes"][str(n_post)])

        # Partially harvest the post-collar farm down to 101/250 (exact .5 under 375/250: 101*1.5 = 151.5 -> 152).
        while world.nodes[n_post].amount > 101 and not world.outcome:
            world.step()
        world.issue({1: [Order(v_builder, "idle")]})
        self.assertEqual(world.nodes[n_post].amount, 101)

        # Second upgrade heavy_plow (250 -> 375): scales BOTH f_old (143 -> 215) and f_post (101 -> 152).
        world.issue({1: [Order(mill1, "research", item="heavy_plow")]})
        while "heavy_plow" not in world.players[1].techs and not world.outcome:
            world.step()
        self.assertEqual(world.nodes[n_old].amount, 215)   # 143 * 1.5 = 214.5 -> 215 (+72)
        self.assertEqual(world.nodes[n_post].amount, 152)  # 101 * 1.5 = 151.5 -> 152 (+51)
        self.assertEqual(world.nodes[n_civ].amount, 138)   # Seat 2 untouched

        nodes = world.harvest.state()["nodes"]
        self.assertEqual(nodes[str(n_old)]["upgraded"], 43 + 72)
        self.assertEqual(nodes[str(n_post)]["upgraded"], 51)
        self.assertEqual(nodes[str(n_civ)]["upgraded"], 38)
        audit(world)
        self.assertTrue(accounting.summarize(world)["reconciliation"]["ok"])

    def test_growth_farm_proportional_upgrade_cross_hz_invariance(self):
        """Equal-time harvest + proportional upgrade on a growth farm is exact across hz=(1, 2, 4, 8)."""
        doc = _base_doc()
        doc["types"]["villager"]["capacity"] = 20  # avoid delivery-trip quantization before T=16s
        doc["techs"]["collar"] = {
            "producer": "mill",
            "age": 1,
            "seconds": 4.0,
            "cost": [0, 0, 0, 0],
            "supplies": {"farm": 75},
        }
        rules = Rules.from_dict(doc)
        cfg = default_config()
        cfg["scale_existing_supplies"] = True
        cfg["farm_sources"] = {"farm": "farm"}
        cfg["sources"]["farm"].update({
            "rate_multiplier": 1.0,
            "gatherer_multipliers": {"villager": 0.53 / rules.rates["food"]},
            "growth": {"rate": 0.4, "capacity": 15, "initial": 0},
        })

        results = {}
        for hz in (1, 2, 4, 8):
            world = World(
                Grid.plain(24, 16),
                [Slot(1)],
                rules=rules,
                hz=hz,
                limit_s=60,
                trace=True,
                systems={"harvest": cfg},
            )
            world.spawn(1, "town_center", (4, 8))
            mill = world.spawn(1, "mill", (9, 8))
            farm = world.spawn(1, "farm", (14.5, 8.5))
            nid = world.units[farm].resource_id
            vil = world.spawn(1, "villager", (13.0, 8.5))

            # Harvest 10.0s -> 4 food ripe & collected (remaining = 171), then idle and research collar (4.0s).
            world.advance({1: [Order(vil, "gather", world.resource_handle(1, nid))]}, until=10.0)
            world.advance({1: [Order(vil, "idle"), Order(mill, "research", item="collar")]}, until=14.0)
            audit(world)
            self.assertTrue(accounting.summarize(world)["reconciliation"]["ok"])
            row = world.harvest.state()["nodes"][str(nid)]
            results[hz] = (
                world.nodes[nid].amount,
                row["collected"],
                row["upgraded"],
                Fraction(row["ripe"][1], row["ripe"][2]),
            )

        expected_after = (2 * 171 * 250 + 175) // (2 * 175)  # 244 (+73)
        for hz in (1, 2, 4, 8):
            self.assertEqual(results[hz], (expected_after, 4, expected_after - 171, Fraction(8, 5)), f"hz={hz}")

    def test_growth_and_fish_trap_resources_conversion_edges(self):
        """Exercise sim_work_effects.growth and resources directly on a minimal synthetic slice."""
        doc = _base_doc()
        doc["civilizations"] = {
            "slavs": {"label": "Slavs", "effects": []},
            "romans": {"label": "Romans", "effects": []},
            "malay": {"label": "Malay", "effects": []},
        }
        fields = {
            "farm": {"rate": 0.4, "capacity": 15},
            "fish_trap": {"rate": 1.0, "capacity": 15},
            "water_reserve": 700,
        }
        cache = {
            "units": {
                "199": {
                    "id": 199,
                    "head_id": -1,
                    "name": "Fish Trap",
                    "kind": "building",
                    "class_id": 49,
                    "producer_id": 13,
                    "terrain_restriction": 13,
                    "age": 2,
                    "hp": 50,
                    "speed": 0.0,
                    "los": 1.0,
                    "collision": [0.5, 0.5],
                    "population": 0,
                    "population_space": 0,
                    "time_s": 40.0,
                    "cost": {"food": 0, "wood": 100, "gold": 0, "stone": 0},
                    "cost_entries": [[1, 100, 1]],
                    "capacity": 15,
                    "garrison": 0,
                    "base_armor": 10000,
                    "armors": {"3": 0, "4": 0},
                    "attacks": {},
                }
            },
            "civs": {
                "23": {"id": 23, "tree": "SLAVS", "tree_effect_id": 601},
                "29": {"id": 29, "tree": "MALAY", "tree_effect_id": 602},
                "43": {"id": 43, "tree": "ROMANS", "tree_effect_id": 603},
            },
            "techs": {
                "357": {"effect_id": 701, "required": [101]},
                "635": {"effect_id": 702, "civ_id": 29, "producer_id": -1, "name": "C-Bonus Malay Trap Cost", "required": [], "required_count": 0},
                "637": {"effect_id": 703, "civ_id": 29, "producer_id": -1, "name": "C-Bonus Malay Trap Food", "required": [], "required_count": 0},
                "887": {"effect_id": 704, "civ_id": 43, "producer_id": -1, "name": "C-Bonus Romans", "required": [], "required_count": 0},
            },
            "effects": {
                "601": [[5, 50, -1, 13, 1.15], [5, 1187, -1, 13, 1.15]],
                "602": [],
                "603": [],
                "701": [[2, 199, 1, -1, 0.0]],
                "702": [[5, 199, -1, 100, 0.67]],
                "703": [[1, 88, 0, -1, 2130]],
                "704": [[5, 50, -1, 13, 1.05], [5, 1187, -1, 13, 1.05]],
            },
        }
        trap_entry = {"id": 199, "kind": "building", "age": 2, "status": "ResearchedCompleted"}
        index = {
            "types": {"fishing_ship": {"id": 13}},
            "civilizations": {
                "slavs": {"id": 23, "entries": [trap_entry]},
                "malay": {"id": 29, "entries": [trap_entry]},
                "romans": {"id": 43, "entries": [trap_entry]},
            },
        }

        grown = fx.growth(cache, index, fields)
        self.assertEqual(grown["farm"]["initial"], 0)
        self.assertEqual(grown["farm"]["civilizations"], {"slavs": 1.15, "romans": 1.05})
        self.assertEqual(grown["fish_trap"]["initial"], 15)

        fx.resources(doc, cache, index, fields)
        self.assertEqual(doc["types"]["fish_trap"]["medium"], "water")
        self.assertEqual(doc["supplies"]["fish_trap"], ["food", 715])
        self.assertEqual(doc["civilizations"]["malay"]["starting_supplies"]["fish_trap"], 2145)
        rules = Rules.from_dict(doc)
        self.assertEqual(rules.profile("malay")[0]["fish_trap"].cost, (0, 67, 0, 0))
        self.assertEqual(rules.profile("malay")[3]["fish_trap"], ("food", 2145))
        self.assertEqual(rules.profile("")[3]["fish_trap"], ("food", 715))

        # Negative checks: double-apply, mismatched farm templates, fractional reserve, missing civ availability.
        with self.assertRaisesRegex(ValueError, "unexpected fishing site template"):
            fx.resources(doc, cache, index, fields)

        bad_growth = deepcopy(cache)
        bad_growth["effects"]["601"][1][4] = 1.2
        with self.assertRaisesRegex(ValueError, "same effect"):
            fx.growth(bad_growth, index, fields)

        bad_reserve = deepcopy(cache)
        bad_reserve["effects"]["703"] = [[1, 88, 0, -1, 2130.5]]
        with self.assertRaisesRegex(ValueError, "invalid alternate supply"):
            fx.resources(_base_doc() | {"civilizations": deepcopy(doc["civilizations"])} | {"types": _base_doc()["types"]},
                         bad_reserve, index, fields)

        bad_avail = deepcopy(index)
        bad_avail["civilizations"]["romans"]["entries"] = []
        fresh = _base_doc()
        fresh["civilizations"] = {k: {"label": k, "effects": []} for k in ("slavs", "romans", "malay")}
        with self.assertRaisesRegex(ValueError, "availability differs"):
            fx.resources(fresh, cache, bad_avail, fields)


class RoleSwitchingAndDeliveredLedgerTests(unittest.TestCase):
    def test_role_switch_chain_work_reset_overcap_delivery_and_repair_budget(self):
        """Track hunt -> berry (over-cap) -> forest -> dock repair -> shore_fish -> built farm."""
        doc = _base_doc()
        doc["rates"] = {"food": 1.0, "wood": 1.0, "gold": 1.0, "stone": 1.0}
        doc["types"]["farm"]["seconds"] = 1.0
        rules = Rules.from_dict(doc)
        cfg = default_config()
        cfg["farm_sources"] = {"farm": "farm"}
        cfg["sources"]["hunt"].update({
            "prep_seconds": 0,
            "rate_multiplier": 1.0,
            "decay_start": "none",
            "decay_rate": 0,
            "gatherer_capacities": {"villager": 20},
        })
        cfg["sources"]["berry"].update({"rate_multiplier": 1.0, "gatherer_capacities": {"villager": 6}})
        cfg["sources"]["forest"].update({"prep_seconds": 0.5, "rate_multiplier": 1.0})
        cfg["sources"]["shore_fish"].update({
            "rate_multiplier": 1.0,
            "gatherer_multipliers": {"villager": 1.0, "fishing_ship": 1.0},
            "gatherer_capacities": {"villager": 8},
        })
        cfg["sources"]["farm"].update({"rate_multiplier": 1.0, "gatherer_capacities": {"villager": 10}})

        world = World(
            Grid.plain(28, 18, water_y=12),
            [Slot(1, stock=(0, 200, 0, 0))],
            rules=rules,
            hz=4,
            limit_s=240,
            trace=True,
            systems={"harvest": cfg, "construction": {}},
        )
        tc = world.spawn(1, "town_center", (6, 8))
        mill = world.spawn(1, "mill", (15, 6))
        dock_hp = rules.types["dock"].hp
        damage = 90
        expected_repair = tuple(
            (c * damage + 2 * dock_hp - 1) // (2 * dock_hp) for c in rules.types["dock"].cost
        )
        dock = world.spawn(1, "dock", (9.5, 13.5), hp=dock_hp - damage)
        vil = world.spawn(1, "villager", (8.2, 8.0))
        actor = world.units[vil]

        n_hunt = world.resource("food", (8.8, 8.0), 40, source="hunt")
        n_berry = world.resource("food", (8.8, 8.4), 30, source="berry")
        n_tree = world.resource("wood", (8.8, 7.6), 30, source="forest")
        n_shore = world.resource("food", (13.5, 12.2), 40, medium="water", source="shore_fish")

        def issue_ok(*orders):
            for rep in world.issue({1: list(orders)}):
                self.assertEqual(rep[-1], "", f"order rejected: {rep}")

        # 1) Gather 14 food + fractional work on hunt (cap 20), switch to berry (cap 6):
        #    work resets to 0, full 14 delivered without clipping or touching berry.
        issue_ok(Order(vil, "gather", world.resource_handle(1, n_hunt)))
        while actor.cargo < 14:
            world.step()
        world.step()
        self.assertGreater(actor.work, 0)
        issue_ok(Order(vil, "gather", world.resource_handle(1, n_berry)))
        self.assertEqual(actor.work, 0)
        self.assertEqual(actor.cargo, 14)
        world.step()
        self.assertEqual(world.players[1].stock[0], 14)
        self.assertEqual(world.nodes[n_berry].amount, 30)

        # 2) Gather 4 wood on forest, then repair damaged dock: carried wood never spent on repair.
        issue_ok(Order(vil, "gather", world.resource_handle(1, n_tree)))
        while actor.cargo < 4:
            world.step()
        wood_stock_before = world.players[1].stock[1]
        issue_ok(Order(vil, "repair", dock))
        while world.units[dock].hp < dock_hp:
            world.step()
        self.assertEqual(actor.cargo, 4)
        self.assertEqual(actor.cargo_kind, "wood")
        self.assertEqual(wood_stock_before - world.players[1].stock[1], expected_repair[1])

        # 3) Switch from repair to shore_fish (food != wood): must deliver 4 wood to TC (not mill),
        #    then gather 3 food on shore_fish.
        issue_ok(Order(vil, "gather", world.resource_handle(1, n_shore)))
        while len(_deliveries(world, vil)) < 2:
            world.step()
        wood_del = _deliveries(world, vil)[1]
        self.assertEqual((wood_del["resource"], wood_del["amount"], wood_del["target"]), ("wood", 4, tc))
        while actor.cargo < 3 or actor.cargo_kind != "food":
            world.step()
        self.assertEqual((actor.cargo, actor.cargo_kind), (3, "food"))

        # 4) Build a farm while holding 3 shore_fish food: farm auto-gather resets work, keeps 3 food,
        #    tops up 7 food from farm (cap 10), and delivers combined 10 food to TC/mill.
        issue_ok(Order(vil, "build", point=(11.5, 8.5), item="farm"))
        farm = next(u for u in world.units.values() if u.kind == "farm")
        while farm.builders_needed:
            world.step()
        self.assertEqual(actor.work, 0)
        self.assertEqual(actor.mine, farm.resource_id)
        self.assertEqual((actor.cargo, actor.cargo_kind), (3, "food"))

        while len(_deliveries(world, vil)) < 3:
            world.step()
        combo_del = _deliveries(world, vil)[2]
        self.assertEqual((combo_del["resource"], combo_del["amount"]), ("food", 10))
        self.assertIn(combo_del["target"], (tc, mill))

        # Reconcile every node, delivery event, player ledger, and accounting report.
        nodes = world.harvest.state()["nodes"]
        self.assertEqual(nodes[str(n_hunt)]["collected"], 14)
        self.assertEqual(nodes[str(n_berry)]["collected"], 0)
        self.assertEqual(nodes[str(n_tree)]["collected"], 4)
        self.assertEqual(nodes[str(n_shore)]["collected"], 3)
        self.assertEqual(nodes[str(farm.resource_id)]["collected"], 7)

        player = world.players[1]
        self.assertEqual(tuple(player.totals["delivered"]), (24, 4, 0, 0))
        self.assertEqual(player.stock[0], 24)
        self.assertEqual(player.stock[1], 200 - expected_repair[1] - rules.types["farm"].cost[1] + 4)
        audit(world)
        report = accounting.summarize(world)
        self.assertTrue(report["reconciliation"]["ok"], report["reconciliation"]["errors"])

    def test_role_switch_with_missing_depot_and_carrier_death_ledger(self):
        """Switching from wood to food with only a food-only mill holds wood; death books lost only."""
        doc = _base_doc()
        doc["rates"] = {"food": 1.0, "wood": 1.0, "gold": 1.0, "stone": 1.0}
        rules = Rules.from_dict(doc)
        cfg = default_config()
        cfg["sources"]["forest"]["prep_seconds"] = 0

        world = World(
            Grid.plain(24, 16),
            [Slot(1)],
            rules=rules,
            hz=4,
            limit_s=120,
            trace=True,
            systems={"harvest": cfg},
        )
        # Only a mill (accepts food only, never wood).
        world.spawn(1, "mill", (6, 8))
        vil = world.spawn(1, "villager", (8.2, 8.0))
        n_berry = world.resource("food", (8.8, 7.6), 20, source="berry")
        n_tree = world.resource("wood", (8.8, 8.4), 20, source="forest")

        # First deliver 10 food to mill so delivered food ledger is non-zero.
        world.issue({1: [Order(vil, "gather", world.resource_handle(1, n_berry))]})
        while not _deliveries(world, vil):
            world.step()
        self.assertEqual(world.players[1].stock[0], 10)

        # Gather 5 wood, then switch back to berry: no wood depot exists -> must hold 5 wood,
        # never deposit wood at mill and never mix wood into food.
        world.issue({1: [Order(vil, "gather", world.resource_handle(1, n_tree))]})
        while world.units[vil].cargo < 5:
            world.step()
        berry_before = world.nodes[n_berry].amount
        world.issue({1: [Order(vil, "gather", world.resource_handle(1, n_berry))]})
        for _ in range(12):
            world.step()
            self.assertEqual(world.units[vil].cargo, 5)
            self.assertEqual(world.units[vil].cargo_kind, "wood")
            self.assertEqual(world.nodes[n_berry].amount, berry_before)
            self.assertEqual(world.players[1].stock[1], 0)

        # Kill carrier: 5 wood recorded strictly in lost, never delivered; delivered food preserved.
        world.kill(world.units[vil], 0)
        player = world.players[1]
        self.assertEqual(player.stock[0], 10)
        self.assertEqual(player.stock[1], 0)
        self.assertEqual(tuple(player.totals["delivered"]), (10, 0, 0, 0))
        self.assertEqual(tuple(player.totals["lost"]), (0, 5, 0, 0))
        audit(world)
        report = accounting.summarize(world)
        self.assertTrue(report["reconciliation"]["ok"], report["reconciliation"]["errors"])

    def test_asymmetric_2v1_multi_seed_determinism_and_seat_isolation(self):
        """2v1 asymmetric seats isolate upgrades/scaling across allies and enemies deterministically."""
        doc, cache, index = _boat_upgrade_fixture()
        doc["rates"]["food"] = 1.0
        doc["techs"]["heavy_plow"] = {
            "producer": "mill",
            "age": 1,
            "seconds": 2.0,
            "cost": [0, 0, 0, 0],
            "supplies": {"farm": 75},
        }
        updated, _ = w.boat_upgrades(doc, cache, index)
        fx.unit_effects(updated, cache, index)
        rules = Rules.from_dict(updated)

        cfg = default_config()
        cfg["scale_existing_supplies"] = True
        cfg["farm_sources"] = {"farm": "farm"}
        cfg["sources"]["farm"].update({
            "rate_multiplier": 1.0,
            "gatherer_capacities": {"villager": 10},
            "worker_effects": {
                "villager": {
                    "civilizations": {"aztecs": {"add_capacity": 3}},
                    "technologies": {"heavy_plow": {"add_capacity": 1}},
                }
            },
        })
        cfg["sources"]["shore_fish"].update({
            "rate_multiplier": 1.0,
            "gatherer_multipliers": {"villager": 1.0, "fishing_ship": 0.6},
            "gatherer_capacities": {"villager": 10},
            "worker_effects": {
                "villager": {"civilizations": {"dravidians": {"add_capacity": 15}}},
            },
        })

        def run_match(seed: int):
            slots = [
                Slot(1, team=1, age=2, civ="aztecs", stock=(0, 100, 100, 0)),
                Slot(2, team=1, age=2, civ="dravidians", stock=(0, 100, 100, 0)),
                Slot(3, team=None, age=2, civ="", stock=(0, 100, 100, 0)),
            ]
            world = World(
                Grid.plain(44, 20, water_y=12),
                slots,
                seed=seed,
                rules=rules,
                hz=4,
                limit_s=120,
                trace=True,
                systems={"harvest": cfg},
            )
            world.spawn(1, "town_center", (4, 5))
            m1 = world.spawn(1, "mill", (9, 5))
            f1 = world.spawn(1, "farm", (12.5, 5.5))
            v1 = world.spawn(1, "villager", (11.0, 5.5))

            world.spawn(2, "town_center", (18, 5))
            d2 = world.spawn(2, "dock", (18.5, 14.5))
            f2 = world.spawn(2, "farm", (22.5, 5.5))
            s2 = world.spawn(2, "fishing_ship", (23.5, 13.0))
            v2 = world.spawn(2, "villager", (23.5, 11.6))

            world.spawn(3, "town_center", (36, 5))
            world.spawn(3, "dock", (36.5, 14.5))
            f3 = world.spawn(3, "farm", (32.5, 5.5))
            s3 = world.spawn(3, "fishing_ship", (32.5, 13.0))

            sh2 = world.resource("food", (23.5, 12.3), 100, medium="water", source="shore_fish")
            sh3 = world.resource("food", (32.5, 12.3), 100, medium="water", source="shore_fish")

            world.issue({
                1: [Order(v1, "gather", world.resource_handle(1, world.units[f1].resource_id)),
                    Order(m1, "research", item="heavy_plow")],
                2: [Order(s2, "gather", world.resource_handle(2, sh2)),
                    Order(v2, "gather", world.resource_handle(2, sh2)),
                    Order(d2, "research", item="fishing_lines")],
                3: [Order(s3, "gather", world.resource_handle(3, sh3))],
            })
            world.advance(until=30.0)
            audit(world)
            self.assertTrue(accounting.summarize(world)["reconciliation"]["ok"])
            # Seat 1's heavy_plow scaled ONLY Seat 1's farm; ally Seat 2 and enemy Seat 3 remain at 175.
            self.assertEqual(world.nodes[world.units[f2].resource_id].amount, 175)
            self.assertEqual(world.nodes[world.units[f3].resource_id].amount, 175)
            self.assertEqual(world.players[1].supplies["farm"], ("food", 250))
            self.assertEqual(world.players[2].supplies["farm"], ("food", 175))
            self.assertEqual(world.players[3].supplies["farm"], ("food", 175))
            # Seat 2's fishing_lines raised ONLY Seat 2's ship capacity (30 -> 35); Seat 3 ship stays 15.
            self.assertEqual(world.players[2].types["fishing_ship"].capacity, 35)
            self.assertEqual(world.players[3].types["fishing_ship"].capacity, 15)
            self.assertEqual(
                world.harvest.capacity(world.units[v2], world.nodes[sh2], 10, w=world),
                25,
            )
            return world.checksum(), world.harvest.checksum()

        for seed in (0, 7, 17):
            with self.subTest(seed=seed):
                self.assertEqual(run_match(seed), run_match(seed))


class WorkerCommandsAndMissingSourceTests(unittest.TestCase):
    @staticmethod
    def _census_roles():
        return {
            "berry": {"villager": ((120, 354), 7, -1, 16)},
            "hunt": {"villager": ((122, 216), -1, 48, 15)},
            "shore_fish": {
                "villager": ((56, 57), 33, -1, 17),
                "fishing_ship": ((13,), 33, -1, 17),
            },
        }

    def test_worker_commands_separates_team_own_civ_and_unassigned_on_same_civ(self):
        roles = self._census_roles()
        index = {
            "civilizations": {
                "aztecs": {"id": 15},
                "goths": {"id": 3},
                "muisca": {"id": 57},
            },
            "techs": {
                "wheelbarrow": {"id": 213},
                "shared_custom": {"id": 765},
            },
        }
        cache = {
            "civs": {
                "15": {"tree_effect_id": 101, "team_effect_id": 102},
                "3": {"tree_effect_id": -1, "team_effect_id": -1},
                "57": {"tree_effect_id": 201, "team_effect_id": 202},
            },
            "techs": {
                "213": {"effect_id": 301, "civ_id": -1},
                "402": {"effect_id": 302, "civ_id": 3},   # Goths: attr=14 selected, attr=13 & op=1 deferred
                "506": {"effect_id": 303, "civ_id": 15},  # Deferred civ research on Aztecs
                "704": {"effect_id": 304, "civ_id": 57},  # Deferred civ research on Muisca
                "765": {"effect_id": 305, "civ_id": -1},  # Deferred unassigned shared tech
            },
            "effects": {
                "101": [[4, -1, 4, 14, 3], [5, 120, -1, 13, 1.0]],  # 1 selected + 1 neutral
                "102": [[5, 120, -1, 13, 1.15]],                    # 1 deferred team:15
                "201": [[5, 120, -1, 13, 1.1], [4, 120, -1, 14, 2]],  # 2 deferred tree:57
                "202": [[5, 120, -1, 13, 1.2], [5, 354, -1, 13, 1.2], [1, 16, 1, -1, 10]],  # 3 deferred team:57
                "301": [[5, -1, 4, 14, 1.25], [5, 999, -1, 13, 1.5], [5, 120, -1, 0, 2.0]],  # 1 selected, 2 out-of-scope
                "302": [[4, 122, -1, 14, 15], [5, 122, -1, 13, 0.8], [1, 15, 1, -1, 5]],     # 1 selected + 2 deferred
                "303": [[5, 56, -1, 13, 1.1]],                      # 1 deferred research:506 (aztecs)
                "304": [[5, 13, -1, 13, 1.2]],                      # 1 deferred research:704 (muisca)
                "305": [[5, 120, -1, 13, 1.05]],                    # 1 deferred research:765 (unassigned)
            },
        }
        res = fx.coverage(cache, index, roles, {"multipliers": {"15": 1.0, "16": 1.0, "17": 1.0}})
        self.assertEqual(res["selected"], 3)
        self.assertEqual(res["neutral"], 1)
        self.assertEqual(res["deferred"], 11)
        self.assertEqual(res["total"], 15)
        self.assertEqual(res["command_groups"], 9)
        self.assertEqual(
            res["by_deferred_source"],
            {
                "team:15": 1,
                "tree:57": 2,
                "team:57": 3,
                "research:402": 2,
                "research:506": 1,
                "research:704": 1,
                "research:765": 1,
            },
        )
        self.assertEqual(
            res["by_deferred_scope"],
            {
                "team": {"aztecs": 1, "muisca": 3},
                "civilization": {"aztecs": 1, "goths": 2, "muisca": 3},
                "unassigned": 1,
            },
        )

    def test_missing_sources_fail_closed_and_never_fallback_to_calibrated(self):
        rules = Rules.from_dict(_base_doc())
        cfg = default_config()

        # 1) Unknown source on World.resource fails atomically without creating a node.
        w_with = World(Grid.plain(16, 12), [Slot(1)], rules=rules, systems={"harvest": cfg})
        with self.assertRaisesRegex(ValueError, "unknown harvest source"):
            w_with.resource("food", (5.5, 5.5), 50, source="missing_source")
        self.assertEqual(w_with.nodes, {})

        # 2) Specifying source= without Harvest system raises instead of falling back to plain gather.
        w_plain = World(Grid.plain(16, 12), [Slot(1)], rules=rules)
        with self.assertRaisesRegex(ValueError, "needs the harvest system"):
            w_plain.resource("food", (5.5, 5.5), 50, source="berry")
        self.assertEqual(w_plain.nodes, {})

        # 3) farm_sources naming unknown source raises at Harvest.from_settings.
        with self.assertRaisesRegex(ValueError, "unknown source"):
            Harvest.from_settings({"farm_sources": {"farm": "missing_source"}})

        # 4) sim_work.trip rejects farm+growth when farm_sources binding is absent.
        cfg_unbound = default_config()
        cfg_unbound["sources"]["farm"]["growth"] = {"rate": 0.4, "capacity": 15, "initial": 0}
        with self.assertRaisesRegex(ValueError, "missing field binding"):
            w.trip(rules, {"systems": {"harvest": cfg_unbound}}, "farm", "villager")

        # 5) sim_work.build rejects wrong schema/build/supply mismatch instead of silently falling back.
        book = {"systems": {"harvest": {"farm_sources": {"farm": "farm"}}}}
        with self.assertRaisesRegex(ValueError, "work input version differs"):
            w.build(book, rules, {"build": 2}, {}, {"schema": "wrong", "build": 2})
        with self.assertRaisesRegex(ValueError, "base farm supply differs"):
            w.build(book, rules, {"build": 2}, {}, {"schema": "sim.work.input.v1", "build": 2, "farm": 999})

        # 6) sim_work.publish without inputs.json/--game fails closed (never fabricates calibrated report).
        with TemporaryDirectory() as td:
            dest = Path(td) / "out"
            with patch.object(w.sim_catalog, "destination", return_value=dest), \
                    patch.object(w.sim_numeric_audit, "verified", return_value=(rules, {"build": 1})), \
                    patch.object(w.sim_data, "load", return_value={}), \
                    patch.object(w, "catalog_book", return_value={}):
                with self.assertRaisesRegex(ValueError, "first conversion requires --game"):
                    w.publish(dest)
            self.assertFalse(dest.exists())

        # 7) coverage fails closed when a civ in index is missing from cache["civs"].
        with self.assertRaises(KeyError):
            fx.coverage(
                {"civs": {}, "techs": {}, "effects": {}},
                {"civilizations": {"ghost": {"id": 99}}, "techs": {}},
                self._census_roles(),
                {"multipliers": {"16": 1.0}},
            )

        # 8) Public summary experiments/catalog/work-v1.json stays explicitly uncalibrated and internally consistent.
        pub = json.loads(w.PUBLIC.read_text(encoding="utf-8"))
        self.assertIs(pub["calibrated"], False)
        self.assertEqual(pub["training_updates"], 0)
        wc = pub["worker_commands"]
        self.assertEqual(wc["total"], wc["selected"] + wc["neutral"] + wc["deferred"])
        self.assertEqual(wc["deferred"], sum(wc["by_deferred_source"].values()))
        scope = wc["by_deferred_scope"]
        self.assertEqual(
            wc["deferred"],
            sum(scope["civilization"].values()) + sum(scope["team"].values()) + scope["unassigned"],
        )

    @unittest.expectedFailure
    def test_coverage_missing_non_negative_effect_id_or_indexed_tech_must_not_silently_zero(self):
        """Defect #2: coverage() silently treats missing effect_id>=0 and missing index tech as empty."""
        index = {"civilizations": {"alpha": {"id": 99}}, "techs": {"missing_tech": {"id": 555}}}
        cache = {
            "civs": {"99": {"tree_effect_id": 900, "team_effect_id": 901}},
            "techs": {},    # tech 555 from index is absent in cache["techs"]
            "effects": {},  # non-negative effect IDs 900/901 are absent in cache["effects"]
        }
        with self.assertRaises((ValueError, KeyError)):
            fx.coverage(cache, index, self._census_roles(), {"multipliers": {"16": 1.0}})

    @unittest.expectedFailure
    def test_coverage_extra_unhandled_command_in_whitelisted_tree_must_not_count_as_selected(self):
        """Defect #3: coverage() whitelists tree:(15,18,23) and covered_research by ID without matching commands."""
        index = {"civilizations": {"aztecs": {"id": 15}}, "techs": {}}
        cache = {
            "civs": {"15": {"tree_effect_id": 10, "team_effect_id": -1}},
            "techs": {},
            "effects": {
                "10": [
                    [4, -1, 4, 14, 3],      # actually translated by unit_effects/workers
                    [5, 120, -1, 13, 1.5],  # extra unhandled berry-rate command in tree:15
                ],
            },
        }
        res = fx.coverage(cache, index, self._census_roles(), {"multipliers": {"16": 1.0}})
        self.assertEqual(res["selected"], 1)
        self.assertEqual(res["deferred"], 1)
        self.assertEqual(res["by_deferred_scope"]["civilization"], {"aztecs": 1})


if __name__ == "__main__":
    unittest.main()
