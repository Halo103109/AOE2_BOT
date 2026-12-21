"""Offline unit and sim.World tests for training.apprentice.local_view."""
from __future__ import annotations

from dataclasses import replace
import inspect
from math import hypot
from pathlib import Path
from random import Random
import unittest

from sim import Grid, Order, Rules, Slot, World
from sim.combat import separation as sim_separation
from sim.model import Contact, Own, View
from sim.rules import Spec
from training.apprentice import intents, local_view
from training.apprentice.local_view import (
    FEATURE_NAMES,
    MISSING_DIST,
    MISSING_FLAG,
    MISSING_MARGIN,
    NEAR_RADIUS,
    SUPPORT_RADIUS,
    features,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_RULES = Rules.load()
STANDARD_RULES = Rules.load(REPO_ROOT / "sim" / "standard.json")


def _assert_feature_invariants(case: unittest.TestCase, x: dict[str, int]) -> None:
    case.assertIsInstance(x, dict)
    case.assertEqual(list(x.keys()), list(FEATURE_NAMES))
    case.assertLessEqual(len(x), 60)
    for k, v in x.items():
        case.assertIs(type(k), str)
        case.assertTrue(k)
        case.assertIs(type(v), int, f"feature {k!r} has non-int type {type(v)!r}: {v!r}")


def _ct(tiles: float) -> int:
    return int(round(round(tiles * 1_000_000) / 10_000))


def _mirror_view_x(view: View, width: int) -> View:
    own = tuple(
        replace(
            u,
            pos=(width - u.pos[0], u.pos[1]),
            order=replace(u.order, point=(width - u.order.point[0], u.order.point[1]))
            if u.order.point is not None
            else u.order,
        )
        for u in view.own
    )
    vis = tuple(replace(c, pos=(width - c.pos[0], c.pos[1])) for c in view.visible)
    mem = tuple(replace(c, pos=(width - c.pos[0], c.pos[1])) for c in view.memory)
    return replace(view, own=own, visible=vis, memory=mem)


def _mirror_view_y(view: View, height: int) -> View:
    own = tuple(
        replace(
            u,
            pos=(u.pos[0], height - u.pos[1]),
            order=replace(u.order, point=(u.order.point[0], height - u.order.point[1]))
            if u.order.point is not None
            else u.order,
        )
        for u in view.own
    )
    vis = tuple(replace(c, pos=(c.pos[0], height - c.pos[1])) for c in view.visible)
    mem = tuple(replace(c, pos=(c.pos[0], height - c.pos[1])) for c in view.memory)
    return replace(view, own=own, visible=vis, memory=mem)


def _remap_view_ids(view: View, actor_id: int, rng: Random) -> tuple[View, int]:
    all_seats = sorted({
        view.owner,
        *view.allies,
        *view.active_players,
        *(c.owner for c in view.visible),
        *(c.owner for c in view.memory),
    })
    seat_pool = rng.sample(range(10, 90), len(all_seats))
    seat_map = dict(zip(all_seats, seat_pool, strict=True))

    own_ids = [u.id for u in view.own]
    own_map = dict(zip(own_ids, rng.sample(range(100, 900), len(own_ids)), strict=True))

    contact_ids = sorted({c.id for c in (*view.visible, *view.memory)})
    contact_map = dict(zip(contact_ids, rng.sample(range(1000, 9000), len(contact_ids)), strict=True))

    def _remap_order(o: Order) -> Order:
        target = contact_map.get(o.target, o.target) if o.verb == "attack" else o.target
        return replace(o, actor=own_map[o.actor], target=target)

    new_own = tuple(
        replace(
            u,
            id=own_map[u.id],
            inside=own_map.get(u.inside, u.inside) if u.inside else 0,
            order=_remap_order(u.order),
        )
        for u in view.own
    )
    new_vis = tuple(
        replace(c, id=contact_map[c.id], owner=seat_map[c.owner]) for c in view.visible
    )
    new_mem = tuple(
        replace(c, id=contact_map[c.id], owner=seat_map[c.owner]) for c in view.memory
    )
    new_view = replace(
        view,
        owner=seat_map[view.owner],
        allies=tuple(seat_map[a] for a in view.allies),
        active_players=tuple(seat_map[a] for a in view.active_players),
        own=new_own,
        visible=new_vis,
        memory=new_mem,
    )
    return new_view, own_map[actor_id]


def _permute_view(view: View, rng: Random) -> View:
    own = list(view.own)
    vis = list(view.visible)
    allies = list(view.allies)
    active = list(view.active_players)
    rng.shuffle(own)
    rng.shuffle(vis)
    rng.shuffle(allies)
    rng.shuffle(active)
    return replace(
        view,
        own=tuple(own),
        visible=tuple(vis),
        allies=tuple(allies),
        active_players=tuple(active),
    )


class TestNamespaceAndSchema(unittest.TestCase):
    def test_namespace_package_and_signature_parity(self) -> None:
        self.assertFalse((REPO_ROOT / "training" / "apprentice" / "__init__.py").exists())
        self.assertTrue(callable(local_view.features))
        menu_params = list(inspect.signature(intents.menu).parameters)
        feat_params = list(inspect.signature(local_view.features).parameters)
        self.assertEqual(feat_params, menu_params)
        self.assertEqual(len(FEATURE_NAMES), 49)
        self.assertEqual(len(FEATURE_NAMES), len(set(FEATURE_NAMES)))
        self.assertLessEqual(len(FEATURE_NAMES), 60)

    def test_shared_schema_and_teaching_row_across_cavalry_ram_warship(self) -> None:
        grid = Grid.plain(30, 30, water_y=16)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=10)
        knight = world.spawn(1, "knight", (10.5, 12.5))
        ram = world.spawn(1, "ram", (11.5, 13.5))
        galley = world.spawn(1, "galley", (12.5, 18.5))
        world.spawn(2, "spearman", (13.5, 12.5))
        world.spawn(2, "villager", (13.5, 14.5))
        world.spawn(2, "wall", (14.5, 13.5))
        world.spawn(2, "galley", (16.5, 18.5))
        world.spawn(2, "fishing_ship", (15.5, 19.5))

        view = world.observe(1)
        bounds = (30, 30)
        rows = []
        for topic, uid, home in (
            ("cavalry_micro", knight, (4.5, 12.5)),
            ("ram_siege", ram, (4.5, 13.5)),
            ("naval_skirmish", galley, (4.5, 18.5)),
        ):
            m = intents.menu(view, uid, REFERENCE_RULES, home, bounds)
            x = features(view, uid, REFERENCE_RULES, home, bounds)
            _assert_feature_invariants(self, x)
            legal = list(m.keys())
            row = {
                "topic": topic,
                "group": "seed-10",
                "x": x,
                "legal": legal,
                "label": legal[0],
            }
            self.assertEqual(set(row.keys()), {"topic", "group", "x", "legal", "label"})
            self.assertTrue(row["topic"] and row["group"])
            self.assertEqual(len(row["legal"]), len(set(row["legal"])))
            self.assertIn(row["label"], row["legal"])
            rows.append(row)

        self.assertEqual(list(rows[0]["x"].keys()), list(rows[1]["x"].keys()))
        self.assertEqual(list(rows[1]["x"].keys()), list(rows[2]["x"].keys()))
        self.assertEqual(rows[0]["x"]["self_is_cavalry"], 1)
        self.assertEqual(rows[0]["x"]["self_is_siege"], 0)
        self.assertEqual(rows[0]["x"]["self_is_water"], 0)
        self.assertEqual(rows[1]["x"]["self_is_siege"], 1)
        self.assertEqual(rows[2]["x"]["self_is_water"], 1)
        self.assertEqual(rows[2]["x"]["self_is_ranged"], 1)


class TestMissingSentinels(unittest.TestCase):
    def test_lone_unit_uses_explicit_sentinels(self) -> None:
        grid = Grid.plain(24, 24)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=1)
        knight = world.spawn(1, "knight", (6.5, 12.5))
        world.spawn(2, "spearman", (22.5, 12.5))  # out of sight (sight=7)
        view = world.observe(1)
        x = features(view, knight, REFERENCE_RULES, (3.5, 12.5), (24, 24))
        _assert_feature_invariants(self, x)

        self.assertEqual(x["self_hp"], 100)
        self.assertEqual(x["self_hp_pct"], 100)
        self.assertEqual(x["home_dist_ct"], 300)
        self.assertEqual(x["ally_support_near"], 0)
        self.assertEqual(x["ally_same_medium_near"], 0)
        self.assertEqual(x["ally_ranged_near"], 0)
        self.assertEqual(x["ally_support_hp_near"], 0)
        self.assertEqual(x["ally_support_dist_ct"], MISSING_DIST)
        self.assertEqual(x["ally_same_medium_dist_ct"], MISSING_DIST)
        self.assertEqual(x["ally_defense_dist_ct"], MISSING_DIST)

        for key in FEATURE_NAMES:
            if key.startswith("enemy_") and key.endswith("_near"):
                self.assertEqual(x[key], 0, key)
            if key.startswith("enemy_") and key.endswith("_dist_ct"):
                self.assertEqual(x[key], MISSING_DIST, key)

        self.assertEqual(x["enemy_in_reach"], 0)
        self.assertEqual(x["enemy_threatening_here"], 0)
        self.assertEqual(x["local_force_diff"], 1)
        self.assertEqual(x["enemy_mobile_threat_hp_near"], 0)
        self.assertEqual(x["defense_fire_margin_ct"], MISSING_MARGIN)
        self.assertEqual(x["garrison_fire_margin_ct"], MISSING_MARGIN)
        self.assertEqual(x["fixed_fire_margin_ct"], MISSING_MARGIN)
        self.assertEqual(x["in_defense_fire_count"], 0)
        self.assertEqual(x["eco_path_in_fire"], MISSING_FLAG)
        self.assertEqual(x["eco_path_fire_margin_ct"], MISSING_MARGIN)

    def test_eco_without_fire_buildings_and_unfinished_defense_foundation(self) -> None:
        grid = Grid.plain(24, 24)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=2)
        knight = world.spawn(1, "knight", (8.5, 12.5))
        world.spawn(2, "villager", (12.5, 12.5))
        world.spawn(2, "tower", (11.0, 12.0), foundation=True)
        world.spawn(2, "town_center", (11.0, 16.0), foundation=True)

        view = world.observe(1)
        x = features(view, knight, REFERENCE_RULES, (4.5, 12.5), (24, 24))
        _assert_feature_invariants(self, x)

        # Unfinished foundations count as defense/building targets, NOT active fire zones.
        self.assertEqual(x["enemy_defense_near"], 2)
        self.assertEqual(x["enemy_building_near"], 2)
        self.assertEqual(x["enemy_threat_near"], 0)
        self.assertEqual(x["defense_fire_margin_ct"], MISSING_MARGIN)
        self.assertEqual(x["garrison_fire_margin_ct"], MISSING_MARGIN)
        self.assertEqual(x["fixed_fire_margin_ct"], MISSING_MARGIN)
        self.assertEqual(x["in_defense_fire_count"], 0)
        self.assertEqual(x["eco_path_in_fire"], 0)
        self.assertEqual(x["eco_path_fire_margin_ct"], MISSING_MARGIN)


class TestRealWorldScenarios(unittest.TestCase):
    def test_cavalry_raid_counts_margins_support_and_garrison_vs_fixed(self) -> None:
        grid = Grid.plain(36, 36)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=3)
        knight = world.spawn(1, "knight", (14.5, 18.5))
        world.units[knight].hp = 60.0
        ally_scout = world.spawn(1, "scout", (12.5, 18.5))
        ally_archer = world.spawn(1, "archer", (11.5, 18.5))
        ally_vil = world.spawn(1, "villager", (12.5, 17.5))  # worker -> not combat support
        ally_tc_empty = world.spawn(1, "town_center", (9.0, 18.0))  # uncrewed -> not active defense (4x4: [7,11]x[16,20])
        ally_tower = world.spawn(1, "tower", (6.0, 18.0))  # active own defense (2x2: [5,7]x[17,19])

        spear = world.spawn(2, "spearman", (17.5, 18.5))
        archer = world.spawn(2, "archer", (18.5, 18.5))
        vil = world.spawn(2, "villager", (17.5, 20.5))
        tc = world.spawn(2, "town_center", (20.0, 21.0))  # 4x4: [18,22]x[19,23], reach=6, needs_crew=True
        tower = world.spawn(2, "tower", (18.0, 14.0))     # 2x2: [17,19]x[13,15], reach=8, needs_crew=False
        barracks = world.spawn(2, "barracks", (16.5, 23.5))  # 3x3: [15,18]x[22,25]
        house = world.spawn(2, "house", (13.0, 23.0))     # 2x2: [12,14]x[22,24]

        view = world.observe(1)
        x = features(view, knight, REFERENCE_RULES, (6.5, 18.5), (36, 36))
        _assert_feature_invariants(self, x)

        self.assertEqual(x["self_hp"], 60)
        self.assertEqual(x["self_hp_pct"], 60)
        self.assertEqual(x["home_dist_ct"], 800)
        self.assertEqual(x["ally_support_near"], 2)  # scout + archer, NOT villager
        self.assertEqual(x["ally_same_medium_near"], 2)
        self.assertEqual(x["ally_ranged_near"], 1)
        self.assertEqual(x["ally_support_hp_near"], 75)  # 45 + 30

        kspec = REFERENCE_RULES.types["knight"]
        self.assertEqual(
            x["ally_defense_dist_ct"],
            _ct(sim_separation(world.units[knight], world.units[ally_tower], kspec, REFERENCE_RULES.types["tower"])),
        )
        # Empty own TC did not override closer ally_defense_dist_ct.
        self.assertGreater(
            x["ally_defense_dist_ct"],
            _ct(sim_separation(world.units[knight], world.units[ally_tc_empty], kspec, REFERENCE_RULES.types["town_center"])),
        )

        # Garrison own TC with the villager -> now TC IS active own defense!
        world.issue({1: [Order(ally_vil, "board", ally_tc_empty)]})
        for _ in range(30):
            world.step()
            if world.units[ally_tc_empty].capacity_used > 0:
                break
        self.assertGreater(world.units[ally_tc_empty].capacity_used, 0)
        view_crewed = world.observe(1)
        x_crewed = features(view_crewed, knight, REFERENCE_RULES, (6.5, 18.5), (36, 36))
        self.assertEqual(
            x_crewed["ally_defense_dist_ct"],
            _ct(sim_separation(world.units[knight], world.units[ally_tc_empty], kspec, REFERENCE_RULES.types["town_center"])),
        )

        # Verify enemy counts & distances on initial view
        self.assertEqual(x["enemy_spear_near"], 1)
        self.assertEqual(x["enemy_melee_threat_near"], 1)
        self.assertEqual(x["enemy_ranged_threat_near"], 1)
        self.assertEqual(x["enemy_eco_near"], 1)
        self.assertEqual(x["enemy_defense_near"], 2)
        self.assertEqual(x["enemy_building_near"], 4)
        self.assertEqual(x["enemy_prod_bldg_near"], 2)  # tc + barracks
        self.assertEqual(x["enemy_eco_bldg_near"], 2)   # tc + house
        self.assertEqual(x["enemy_threat_near"], 4)     # spear + archer + tc + tower
        self.assertEqual(x["local_force_diff"], 2 + 1 - 2)  # 2 allies + self - (spear + archer)
        self.assertEqual(x["enemy_mobile_threat_hp_near"], 75)  # 45 + 30

        sep_tc = sim_separation(world.units[knight], world.units[tc], kspec, REFERENCE_RULES.types["town_center"])
        sep_tw = sim_separation(world.units[knight], world.units[tower], kspec, REFERENCE_RULES.types["tower"])
        self.assertEqual(x["garrison_fire_margin_ct"], _ct(sep_tc - 6.0))
        self.assertEqual(x["fixed_fire_margin_ct"], _ct(sep_tw - 8.0))
        self.assertEqual(x["defense_fire_margin_ct"], min(_ct(sep_tc - 6.0), _ct(sep_tw - 8.0)))
        self.assertEqual(x["in_defense_fire_count"], 2)
        self.assertEqual(x["eco_path_in_fire"], 1)
        self.assertLessEqual(x["eco_path_fire_margin_ct"], 0)
        _ = (ally_scout, ally_archer, spear, archer, vil, barracks, house)

    def test_minimum_range_tower_vs_zero_minimum_tc(self) -> None:
        grid = Grid.plain(24, 24)
        w1 = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=4)
        ram1 = w1.spawn(1, "ram", (10.3, 12.0))
        w1.spawn(2, "tower", (12.0, 12.0))  # footprint 2 -> x in [11, 13], sep = 0.7 - 0.45 = 0.25 < min=1
        x_tw = features(w1.observe(1), ram1, REFERENCE_RULES, (4.5, 12.0), (24, 24))
        self.assertEqual(x_tw["in_defense_fire_count"], 1)
        self.assertLess(x_tw["fixed_fire_margin_ct"], 0)
        self.assertEqual(x_tw["enemy_threatening_here"], 0)  # inside tower minimum=1 blind spot
        self.assertEqual(x_tw["enemy_in_reach"], 1)          # ram reach=0.55 >= 0.25

        w2 = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=4)
        ram2 = w2.spawn(1, "ram", (9.3, 12.0))
        w2.spawn(2, "town_center", (12.0, 12.0))  # footprint 4 -> x in [10, 14], sep = 0.25, min=0
        x_tc = features(w2.observe(1), ram2, REFERENCE_RULES, (4.5, 12.0), (24, 24))
        self.assertEqual(x_tc["in_defense_fire_count"], 1)
        self.assertLess(x_tc["garrison_fire_margin_ct"], 0)
        self.assertEqual(x_tc["enemy_threatening_here"], 1)  # TC has minimum=0
        self.assertEqual(x_tc["enemy_in_reach"], 1)

    def test_coastal_medium_rules_and_fishing_ship_not_warship(self) -> None:
        grid = Grid.plain(32, 32, water_y=16)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=STANDARD_RULES, seed=5)
        my_galley = world.spawn(1, "galley", (12.5, 18.5))
        my_knight = world.spawn(1, "knight", (12.5, 14.5))
        my_archer = world.spawn(1, "archer", (11.5, 14.5))
        my_fire = world.spawn(1, "fire_ship", (10.5, 18.5))
        my_fish = world.spawn(1, "fishing_ship", (11.5, 19.5))

        world.spawn(2, "fishing_ship", (14.5, 18.5))
        world.spawn(2, "trade_ship", (15.5, 18.5))
        world.spawn(2, "transport", (14.5, 20.5))
        world.spawn(2, "galley", (16.5, 18.5))
        world.spawn(2, "heavy_fire_ship", (16.0, 19.5))
        world.spawn(2, "spearman", (14.5, 14.5))
        world.spawn(2, "archer", (15.5, 14.5))
        world.spawn(2, "ram", (14.5, 13.5))
        world.spawn(2, "dock", (18.5, 17.5))  # 3x3 water building: [17,20]x[16,19]

        view = world.observe(1)
        bounds = (32, 32)

        # Galley view
        xg = features(view, my_galley, STANDARD_RULES, (4.5, 18.5), bounds)
        _assert_feature_invariants(self, xg)
        # Support: fire_ship (same medium) + shore archer (ranged across coast); NOT shore knight, NOT fishing_ship.
        self.assertEqual(xg["ally_support_near"], 2)
        self.assertEqual(xg["ally_same_medium_near"], 1)
        self.assertEqual(xg["ally_ranged_near"], 2)
        # Fishing ship & trade ship are eco, NEVER warships; transport is neither eco nor warship.
        self.assertEqual(xg["enemy_eco_near"], 2)
        self.assertEqual(xg["enemy_warship_near"], 2)  # galley + heavy_fire_ship only
        # Shore spearman cannot hit galley -> NOT threat, NOT spear. Shore archer CAN hit galley.
        self.assertEqual(xg["enemy_spear_near"], 0)
        self.assertEqual(xg["enemy_melee_threat_near"], 0)
        self.assertEqual(xg["enemy_ranged_threat_near"], 3)  # galley + heavy_fire_ship + shore archer
        # Shore ram is targetable by galley -> visible in enemy_siege, NOT in enemy_threat.
        self.assertEqual(xg["enemy_siege_near"], 1)
        self.assertEqual(xg["enemy_defense_near"], 1)  # dock
        self.assertEqual(xg["enemy_threat_near"], 4)   # galley + heavy_fire_ship + archer + dock

        # Land melee knight view: cannot hit water ships (fishing/trade/transport/warships),
        # CAN be threatened by enemy warships (ranged) and dock, CAN target coastal dock & land units.
        xk = features(view, my_knight, STANDARD_RULES, (4.5, 10.5), bounds)
        _assert_feature_invariants(self, xk)
        # Support for knight: shore archer + my_galley + my_fire (both ranged >= 1 can fire onto shore!).
        # Same medium: only shore archer (1).
        self.assertEqual(xk["ally_support_near"], 3)
        self.assertEqual(xk["ally_same_medium_near"], 1)
        self.assertEqual(xk["enemy_eco_near"], 0)  # knight cannot target fishing_ship or trade_ship!
        self.assertEqual(xk["eco_path_in_fire"], MISSING_FLAG)
        self.assertEqual(xk["enemy_warship_near"], 2)  # enemy galley & heavy_fire_ship threaten knight
        self.assertEqual(xk["enemy_spear_near"], 1)
        self.assertEqual(xk["enemy_siege_near"], 1)
        self.assertEqual(xk["enemy_building_near"], 1)  # coastal dock is targetable by melee
        _ = (my_archer, my_fire, my_fish)

    def test_allies_and_systems_view_never_treat_allies_as_enemies(self) -> None:
        grid = Grid.plain(28, 28)
        world = World(
            grid,
            [
                Slot(1, team=1, age=3, civ="cavalry", techs=("bloodlines",)),
                Slot(2, team=1, age=3),
                Slot(3, team=2, age=3, civ="maritime", techs=("fletching", "bodkin_arrow")),
            ],
            rules=STANDARD_RULES,
            seed=6,
            systems={"relations": {"locked_teams": False, "shared_vision": True}},
        )
        k1 = world.spawn(1, "knight", (10.5, 14.0))
        world.spawn(2, "spearman", (12.5, 14.0))   # allied spearman -> support, NEVER enemy!
        world.spawn(2, "villager", (11.5, 15.5))   # allied villager -> NEVER enemy eco!
        world.spawn(2, "tower", (14.0, 14.0))      # allied fixed defense (2x2: [13,15]x[13,15])
        world.spawn(2, "town_center", (11.0, 18.0))  # allied needs_crew TC -> unknown garrison, not guaranteed
        world.spawn(3, "archer", (15.5, 14.0))     # enemy archer (hidden +2 reach tech NOT leaked!)

        view = world.observe(1)
        x = features(view, k1, STANDARD_RULES, (4.5, 14.0), (28, 28))
        _assert_feature_invariants(self, x)

        # Own bloodlines (+20 HP): knight max HP is 120; at 120/120 -> 100%.
        self.assertEqual(x["self_hp"], 120)
        self.assertEqual(x["self_hp_pct"], 100)
        self.assertEqual(x["ally_support_near"], 1)  # seat 2 spearman
        self.assertEqual(x["ally_defense_dist_ct"], _ct(3.5 - 1.0 - 0.38))
        self.assertEqual(x["enemy_spear_near"], 0)
        self.assertEqual(x["enemy_eco_near"], 0)
        self.assertEqual(x["enemy_defense_near"], 0)
        self.assertEqual(x["enemy_ranged_threat_near"], 1)  # seat 3 archer only

        # Seat 3 archer at sep = 4.0 - 0.38 - 0.25 = 3.37 <= base reach 4.0.
        # Move seat 3 archer to sep = 5.0 (within hidden 6.0 reach, outside base 4.0 reach):
        # features must NOT leak enemy hidden fletching/bodkin_arrow!
        w_far = World(
            grid,
            [
                Slot(1, team=1, age=3),
                Slot(2, team=2, age=3, techs=("fletching", "bodkin_arrow")),
            ],
            rules=STANDARD_RULES,
            seed=7,
        )
        k_far = w_far.spawn(1, "knight", (10.5, 14.5))
        w_far.spawn(2, "archer", (16.0, 14.5))  # sep = 5.5 - 0.63 = 4.87 > base reach 4.0
        x_tech = features(w_far.observe(1), k_far, STANDARD_RULES, (4.5, 14.5), (28, 28))

        w_base = World(
            grid,
            [Slot(1, team=1, age=3), Slot(2, team=2, age=3)],
            rules=STANDARD_RULES,
            seed=7,
        )
        k_base = w_base.spawn(1, "knight", (10.5, 14.5))
        w_base.spawn(2, "archer", (16.0, 14.5))
        x_base = features(w_base.observe(1), k_base, STANDARD_RULES, (4.5, 14.5), (28, 28))
        self.assertEqual(x_tech, x_base)
        self.assertEqual(x_tech["enemy_threatening_here"], 0)


class TestEcoPathAndTieBreaking(unittest.TestCase):
    def test_eco_path_crosses_fire_zone_when_both_endpoints_are_safe(self) -> None:
        grid = Grid.plain(32, 32)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=8)
        # TC at (16, 16), footprint 4 -> box [14, 18] x [14, 18], reach = 6.
        # Knight at (7.0, 16.0): sep to TC = 7.0 - 0.38 = 6.62 > 6.0 (outside fire!).
        # Scout gives vision over villager at (16.0, 7.0): sep to TC = 6.62 > 6.0 (outside fire!).
        # Straight line from (7, 16) to (16, 7) passes nearest corner (14, 14) at (11.5, 11.5),
        # distance to (14, 14) = hypot(2.5, 2.5) = 3.5355 -> sep = 3.1555 < 6.0 (IN FIRE!).
        knight = world.spawn(1, "knight", (7.0, 16.0))
        world.spawn(1, "scout", (13.0, 10.0))  # reveals TC and villager
        world.spawn(2, "town_center", (16.0, 16.0))
        world.spawn(2, "villager", (16.0, 7.0))

        view = world.observe(1)
        x = features(view, knight, REFERENCE_RULES, (3.5, 16.0), (32, 32))
        _assert_feature_invariants(self, x)
        self.assertGreater(x["garrison_fire_margin_ct"], 0)
        self.assertEqual(x["in_defense_fire_count"], 0)
        self.assertEqual(x["eco_path_in_fire"], 1)
        expected_sep = hypot(2.5, 2.5) - REFERENCE_RULES.types["knight"].radius
        self.assertEqual(x["eco_path_fire_margin_ct"], _ct(expected_sep - 6.0))

        # Cross-check exact _seg_sep against fine grid sampling along the segment.
        kspec = REFERENCE_RULES.types["knight"]
        tcspec = REFERENCE_RULES.types["town_center"]
        exact = local_view._seg_sep((7.0, 16.0), (16.0, 7.0), (16.0, 16.0), kspec, tcspec)
        sampled = min(
            local_view._sep((7.0 + 9.0 * i / 4000, 16.0 - 9.0 * i / 4000), (16.0, 16.0), kspec, tcspec)
            for i in range(4001)
        )
        self.assertAlmostEqual(exact, sampled, places=5)

    def test_eco_path_clear_of_fire_zone(self) -> None:
        grid = Grid.plain(32, 32)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=9)
        knight = world.spawn(1, "knight", (8.0, 8.0))
        world.spawn(1, "scout", (14.0, 14.0))
        world.spawn(2, "villager", (12.0, 8.0))
        world.spawn(2, "town_center", (12.0, 18.0))  # y in [16, 20], sep from y=8 is 8 - 0.38 = 7.62 > 6

        x = features(world.observe(1), knight, REFERENCE_RULES, (3.5, 8.0), (32, 32))
        self.assertEqual(x["eco_path_in_fire"], 0)
        self.assertEqual(x["eco_path_fire_margin_ct"], _ct(8.0 - 0.38 - 6.0))

    def test_equidistant_eco_tie_is_id_order_and_mirror_independent(self) -> None:
        # Knight at (15.0, 15.0), two equidistant villagers at (11.0, 15.0) [safe]
        # and (19.0, 15.0) [right next to TC at (22.0, 15.0)].
        # Regardless of contact IDs, ordering, or left-right mirror, worst-case margin wins.
        own = (
            Own(1, "knight", (15.0, 15.0), 100.0, Order(1, "idle"), 0, 0, 0, True, (), 0, ""),
        )
        v_safe_a = Contact(1, 2, "villager", (11.0, 15.0), 25.0, 0, True)
        v_fire_b = Contact(2, 2, "villager", (19.0, 15.0), 25.0, 0, True)
        tc = Contact(3, 2, "town_center", (22.0, 15.0), 2400.0, 0, True)

        v1 = View(0, 10, 1, (1,), (0, 0, 0, 0), 3, 1, 5, (), own, (v_safe_a, v_fire_b, tc), (), (), (), (1, 2))
        v2 = View(
            0, 10, 1, (1,), (0, 0, 0, 0), 3, 1, 5, (), own,
            (replace(v_fire_b, id=99), tc, replace(v_safe_a, id=500)),
            (), (), (), (1, 2),
        )
        v3 = View(
            0, 10, 1, (1,), (0, 0, 0, 0), 3, 1, 5, (), own,
            (replace(v_safe_a, id=99), replace(v_fire_b, id=500), replace(tc, id=7)),
            (), (), (), (1, 2),
        )
        bounds = (30, 30)
        home = (5.5, 15.0)
        x1 = features(v1, 1, REFERENCE_RULES, home, bounds)
        x2 = features(v2, 1, REFERENCE_RULES, home, bounds)
        x3 = features(v3, 1, REFERENCE_RULES, home, bounds)
        xm = features(_mirror_view_x(v1, 30), 1, REFERENCE_RULES, (30 - home[0], home[1]), bounds)

        self.assertEqual(x1["eco_path_in_fire"], 1)
        self.assertLess(x1["eco_path_fire_margin_ct"], 0)
        self.assertEqual(x1, x2)
        self.assertEqual(x1, x3)
        self.assertEqual(x1, xm)


class TestInvariancesAndNoLeakage(unittest.TestCase):
    def test_ignores_memory_tick_orders_and_fogged_units(self) -> None:
        grid = Grid.plain(32, 32)
        w1 = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=11)
        k1 = w1.spawn(1, "knight", (10.5, 16.5))
        e1 = w1.spawn(2, "spearman", (13.5, 16.5))

        w2 = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=99)
        k2 = w2.spawn(1, "knight", (10.5, 16.5))
        w2.spawn(2, "spearman", (13.5, 16.5))
        # Extra fogged enemy army far away
        w2.spawn(2, "pikeman", (28.5, 28.5))
        w2.spawn(2, "castle", (26.0, 26.0))
        w2.spawn(2, "villager", (29.5, 29.5))

        v1 = w1.observe(1)
        v2 = w2.observe(1)
        x1 = features(v1, k1, REFERENCE_RULES, (4.5, 16.5), (32, 32))
        x2 = features(v2, k2, REFERENCE_RULES, (4.5, 16.5), (32, 32))
        self.assertEqual(x1, x2)

        # Mutate memory, tick, hz, stock, age, pop, resources, building_workers, and own order/ready.
        fake_mem = (
            Contact(77, 2, "castle", (11.0, 16.5), 4800.0, 1, True),
            Contact(78, 2, "villager", (11.5, 16.5), 25.0, 1, True),
        )
        mut_own = tuple(
            replace(u, order=Order(u.id, "attack", w1.contact_id(1, e1)), ready=999, cargo=10)
            for u in v1.own
        )
        v_mut = replace(
            v1,
            tick=12345,
            hz=20,
            stock=(999, 888, 777, 666),
            age=4,
            pop=50,
            limit=200,
            own=mut_own,
            memory=fake_mem,
            building_workers=(1,),
        )
        x_mut = features(v_mut, k1, REFERENCE_RULES, (4.5, 16.5), (32, 32))
        self.assertEqual(x1, x_mut)

    def test_real_world_left_right_mirror_and_multiseed_invariances(self) -> None:
        # Real sim.World mirror test (spawning mirrored worlds with swapped slots & facing).
        w_left = World(
            Grid.plain(32, 32, water_y=18),
            [Slot(1, age=3, facing=1), Slot(2, age=3, facing=-1)],
            rules=STANDARD_RULES,
            seed=20,
        )
        w_right = World(
            Grid.plain(32, 32, water_y=18),
            [Slot(2, age=3, facing=-1), Slot(1, age=3, facing=1)],
            rules=STANDARD_RULES,
            seed=20,
        )
        placements = [
            (1, "knight", (10.5, 13.5)),
            (1, "ram", (11.5, 15.5)),
            (1, "galley", (12.5, 20.5)),
            (1, "archer", (9.5, 14.5)),
            (2, "spearman", (13.5, 13.5)),
            (2, "villager", (14.5, 14.5)),
            (2, "town_center", (16.0, 12.0)),
            (2, "tower", (15.0, 16.0)),
            (2, "fishing_ship", (15.5, 20.5)),
            (2, "galley", (17.5, 21.5)),
        ]
        left_ids, right_ids = [], []
        for seat, kind, (px, py) in placements:
            left_ids.append(w_left.spawn(seat, kind, (px, py)))
            right_ids.append(w_right.spawn(3 - seat, kind, (32.0 - px, py)))

        vl = w_left.observe(1)
        vr = w_right.observe(2)
        for idx, home in ((0, (4.5, 13.5)), (1, (4.5, 15.5)), (2, (4.5, 20.5))):
            xl = features(vl, left_ids[idx], STANDARD_RULES, home, (32, 32))
            xr = features(vr, right_ids[idx], STANDARD_RULES, (32.0 - home[0], home[1]), (32, 32))
            _assert_feature_invariants(self, xl)
            self.assertEqual(xl, xr)

        # Multi-seed randomized stress test: ID remap + LR mirror + TB mirror + permutation + memory/tick noise.
        land_kinds = ("knight", "ram", "spearman", "pikeman", "archer", "villager", "trade_cart", "mangonel")
        water_kinds = ("galley", "war_galley", "fire_ship", "cannon_galleon", "fishing_ship", "trade_ship", "transport")
        bldg_kinds = ("town_center", "tower", "castle", "barracks", "house", "wall", "mill")
        actor_kinds = ("knight", "ram", "galley", "fire_ship", "archer")

        for seed in range(24):
            rng = Random(1000 + seed)
            width, height = 36, 36
            bounds = (width, height)
            actor_kind = actor_kinds[seed % len(actor_kinds)]
            actor_spec = STANDARD_RULES.types[actor_kind]
            ax = round(rng.uniform(8.2, 27.8), 2)
            ay = round(rng.uniform(8.2, 27.8), 2)
            home = (round(rng.uniform(1.5, 34.5), 2), round(rng.uniform(1.5, 34.5), 2))
            own_list = [
                Own(1, actor_kind, (ax, ay), rng.uniform(1.0, float(actor_spec.hp)), Order(1, "idle"), 0, 0, 0, True, (), 0, "")
            ]
            uid = 2
            for _ in range(rng.randint(0, 4)):
                k = rng.choice(land_kinds + water_kinds + ("tower", "town_center"))
                sp = STANDARD_RULES.types[k]
                own_list.append(
                    Own(
                        uid,
                        k,
                        (round(rng.uniform(2.0, 34.0), 2), round(rng.uniform(2.0, 34.0), 2)),
                        rng.uniform(1.0, float(sp.hp)),
                        Order(uid, "idle"),
                        0,
                        0,
                        rng.choice((0, 2)) if sp.garrison else 0,
                        rng.choice((True, True, False)),
                        (),
                        0,
                        "",
                    )
                )
                uid += 1

            vis_list = []
            cid = 1
            for _ in range(rng.randint(1, 14)):
                owner = rng.choice((2, 3, 3, 4))  # seat 2 is ally, seats 3/4 are enemies
                k = rng.choice(land_kinds + water_kinds + bldg_kinds + ("dock",))
                sp = STANDARD_RULES.types[k]
                # Intentionally inject some exact distance ties on every 4th seed.
                if seed % 4 == 0 and cid in (1, 2):
                    k = "villager"
                    sp = STANDARD_RULES.types[k]
                    pos = (ax - 3.0 if cid == 1 else ax + 3.0, ay)
                else:
                    pos = (round(rng.uniform(2.0, 34.0), 2), round(rng.uniform(2.0, 34.0), 2))
                vis_list.append(
                    Contact(cid, owner, k, pos, rng.uniform(1.0, float(sp.hp)), seed, rng.choice((True, True, False)) if sp.footprint else True)
                )
                cid += 1

            base_view = View(
                seed, 10, 1, (1, 2), (0, 0, 0, 0), 3, len(own_list), 200,
                ("fletching",) if seed % 3 == 0 else (),
                tuple(own_list), tuple(vis_list), (), (), (), (1, 2, 3, 4), 200,
                "maritime" if seed % 5 == 0 else "",
            )
            base_x = features(base_view, 1, STANDARD_RULES, home, bounds)
            _assert_feature_invariants(self, base_x)

            # 1. ID remap
            remapped_v, new_actor = _remap_view_ids(base_view, 1, rng)
            self.assertEqual(features(remapped_v, new_actor, STANDARD_RULES, home, bounds), base_x)

            # 2. Left-right mirror
            lr_v = _mirror_view_x(base_view, width)
            self.assertEqual(features(lr_v, 1, STANDARD_RULES, (width - home[0], home[1]), bounds), base_x)

            # 3. Top-bottom mirror
            tb_v = _mirror_view_y(base_view, height)
            self.assertEqual(features(tb_v, 1, STANDARD_RULES, (home[0], height - home[1]), bounds), base_x)

            # 4. Combined permutation + ID remap + mirror + memory/tick noise
            combo_v = _permute_view(_mirror_view_x(remapped_v, width), rng)
            combo_v = replace(
                combo_v,
                tick=seed + 5000,
                memory=(Contact(99999, 99, "castle", (ax, ay), 4800.0, 0, True),),
            )
            self.assertEqual(
                features(combo_v, new_actor, STANDARD_RULES, (width - home[0], home[1]), bounds),
                base_x,
            )


class TestValidationAndCustomRules(unittest.TestCase):
    def test_input_validation_and_actor_eligibility(self) -> None:
        grid = Grid.plain(24, 24)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=30)
        knight = world.spawn(1, "knight", (8.5, 12.5))
        vil = world.spawn(1, "villager", (9.5, 12.5))
        house = world.spawn(1, "house", (6.0, 12.0))
        tower_f = world.spawn(1, "tower", (6.0, 15.0), foundation=True)
        view = world.observe(1)
        home = (4.5, 12.5)
        bounds = (24, 24)

        with self.assertRaises(TypeError):
            features("not-a-view", knight, REFERENCE_RULES, home, bounds)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            features(view, True, REFERENCE_RULES, home, bounds)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            features(view, knight, "not-rules", home, bounds)  # type: ignore[arg-type]

        for bad_bounds in ((0, 24), (24, -1), (24.0, 24), (True, 24), (24,)):
            with self.assertRaises(ValueError):
                features(view, knight, REFERENCE_RULES, home, bad_bounds)  # type: ignore[arg-type]

        for bad_home in ((-0.1, 5.0), (24.0, 5.0), (5.0, 24.0), (float("nan"), 5.0), (True, 5.0)):
            with self.assertRaises(ValueError):
                features(view, knight, REFERENCE_RULES, bad_home, bounds)  # type: ignore[arg-type]

        for bad_actor in (9999, vil, house, tower_f):
            with self.assertRaises(ValueError):
                features(view, bad_actor, REFERENCE_RULES, home, bounds)

        # Garrisoned or unfinished mobile actor
        garrisoned_view = replace(
            view, own=tuple(replace(u, inside=house) if u.id == knight else u for u in view.own)
        )
        with self.assertRaises(ValueError):
            features(garrisoned_view, knight, REFERENCE_RULES, home, bounds)

        unfinished_view = replace(
            view, own=tuple(replace(u, finished=False) if u.id == knight else u for u in view.own)
        )
        with self.assertRaises(ValueError):
            features(unfinished_view, knight, REFERENCE_RULES, home, bounds)

        # Defeated owner
        defeated_view = replace(view, active_players=(2,))
        with self.assertRaises(ValueError):
            features(defeated_view, knight, REFERENCE_RULES, home, bounds)

        # Unknown contact kind or own kind
        bad_contact_view = replace(
            view, visible=(Contact(1, 2, "unknown_unit", (10.5, 12.5), 10.0, 0, True),)
        )
        with self.assertRaises(ValueError):
            features(bad_contact_view, knight, REFERENCE_RULES, home, bounds)

        bad_tech_view = replace(view, techs=("nonexistent_tech",))
        with self.assertRaises(ValueError):
            features(bad_tech_view, knight, REFERENCE_RULES, home, bounds)

    def test_sentinel_never_collides_with_huge_distances_and_custom_rules(self) -> None:
        custom = Rules(
            "custom-test",
            [
                Spec("galley", hp=100, speed=1.4, sight=8, medium="water", group="ship", attack=6, reach=5),
                Spec("armed_fisher", hp=60, speed=1.1, sight=6, medium="water", group="worker", gathers=("food",), attack=3, reach=4),
                Spec("uncrewable_fort", hp=500, footprint=2, pop=0, sight=8, attack=10, reach=8, needs_crew=True, garrison=0),
                Spec("uncrewable_ship", hp=100, speed=1.2, sight=8, medium="water", group="ship", attack=10, reach=5, needs_crew=True, garrison=0),
            ],
        )
        own = (Own(1, "galley", (1.0, 1.0), 100.0, Order(1, "idle"), 0, 0, 0, True, (), 0, ""),)
        vis = (
            Contact(1, 2, "armed_fisher", (1500.0, 1.0), 60.0, 0, True),
            Contact(2, 2, "uncrewable_fort", (4.0, 1.0), 500.0, 0, True),
            Contact(3, 2, "uncrewable_ship", (4.0, 2.0), 100.0, 0, True),
        )
        view = View(0, 10, 1, (1,), (0, 0, 0, 0), 1, 1, 10, (), own, vis, (), (), (), (1, 2))
        x = features(view, 1, custom, (1900.0, 1.0), (2000, 2000))
        _assert_feature_invariants(self, x)

        # Clamped to 99_998, strictly less than MISSING_DIST = 99_999.
        self.assertEqual(x["home_dist_ct"], 99_998)
        self.assertEqual(x["enemy_eco_dist_ct"], 99_998)
        self.assertLess(x["enemy_eco_dist_ct"], MISSING_DIST)
        # Armed fisher is eco, NEVER warship or threat.
        self.assertEqual(x["enemy_warship_near"], 0)
        self.assertEqual(x["enemy_warship_dist_ct"], MISSING_DIST)
        # Uncrewable fort & ship (needs_crew=True, garrison=0) cannot fire -> not defense/threat/warship.
        self.assertEqual(x["enemy_defense_near"], 0)
        self.assertEqual(x["enemy_threat_near"], 0)
        self.assertEqual(x["defense_fire_margin_ct"], MISSING_MARGIN)
        # Fort is still a targetable building.
        self.assertEqual(x["enemy_building_near"], 1)

    def test_radius_boundaries_rotation_translation_and_dynamic_ally_flip(self) -> None:
        # Check exact SUPPORT_RADIUS (8.0) and NEAR_RADIUS (10.0) cutoff,
        # plus 180-deg rotation, translation, and enemy<->ally flip.
        kspec = REFERENCE_RULES.types["knight"]
        sspec = REFERENCE_RULES.types["spearman"]
        r_sum = kspec.radius + sspec.radius
        own = (
            Own(1, "knight", (15.0, 15.0), 100.0, Order(1, "idle"), 0, 0, 0, True, (), 0, ""),
            Own(2, "spearman", (15.0 - (SUPPORT_RADIUS + r_sum), 15.0), 45.0, Order(2, "idle"), 0, 0, 0, True, (), 0, ""),
            Own(3, "spearman", (15.0 - (SUPPORT_RADIUS + r_sum + 0.02), 15.0), 45.0, Order(3, "idle"), 0, 0, 0, True, (), 0, ""),
        )
        vis = (
            Contact(1, 2, "spearman", (15.0 + (NEAR_RADIUS + r_sum), 15.0), 45.0, 0, True),
            Contact(2, 2, "spearman", (15.0 + (NEAR_RADIUS + r_sum + 0.02), 15.0), 45.0, 0, True),
        )
        bounds = (40, 40)
        home = (10.0, 15.0)
        view = View(0, 10, 1, (1,), (0, 0, 0, 0), 3, 3, 10, (), own, vis, (), (), (), (1, 2))
        x = features(view, 1, REFERENCE_RULES, home, bounds)
        _assert_feature_invariants(self, x)
        self.assertEqual(x["ally_support_near"], 1)
        self.assertEqual(x["ally_support_dist_ct"], 800)
        self.assertEqual(x["enemy_spear_near"], 1)
        self.assertEqual(x["enemy_spear_dist_ct"], 1000)

        # Far-only enemy (> NEAR_RADIUS): near == 0, dist_ct still populated (not sentinel).
        far_only = replace(view, visible=(vis[1],))
        xf = features(far_only, 1, REFERENCE_RULES, home, bounds)
        self.assertEqual(xf["enemy_spear_near"], 0)
        self.assertEqual(xf["enemy_spear_dist_ct"], 1002)

        # Flip seat 2 to ally -> zero enemies, seat 2 unit at sep=10 is still > SUPPORT_RADIUS so near stays 1.
        allied_view = replace(view, allies=(1, 2))
        xa = features(allied_view, 1, REFERENCE_RULES, home, bounds)
        self.assertEqual(xa["enemy_spear_near"], 0)
        self.assertEqual(xa["enemy_spear_dist_ct"], MISSING_DIST)
        self.assertEqual(xa["enemy_threat_near"], 0)
        self.assertEqual(xa["ally_support_near"], 1)

        # 180-deg rotation and translation invariance
        rot_v = _mirror_view_y(_mirror_view_x(view, 40), 40)
        self.assertEqual(features(rot_v, 1, REFERENCE_RULES, (40 - home[0], 40 - home[1]), bounds), x)
        dx, dy = 3.25, -2.75
        shifted_v = replace(
            view,
            own=tuple(replace(u, pos=(u.pos[0] + dx, u.pos[1] + dy)) for u in view.own),
            visible=tuple(replace(c, pos=(c.pos[0] + dx, c.pos[1] + dy)) for c in view.visible),
        )
        self.assertEqual(
            features(shifted_v, 1, REFERENCE_RULES, (home[0] + dx, home[1] + dy), bounds),
            x,
        )


if __name__ == "__main__":
    unittest.main()
