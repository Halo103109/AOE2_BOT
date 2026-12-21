"""Offline unit and sim.World scenario tests for training.apprentice.intents."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from random import Random
import unittest

from sim import Grid, Order, Rules, Slot, World
from sim.model import Contact, Own, View
from training.apprentice import intents
from training.apprentice.intents import GUARD, KEEP, WITHDRAW, encode, menu

REPO_ROOT = Path(__file__).resolve().parent.parent
STANDARD_RULES = Rules.load(REPO_ROOT / "sim" / "standard.json")
REFERENCE_RULES = Rules.load()


def _assert_menu_invariants(case: unittest.TestCase, m: dict[str, Order | None]) -> None:
    case.assertIsInstance(m, dict)
    case.assertGreaterEqual(len(m), 3)
    keys = list(m.keys())
    case.assertEqual(keys[0], KEEP)
    case.assertIsNone(m[KEEP])
    case.assertEqual(len(keys), len(set(keys)))
    for k in keys:
        case.assertIs(type(k), str)
        case.assertTrue(k)
    values = list(m.values())
    case.assertEqual(len(values), len(set(values)))
    for k, v in m.items():
        case.assertEqual(encode(m, v), k)
        case.assertEqual(encode(menu=m, order=v), k)


def _issue_all_menu_orders_in_forks(
    case: unittest.TestCase,
    world: World,
    owner: int,
    actor_id: int,
    m: dict[str, Order | None],
    *,
    steps: int = 2,
) -> None:
    """Verify every candidate in menu is accepted by sim.World and steps without error."""
    for key, order in m.items():
        fork = world.fork()
        if order is not None:
            receipts = fork.issue({owner: [order]})
            case.assertEqual(
                receipts,
                ((owner, actor_id, ""),),
                f"order for key {key!r} ({order}) rejected: {receipts}",
            )
        for _ in range(steps):
            if fork.outcome is None:
                fork.step()


class TestNamespaceAndContract(unittest.TestCase):
    def test_namespace_package_has_no_init_py(self) -> None:
        init_file = REPO_ROOT / "training" / "apprentice" / "__init__.py"
        self.assertFalse(init_file.exists())
        self.assertTrue(callable(intents.menu))
        self.assertTrue(callable(intents.encode))

    def test_no_enemies_yields_minimal_stable_menu(self) -> None:
        grid = Grid.plain(24, 24)
        world = World(grid, [Slot(1), Slot(2)], rules=REFERENCE_RULES, seed=1)
        knight = world.spawn(1, "knight", (6.5, 12.5))
        world.spawn(2, "knight", (22.5, 12.5))  # out of sight (sight=7)
        view = world.observe(1)
        home = (3.5, 12.5)
        m = menu(view, knight, REFERENCE_RULES, home, (24, 24))
        _assert_menu_invariants(self, m)
        self.assertEqual(list(m.keys()), [KEEP, GUARD, WITHDRAW])
        self.assertEqual(m[GUARD], Order(knight, "guard"))
        self.assertEqual(m[WITHDRAW], Order(knight, "move", point=(3.5, 12.5)))
        _issue_all_menu_orders_in_forks(self, world, 1, knight, m)


class TestRealWorldLandNavalAndSiege(unittest.TestCase):
    def test_land_skirmish_grouping_and_deduplication(self) -> None:
        grid = Grid.plain(32, 32)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=2)
        knight = world.spawn(1, "knight", (10.5, 16.5))
        # All within knight sight (7)
        spear = world.spawn(2, "spearman", (13.0, 16.5))       # nearest threat (d=2.5)
        archer = world.spawn(2, "archer", (14.5, 16.5))        # archer (d=4.0)
        vil = world.spawn(2, "villager", (13.5, 18.0))         # economy (d=3.35)
        wall = world.spawn(2, "wall", (11.5, 19.5))            # nearest building (1x1)
        barracks = world.spawn(2, "barracks", (14.5, 12.5))    # production building (3x3)
        house = world.spawn(2, "house", (10.0, 12.0))          # eco building (2x2)
        tower = world.spawn(2, "tower", (15.0, 20.0))          # defense building (2x2)

        view = world.observe(1)
        m = menu(view, knight, REFERENCE_RULES, (4.5, 16.5), (32, 32))
        _assert_menu_invariants(self, m)

        self.assertEqual(m["attack_threat"], Order(knight, "attack", world.contact_id(1, spear)))
        self.assertEqual(m["attack_economy"], Order(knight, "attack", world.contact_id(1, vil)))
        self.assertEqual(m["attack_archer"], Order(knight, "attack", world.contact_id(1, archer)))
        self.assertNotIn("attack_infantry", m)  # spear already assigned to attack_threat (dedup)
        self.assertEqual(m["attack_building"], Order(knight, "attack", world.contact_id(1, wall)))
        self.assertEqual(m["attack_defense"], Order(knight, "attack", world.contact_id(1, tower)))
        self.assertEqual(
            m["attack_production"], Order(knight, "attack", world.contact_id(1, barracks))
        )
        self.assertEqual(
            m["attack_eco_building"], Order(knight, "attack", world.contact_id(1, house))
        )
        _issue_all_menu_orders_in_forks(self, world, 1, knight, m, steps=4)

    def test_coastal_naval_and_land_melee_compatibility(self) -> None:
        # Rows 0..13 land, rows 14..27 water
        grid = Grid.plain(28, 28, water_y=14)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=3)
        my_galley = world.spawn(1, "galley", (12.5, 16.5))
        my_knight = world.spawn(1, "knight", (12.5, 12.5))
        my_archer = world.spawn(1, "archer", (11.5, 12.5))

        enemy_pike = world.spawn(2, "pikeman", (14.5, 13.5))         # land melee (cannot hit galley)
        enemy_archer = world.spawn(2, "archer", (15.5, 13.5))        # land ranged (threat to galley)
        enemy_fish = world.spawn(2, "fishing_ship", (14.5, 16.5))    # unarmed water economy
        enemy_trans = world.spawn(2, "transport", (13.5, 17.5))      # unarmed water ship
        enemy_galley = world.spawn(2, "galley", (17.5, 17.5))        # armed warship (farther than archer)
        enemy_dock = world.spawn(2, "dock", (19.5, 15.5))            # water building (3x3, sep=5.05 > archer sep=3.54)

        view = world.observe(1)
        bounds = (28, 28)

        # Galley sees shore + sea: shore pikeman is NOT a threat to galley, archer IS a threat.
        gm = menu(view, my_galley, REFERENCE_RULES, (4.5, 16.5), bounds)
        _assert_menu_invariants(self, gm)
        self.assertEqual(gm["attack_threat"], Order(my_galley, "attack", world.contact_id(1, enemy_archer)))
        self.assertEqual(gm["attack_economy"], Order(my_galley, "attack", world.contact_id(1, enemy_fish)))
        self.assertEqual(gm["attack_infantry"], Order(my_galley, "attack", world.contact_id(1, enemy_pike)))
        self.assertEqual(gm["attack_ship"], Order(my_galley, "attack", world.contact_id(1, enemy_trans)))
        self.assertEqual(gm["attack_building"], Order(my_galley, "attack", world.contact_id(1, enemy_dock)))
        # Farther enemy_galley is not the nearest threat nor nearest ship -> unexpressible -> None
        self.assertIsNone(encode(gm, Order(my_galley, "attack", world.contact_id(1, enemy_galley))))
        _issue_all_menu_orders_in_forks(self, world, 1, my_galley, gm, steps=3)

        # Land melee knight CANNOT target water ships, CAN target coastal dock & land units.
        km = menu(view, my_knight, REFERENCE_RULES, (4.5, 10.5), bounds)
        _assert_menu_invariants(self, km)
        knight_targets = {o.target for o in km.values() if o is not None and o.verb == "attack"}
        for ship in (enemy_fish, enemy_trans, enemy_galley):
            ship_handle = world.contact_id(1, ship)
            self.assertNotIn(ship_handle, knight_targets)
            self.assertIsNone(encode(km, Order(my_knight, "attack", ship_handle)))
        self.assertIn(world.contact_id(1, enemy_dock), knight_targets)
        _issue_all_menu_orders_in_forks(self, world, 1, my_knight, km, steps=3)

        # Land ranged archer CAN target water ships across the coastline.
        am = menu(view, my_archer, REFERENCE_RULES, (4.5, 10.5), bounds)
        _assert_menu_invariants(self, am)
        self.assertEqual(am["attack_economy"], Order(my_archer, "attack", world.contact_id(1, enemy_fish)))
        self.assertEqual(am["attack_ship"], Order(my_archer, "attack", world.contact_id(1, enemy_trans)))
        _issue_all_menu_orders_in_forks(self, world, 1, my_archer, am, steps=3)

    def test_ram_siege_targets_and_real_combat_execution(self) -> None:
        grid = Grid.plain(28, 28, water_y=18)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=4)
        ram = world.spawn(1, "ram", (10.5, 15.5))
        wall = world.spawn(2, "wall", (12.5, 15.5))
        barracks = world.spawn(2, "barracks", (14.5, 12.5))
        tower = world.spawn(2, "tower", (14.0, 17.0), foundation=True)  # unfinished defense!
        knight = world.spawn(2, "knight", (13.5, 15.5))
        galley = world.spawn(2, "galley", (12.5, 19.5))  # water mobile -> ram cannot target

        view = world.observe(1)
        rm = menu(view, ram, REFERENCE_RULES, (4.5, 15.5), (28, 28))
        _assert_menu_invariants(self, rm)

        self.assertEqual(rm["attack_threat"], Order(ram, "attack", world.contact_id(1, knight)))
        self.assertEqual(rm["attack_building"], Order(ram, "attack", world.contact_id(1, wall)))
        self.assertEqual(rm["attack_defense"], Order(ram, "attack", world.contact_id(1, tower)))
        self.assertEqual(rm["attack_production"], Order(ram, "attack", world.contact_id(1, barracks)))
        self.assertIsNone(encode(rm, Order(ram, "attack", world.contact_id(1, galley))))

        # Execute ram attack on wall in real world and confirm wall takes siege damage.
        before_hp = world.units[wall].hp
        receipts = world.issue({1: [rm["attack_building"]]})
        self.assertEqual(receipts, ((1, ram, ""),))
        for _ in range(16):
            world.step()
        self.assertLess(world.units[wall].hp, before_hp)

    def test_standard_rules_techs_civ_and_systems_view(self) -> None:
        grid = Grid.plain(28, 28, water_y=14)
        world = World(
            grid,
            [
                Slot(1, age=3, civ="maritime", techs=("fletching", "bodkin_arrow")),
                Slot(2, age=3, civ="cavalry"),
            ],
            rules=STANDARD_RULES,
            seed=5,
            systems={"relations": {"locked_teams": False, "shared_vision": True}},
        )
        galley = world.spawn(1, "galley", (10.5, 16.5))
        monk = world.spawn(2, "monk", (12.5, 13.5))
        trade_ship = world.spawn(2, "trade_ship", (13.5, 16.5))
        mangonel = world.spawn(2, "mangonel", (14.5, 12.5))

        view = world.observe(1)  # SystemsView (subclass of View)
        m = menu(view, galley, STANDARD_RULES, (4.5, 16.5), (28, 28))
        _assert_menu_invariants(self, m)
        self.assertEqual(m["attack_threat"], Order(galley, "attack", world.contact_id(1, mangonel)))
        self.assertEqual(m["attack_economy"], Order(galley, "attack", world.contact_id(1, trade_ship)))
        self.assertEqual(m["attack_support"], Order(galley, "attack", world.contact_id(1, monk)))
        _issue_all_menu_orders_in_forks(self, world, 1, galley, m, steps=3)


class TestEdgePoliciesAndStability(unittest.TestCase):
    def test_existing_order_and_distance_tie_stability(self) -> None:
        grid = Grid.plain(32, 32)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=6)
        knight = world.spawn(1, "knight", (10.5, 16.5))
        # Two completely equidistant, identical enemies (symmetric in y)
        e_top = world.spawn(2, "archer", (13.5, 14.5))
        e_bot = world.spawn(2, "archer", (13.5, 18.5))
        home = (4.5, 16.5)

        # Initially idle: local frame picks deterministically regardless of contact.id
        v0 = world.observe(1)
        m0 = menu(v0, knight, REFERENCE_RULES, home, (32, 32))
        h_top = world.contact_id(1, e_top)
        h_bot = world.contact_id(1, e_bot)
        first_handle = m0["attack_threat"].target
        other_handle = h_bot if first_handle == h_top else h_top

        # Suppose unit is already attacking the other equidistant target:
        # command stability keeps that active target on exact distance tie!
        other_order = Order(knight, "attack", other_handle)
        self.assertEqual(world.issue({1: [other_order]}), ((1, knight, ""),))
        v1 = world.observe(1)
        m1 = menu(v1, knight, REFERENCE_RULES, home, (32, 32))
        _assert_menu_invariants(self, m1)
        self.assertEqual(m1["attack_threat"], other_order)
        self.assertEqual(encode(m1, other_order), "attack_threat")
        self.assertEqual(encode(m1, None), KEEP)

        # Already guarding: guard stays in menu, both None -> keep and Order(guard) -> guard match
        guard_order = Order(knight, "guard")
        self.assertEqual(world.issue({1: [guard_order]}), ((1, knight, ""),))
        v2 = world.observe(1)
        m2 = menu(v2, knight, REFERENCE_RULES, home, (32, 32))
        self.assertIn(GUARD, m2)
        self.assertEqual(encode(m2, guard_order), GUARD)
        self.assertEqual(encode(m2, None), KEEP)
        # Re-issuing existing guard order is idempotent in World
        self.assertEqual(world.issue({1: [m2[GUARD]]}), ((1, knight, ""),))

        # Already withdrawing to home: withdraw stays in menu and re-issuing does not reset progress
        withdraw_order = m2[WITHDRAW]
        self.assertEqual(world.issue({1: [withdraw_order]}), ((1, knight, ""),))
        world.step()
        self.assertTrue(world.units[knight].started)
        v3 = world.observe(1)
        m3 = menu(v3, knight, REFERENCE_RULES, home, (32, 32))
        self.assertEqual(encode(m3, withdraw_order), WITHDRAW)
        self.assertEqual(encode(m3, None), KEEP)
        self.assertEqual(world.issue({1: [m3[WITHDRAW]]}), ((1, knight, ""),))
        self.assertTrue(world.units[knight].started)

    def test_target_lost_to_fog_memory_only_is_not_legal_attack(self) -> None:
        grid = Grid.plain(32, 32)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=7)
        knight = world.spawn(1, "knight", (10.5, 16.5))
        # Enemy house is spotted first; then knight steps back so house stays in fog memory only.
        enemy_house = world.spawn(2, "house", (17.0, 16.0))
        v0 = world.observe(1)
        handle = world.contact_id(1, enemy_house)
        self.assertIsNotNone(handle)
        m0 = menu(v0, knight, REFERENCE_RULES, (4.5, 16.5), (32, 32))
        self.assertEqual(m0["attack_building"], Order(knight, "attack", handle))

        # Knight steps left out of sight of the house -> house moves from visible to memory
        self.assertEqual(
            world.issue({1: [Order(knight, "move", point=(6.5, 16.5))]}),
            ((1, knight, ""),),
        )
        for _ in range(12):
            world.step()
            v = world.observe(1)
            if not v.visible:
                break

        v_lost = world.observe(1)
        self.assertEqual(v_lost.visible, ())
        # Remembered in fog memory, NOT in visible
        self.assertTrue(any(c.id == handle for c in v_lost.memory))
        m_lost = menu(v_lost, knight, REFERENCE_RULES, (4.5, 16.5), (32, 32))
        _assert_menu_invariants(self, m_lost)
        self.assertEqual(list(m_lost.keys()), [KEEP, GUARD, WITHDRAW])
        # Old attack order can no longer be strictly encoded
        self.assertIsNone(encode(m_lost, Order(knight, "attack", handle)))
        self.assertEqual(encode(m_lost, None), KEEP)
        # Choosing keep (issuing no new order) steps cleanly in sim.World
        world.step()

        # Also verify a mobile target fleeing out of sight during an active attack order
        w2 = World(Grid.plain(36, 36), [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=70)
        k2 = w2.spawn(1, "knight", (10.5, 18.5))
        scout = w2.spawn(2, "scout", (16.5, 18.5))
        h2 = w2.contact_id(1, scout)
        w2.issue({
            1: [Order(k2, "attack", h2)],
            2: [Order(scout, "move", point=(34.5, 18.5))],
        })
        for _ in range(40):
            w2.step()
            if not w2.observe(1).visible:
                break
        v2 = w2.observe(1)
        self.assertEqual(v2.visible, ())
        m2 = menu(v2, k2, REFERENCE_RULES, (4.5, 18.5), (36, 36))
        self.assertEqual(list(m2.keys()), [KEEP, GUARD, WITHDRAW])
        self.assertIsNone(encode(m2, Order(k2, "attack", h2)))
        w2.step()  # keep existing attack order safely resolves to idle without error

    def test_unexpressible_orders_strictly_return_none(self) -> None:
        grid = Grid.plain(32, 32)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=8)
        knight = world.spawn(1, "knight", (10.5, 16.5))
        other_knight = world.spawn(1, "knight", (8.5, 16.5))
        near_arch = world.spawn(2, "archer", (13.5, 16.5))
        far_arch = world.spawn(2, "archer", (16.5, 16.5))
        home = (4.5, 16.5)

        view = world.observe(1)
        m = menu(view, knight, REFERENCE_RULES, home, (32, 32))
        self.assertEqual(encode(m, Order(knight, "attack", world.contact_id(1, near_arch))), "attack_threat")

        unexpressible = [
            Order(knight, "move", point=(5.5, 16.5)),          # arbitrary waypoint != home
            Order(knight, "move", point=(4.5001, 16.5)),       # near-home != exact home
            Order(knight, "assault", point=home),              # assault != move
            Order(knight, "idle"),                             # idle not in menu
            Order(knight, "board", other_knight),              # non-combat verb
            Order(knight, "attack", world.contact_id(1, far_arch)),  # non-nearest same-class enemy
            Order(knight, "attack", 999),                      # unknown handle
            Order(other_knight, "guard"),                      # wrong actor
            Order(knight, "guard", target=1),                  # extra field
            Order(True, "guard"),                              # bool actor
            Order(knight, "move", point=(True, 16.5)),         # bool coordinate
        ]
        for bad in unexpressible:
            self.assertIsNone(encode(m, bad), f"expected None for {bad!r}")

    def test_withdraw_obstructed_and_wrong_medium_behavior(self) -> None:
        # Case 1: home inside our own solid town_center footprint -> accepted, then blocked on step
        grid = Grid.plain(28, 28, water_y=18)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=9)
        world.spawn(1, "town_center", (6.0, 10.0))
        knight = world.spawn(1, "knight", (12.5, 10.5))
        galley = world.spawn(1, "galley", (12.5, 21.5))

        view = world.observe(1)
        tc_home = (6.0, 10.0)  # solid land building footprint (obstructed for knight, wrong medium for galley)

        km = menu(view, knight, REFERENCE_RULES, tc_home, (28, 28))
        gm = menu(view, galley, REFERENCE_RULES, tc_home, (28, 28))
        self.assertEqual(km[WITHDRAW], Order(knight, "move", point=tc_home))
        self.assertEqual(gm[WITHDRAW], Order(galley, "move", point=tc_home))

        # World.issue accepts both (command-protocol legal); World.step records blocked safely.
        receipts = world.issue({1: [km[WITHDRAW], gm[WITHDRAW]]})
        self.assertEqual(receipts, ((1, knight, ""), (1, galley, "")))
        world.step()
        blocked_actors = {e["actor"] for e in world.events if e["event"] == "blocked"}
        self.assertIn(knight, blocked_actors)
        self.assertIn(galley, blocked_actors)

        # Case 2: walled-off open land tile -> accepted, then blocked on step
        grid_wall = Grid.plain(24, 24)
        w_wall = World(grid_wall, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=91)
        for wx, wy in (
            (3.5, 9.5), (4.5, 9.5), (5.5, 9.5),
            (3.5, 10.5), (5.5, 10.5),
            (3.5, 11.5), (4.5, 11.5), (5.5, 11.5),
        ):
            w_wall.spawn(1, "wall", (wx, wy))
        walled_knight = w_wall.spawn(1, "knight", (10.5, 10.5))
        wm = menu(w_wall.observe(1), walled_knight, REFERENCE_RULES, (4.5, 10.5), (24, 24))
        self.assertEqual(w_wall.issue({1: [wm[WITHDRAW]]}), ((1, walled_knight, ""),))
        w_wall.step()
        self.assertIn(walled_knight, {e["actor"] for e in w_wall.events if e["event"] == "blocked"})

        # Case 3: open rally points in the right medium arrive cleanly
        open_land_home = (9.5, 10.5)
        open_water_home = (9.5, 21.5)
        v2 = world.observe(1)
        km2 = menu(v2, knight, REFERENCE_RULES, open_land_home, (28, 28))
        gm2 = menu(v2, galley, REFERENCE_RULES, open_water_home, (28, 28))
        self.assertEqual(world.issue({1: [km2[WITHDRAW], gm2[WITHDRAW]]}), ((1, knight, ""), (1, galley, "")))
        for _ in range(20):
            world.step()
        arrived = {e["actor"] for e in world.events if e["event"] == "arrive"}
        self.assertIn(knight, arrived)
        self.assertIn(galley, arrived)


class TestMirrorSeatSwapAndBiasControl(unittest.TestCase):
    def _mirror_case(self, transform: str, seed: int) -> None:
        rng = Random(seed)
        width, height = 36, 28
        # Pick asymmetric base near one corner so both axes reflect cleanly
        home = (5.5, 6.5)
        actor_pos = (13.5, 13.5)

        def xf(pt: tuple[float, float]) -> tuple[float, float]:
            x, y = pt
            if transform == "h":
                return (width - x, y)
            if transform == "v":
                return (x, height - y)
            if transform == "rot180":
                return (width - x, height - y)
            raise ValueError(transform)

        # Build several enemies, including deliberate equidistant ties
        enemies_spec = [
            ("spearman", (actor_pos[0] + 2.0, actor_pos[1] - 2.0), 45),
            ("spearman", (actor_pos[0] + 2.0, actor_pos[1] + 2.0), 45),
            ("archer", (actor_pos[0] + 3.0, actor_pos[1] + rng.uniform(-1.5, 1.5)), 30),
            ("villager", (actor_pos[0] - 2.0, actor_pos[1] + 2.0), 25),
            ("knight", (actor_pos[0] + 4.0, actor_pos[1] - 1.0), 80),
            ("knight", (actor_pos[0] + 4.0, actor_pos[1] + 1.0), 80),
        ]

        # World A: seat 1 vs seat 2, forward order
        wa = World(Grid.plain(width, height), [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=seed)
        ua = wa.spawn(1, "knight", actor_pos)
        ea_ids = [wa.spawn(2, kind, pos, hp=hp) for kind, pos, hp in enemies_spec]
        va = wa.observe(1)
        ma = menu(va, ua, REFERENCE_RULES, home, (width, height))
        _assert_menu_invariants(self, ma)

        # World B: swapped seats (seat 2 is actor, seat 1 is enemies), mirrored coordinates, REVERSED spawn order!
        wb = World(Grid.plain(width, height), [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=seed)
        ub = wb.spawn(2, "knight", xf(actor_pos))
        eb_ids_rev = [wb.spawn(1, kind, xf(pos), hp=hp) for kind, pos, hp in reversed(enemies_spec)]
        eb_ids = list(reversed(eb_ids_rev))
        vb = wb.observe(2)
        mb = menu(vb, ub, REFERENCE_RULES, xf(home), (width, height))
        _assert_menu_invariants(self, mb)

        self.assertEqual(list(ma.keys()), list(mb.keys()))
        # Map each contact handle back to its original logical enemy index
        handle_to_idx_a = {wa.contact_id(1, uid): idx for idx, uid in enumerate(ea_ids)}
        handle_to_idx_b = {wb.contact_id(2, uid): idx for idx, uid in enumerate(eb_ids)}
        for key in ma:
            oa, ob = ma[key], mb[key]
            if oa is None:
                self.assertIsNone(ob)
            elif oa.verb == "attack":
                self.assertEqual(ob.verb, "attack")
                self.assertEqual(
                    handle_to_idx_a[oa.target],
                    handle_to_idx_b[ob.target],
                    f"mirror={transform} seed={seed} key={key} diverged",
                )
            elif oa.verb == "move":
                self.assertEqual(ob.point, xf(oa.point))
            else:
                self.assertEqual(ob.verb, oa.verb)

    def test_horizontal_vertical_and_rot180_mirror_with_seat_swap_and_id_reversal(self) -> None:
        for transform in ("h", "v", "rot180"):
            for seed in range(1, 9):
                with self.subTest(transform=transform, seed=seed):
                    self._mirror_case(transform, seed)

    def test_horizontal_mirror_on_exact_midline(self) -> None:
        width, height = 32, 20
        home = (4.5, 10.0)
        actor_pos = (10.5, 10.0)
        enemies = [
            ("archer", (10.5, 7.0), 30),
            ("archer", (10.5, 13.0), 30),
            ("villager", (13.5, 10.0), 25),
        ]
        wa = World(Grid.plain(width, height), [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=21)
        ua = wa.spawn(1, "knight", actor_pos)
        ea = [wa.spawn(2, k, p, hp=hp) for k, p, hp in enemies]
        ma = menu(wa.observe(1), ua, REFERENCE_RULES, home, (width, height))

        wb = World(Grid.plain(width, height), [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=21)
        ub = wb.spawn(2, "knight", (width - actor_pos[0], actor_pos[1]))
        eb = list(reversed([
            wb.spawn(1, k, (width - p[0], p[1]), hp=hp) for k, p, hp in reversed(enemies)
        ]))
        mb = menu(wb.observe(2), ub, REFERENCE_RULES, (width - home[0], home[1]), (width, height))

        self.assertEqual(list(ma.keys()), list(mb.keys()))
        idx_a = {wa.contact_id(1, uid): i for i, uid in enumerate(ea)}
        idx_b = {wb.contact_id(2, uid): i for i, uid in enumerate(eb)}
        for key in ma:
            if ma[key] is not None and ma[key].verb == "attack":
                self.assertEqual(idx_a[ma[key].target], idx_b[mb[key].target])

    def test_pure_seat_swap_and_handle_permutation_invariance(self) -> None:
        grid = Grid.plain(30, 30)
        home = (5.5, 15.5)
        actor_pos = (12.5, 15.5)
        enemies = [
            ("archer", (15.5, 13.5), 30),
            ("archer", (15.5, 17.5), 30),
            ("villager", (14.5, 15.5), 25),
            ("house", (16.0, 12.0), 550),
        ]

        w1 = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=10)
        u1 = w1.spawn(1, "knight", actor_pos)
        e1 = [w1.spawn(2, k, p, hp=hp) for k, p, hp in enemies]
        m1 = menu(w1.observe(1), u1, REFERENCE_RULES, home, (30, 30))

        # Swap seat numbers (seat 2 owns actor, seat 1 owns enemies) AND reverse spawn order
        w2 = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=10)
        u2 = w2.spawn(2, "knight", actor_pos)
        e2 = list(reversed([w2.spawn(1, k, p, hp=hp) for k, p, hp in reversed(enemies)]))
        m2 = menu(w2.observe(2), u2, REFERENCE_RULES, home, (30, 30))

        self.assertEqual(list(m1.keys()), list(m2.keys()))
        idx1 = {w1.contact_id(1, uid): i for i, uid in enumerate(e1)}
        idx2 = {w2.contact_id(2, uid): i for i, uid in enumerate(e2)}
        for key in m1:
            if m1[key] is not None and m1[key].verb == "attack":
                self.assertEqual(idx1[m1[key].target], idx2[m2[key].target])


class TestNegativeCases(unittest.TestCase):
    def test_allies_never_appear_as_attack_candidates_team_and_relations(self) -> None:
        grid = Grid.plain(28, 28)
        # 2v1 asymmetric team: seat 1 and seat 2 are allies vs seat 3
        world = World(
            grid,
            [Slot(1, team=1, age=3), Slot(2, team=1, age=3), Slot(3, team=2, age=3)],
            rules=REFERENCE_RULES,
            seed=11,
        )
        my_knight = world.spawn(1, "knight", (10.5, 14.5))
        ally_archer = world.spawn(2, "archer", (11.5, 14.5))  # closer than enemy!
        ally_vil = world.spawn(2, "villager", (11.0, 15.0))
        enemy_pike = world.spawn(3, "pikeman", (14.5, 14.5))

        view = world.observe(1)
        # Confirm allies ARE visible in view.visible
        ally_handles = {world.contact_id(1, ally_archer), world.contact_id(1, ally_vil)}
        visible_handles = {c.id for c in view.visible}
        self.assertTrue(ally_handles <= visible_handles)

        m = menu(view, my_knight, REFERENCE_RULES, (4.5, 14.5), (28, 28))
        _assert_menu_invariants(self, m)
        attack_targets = {o.target for o in m.values() if o is not None and o.verb == "attack"}
        self.assertEqual(attack_targets, {world.contact_id(1, enemy_pike)})
        for ah in ally_handles:
            self.assertIsNone(encode(m, Order(my_knight, "attack", ah)))

        # Dynamic relations truce also excludes partner/truce seat from attack candidates
        rel_world = World(
            Grid.plain(28, 28),
            [Slot(1, age=3), Slot(2, age=3), Slot(3, age=3)],
            rules=REFERENCE_RULES,
            seed=111,
            systems={"relations": {"locked_teams": False}},
        )
        r_knight = rel_world.spawn(1, "knight", (10.5, 14.5))
        r_ally = rel_world.spawn(2, "archer", (11.5, 14.5))
        r_enemy = rel_world.spawn(3, "archer", (14.5, 14.5))
        # Establish live bilateral truce between seat 1 and seat 2
        self.assertEqual(
            rel_world.issue({1: [Order(r_knight, "offer_truce", 2)]}),
            ((1, r_knight, ""),),
        )
        rel_world.step()
        self.assertEqual(
            rel_world.issue({2: [Order(r_ally, "accept_truce", 1)]}),
            ((2, r_ally, ""),),
        )
        rel_world.step()
        rv = rel_world.observe(1)
        self.assertIn(2, rv.allies)
        rm = menu(rv, r_knight, REFERENCE_RULES, (4.5, 14.5), (28, 28))
        _assert_menu_invariants(self, rm)
        r_targets = {o.target for o in rm.values() if o is not None and o.verb == "attack"}
        self.assertEqual(r_targets, {rel_world.contact_id(1, r_enemy)})
        self.assertIsNone(encode(rm, Order(r_knight, "attack", rel_world.contact_id(1, r_ally))))

    def test_fog_hidden_enemy_never_leaks(self) -> None:
        grid = Grid.plain(40, 40)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=12)
        knight = world.spawn(1, "knight", (8.5, 20.5))
        world.spawn(2, "villager", (30.5, 20.5))  # completely in fog
        view = world.observe(1)
        self.assertEqual(view.visible, ())
        m = menu(view, knight, REFERENCE_RULES, (4.5, 20.5), (40, 40))
        self.assertEqual(list(m.keys()), [KEEP, GUARD, WITHDRAW])

    def test_ineligible_actors_rejected(self) -> None:
        grid = Grid.plain(28, 28, water_y=14)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=STANDARD_RULES, seed=13)
        transport = world.spawn(1, "transport", (10.5, 14.5))
        fishing_ship = world.spawn(1, "fishing_ship", (12.5, 18.5))
        trade_ship = world.spawn(1, "trade_ship", (14.5, 18.5))
        villager = world.spawn(1, "villager", (10.5, 10.5))
        monk = world.spawn(1, "monk", (11.5, 10.5))
        trade_cart = world.spawn(1, "trade_cart", (12.5, 10.5))
        tc = world.spawn(1, "town_center", (6.0, 6.0), garrison=2)
        tower = world.spawn(1, "tower", (14.0, 6.0))
        foundation = world.spawn(1, "barracks", (18.5, 6.5), foundation=True)
        foreign_knight = world.spawn(2, "knight", (13.5, 10.5))

        # Board a knight onto transport so inside != 0
        boarded_knight = world.spawn(1, "knight", (10.5, 13.5))
        self.assertEqual(
            world.issue({1: [Order(boarded_knight, "board", transport)]}),
            ((1, boarded_knight, ""),),
        )
        for _ in range(10):
            world.step()
            if world.units[boarded_knight].inside:
                break
        self.assertEqual(world.units[boarded_knight].inside, transport)

        view = world.observe(1)
        home = (4.5, 10.5)
        bounds = (28, 28)
        for bad_actor in (
            transport,
            fishing_ship,
            trade_ship,
            villager,
            monk,
            trade_cart,
            tc,
            tower,
            foundation,
            boarded_knight,
            foreign_knight,
            999999,
        ):
            with self.subTest(actor=bad_actor):
                with self.assertRaises(ValueError):
                    menu(view, bad_actor, STANDARD_RULES, home, bounds)

        # Synthetic unfinished mobile combat unit and uncrewed needs_crew mobile unit
        custom_data = REFERENCE_RULES.export()
        custom_data["types"]["crewed_chariot"] = {
            "hp": 100,
            "speed": 1.2,
            "attack": 8,
            "garrison": 2,
            "needs_crew": True,
            "group": "cavalry",
        }
        custom_rules = Rules.from_dict(custom_data)
        unfinished_knight = Own(
            id=101, kind="knight", pos=(10.5, 10.5), hp=100.0,
            order=Order(101, "idle"), ready=0, inside=0, capacity_used=0,
            finished=False, queue=(), cargo=0, cargo_kind="",
        )
        empty_chariot = Own(
            id=102, kind="crewed_chariot", pos=(11.5, 10.5), hp=100.0,
            order=Order(102, "idle"), ready=0, inside=0, capacity_used=0,
            finished=True, queue=(), cargo=0, cargo_kind="",
        )
        crewed_chariot = replace(empty_chariot, id=103, capacity_used=1)
        synth_view = View(
            tick=0, hz=4, owner=1, allies=(1,), stock=(0, 0, 0, 0),
            age=3, pop=3, limit=10, techs=(),
            own=(unfinished_knight, empty_chariot, crewed_chariot),
            visible=(), memory=(), resources=(),
        )
        with self.assertRaises(ValueError):
            menu(synth_view, 101, custom_rules, home, bounds)
        with self.assertRaises(ValueError):
            menu(synth_view, 102, custom_rules, home, bounds)
        cm = menu(synth_view, 103, custom_rules, home, bounds)
        _assert_menu_invariants(self, cm)

    def test_invalid_arguments_to_menu_and_encode(self) -> None:
        grid = Grid.plain(20, 20)
        world = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=REFERENCE_RULES, seed=14)
        knight = world.spawn(1, "knight", (10.5, 10.5))
        view = world.observe(1)
        m = menu(view, knight, REFERENCE_RULES, (4.5, 10.5), (20, 20))

        with self.assertRaises(TypeError):
            menu("not a view", knight, REFERENCE_RULES, (4.5, 10.5), (20, 20))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            menu(view, True, REFERENCE_RULES, (4.5, 10.5), (20, 20))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            menu(view, knight, "not rules", (4.5, 10.5), (20, 20))  # type: ignore[arg-type]
        for bad_home in ((-0.1, 5.0), (20.0, 5.0), (5.0, 20.0), (float("nan"), 5.0), (True, 5.0), (5.0,)):
            with self.assertRaises(ValueError):
                menu(view, knight, REFERENCE_RULES, bad_home, (20, 20))  # type: ignore[arg-type]
        for bad_bounds in ((0, 20), (20, -1), (20.0, 20), (True, 20), (20,)):
            with self.assertRaises(ValueError):
                menu(view, knight, REFERENCE_RULES, (4.5, 10.5), bad_bounds)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            encode([], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            encode(m, "guard")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            encode({"": None}, None)
        with self.assertRaises(ValueError):
            encode({"a": Order(knight, "guard"), "b": Order(knight, "guard")}, None)
        with self.assertRaises(ValueError):
            encode({"a": None, "b": None}, None)

    def test_custom_mobile_group_supported_without_key_collision(self) -> None:
        custom_data = REFERENCE_RULES.export()
        custom_data["types"]["hand_cannoneer"] = {
            "hp": 35,
            "speed": 0.96,
            "attack": 17,
            "pierce": True,
            "reach": 7,
            "group": "gunpowder",
        }
        custom_rules = Rules.from_dict(custom_data)
        knight_own = Own(
            id=1, kind="knight", pos=(10.5, 10.5), hp=100.0,
            order=Order(1, "idle"), ready=0, inside=0, capacity_used=0,
            finished=True, queue=(), cargo=0, cargo_kind="",
        )
        # Closer spear takes attack_threat; gunpowder unit takes attack_gunpowder
        view = View(
            tick=0, hz=4, owner=1, allies=(1,), stock=(0, 0, 0, 0),
            age=3, pop=1, limit=10, techs=(), own=(knight_own,),
            visible=(
                Contact(1, 2, "spearman", (12.5, 10.5), 45.0, 0, True),
                Contact(2, 2, "hand_cannoneer", (14.5, 10.5), 35.0, 0, True),
            ),
            memory=(), resources=(),
        )
        m = menu(view, 1, custom_rules, (4.5, 10.5), (24, 24))
        _assert_menu_invariants(self, m)
        self.assertEqual(m["attack_threat"], Order(1, "attack", 1))
        self.assertEqual(m["attack_gunpowder"], Order(1, "attack", 2))

    def test_tech_reach_upgrade_enables_cross_coast_targeting(self) -> None:
        custom_data = REFERENCE_RULES.export()
        custom_data["techs"]["long_lance"] = {
            "producer": "smith",
            "age": 2,
            "seconds": 20,
            "cost": [100, 0, 50, 0],
            "groups": ["cavalry"],
            "changes": {"reach": 1.0},
        }
        custom_rules = Rules.from_dict(custom_data)
        grid = Grid.plain(24, 24, water_y=12)

        # Without long_lance: knight reach=0.45 -> cannot target enemy galley
        w_no = World(grid, [Slot(1, age=3), Slot(2, age=3)], rules=custom_rules, seed=31)
        k_no = w_no.spawn(1, "knight", (10.5, 11.5))
        g_no = w_no.spawn(2, "galley", (11.5, 12.5))
        m_no = menu(w_no.observe(1), k_no, custom_rules, (4.5, 10.5), (24, 24))
        self.assertIsNone(encode(m_no, Order(k_no, "attack", w_no.contact_id(1, g_no))))

        # With long_lance: knight reach=1.45 >= 1 -> CAN target enemy galley, accepted by World!
        w_yes = World(
            grid,
            [Slot(1, age=3, techs=("long_lance",)), Slot(2, age=3)],
            rules=custom_rules,
            seed=31,
        )
        k_yes = w_yes.spawn(1, "knight", (10.5, 11.5))
        g_yes = w_yes.spawn(2, "galley", (11.5, 12.5))
        m_yes = menu(w_yes.observe(1), k_yes, custom_rules, (4.5, 10.5), (24, 24))
        _assert_menu_invariants(self, m_yes)
        self.assertEqual(m_yes["attack_threat"], Order(k_yes, "attack", w_yes.contact_id(1, g_yes)))
        _issue_all_menu_orders_in_forks(self, w_yes, 1, k_yes, m_yes)

    def test_multi_seed_small_world_rollout_acceptance(self) -> None:
        land_kinds = ("knight", "archer", "pikeman", "skirmisher", "ram")
        water_kinds = ("galley", "fire_ship", "cannon_galleon")
        enemy_land = ("spearman", "archer", "knight", "villager", "skirmisher", "ram")
        enemy_water = ("galley", "fishing_ship", "transport")
        for seed in range(1, 9):
            rng = Random(seed * 101)
            coastal = seed % 2 == 0
            grid = Grid.plain(28, 28, water_y=14 if coastal else None)
            world = World(grid, [Slot(1, age=4), Slot(2, age=4)], rules=REFERENCE_RULES, seed=seed)
            actor_kind = rng.choice(water_kinds if coastal else land_kinds)
            actor_pos = (12.5, 16.5) if coastal else (12.5, 12.5)
            home = (4.5, 16.5) if coastal else (4.5, 12.5)
            actor = world.spawn(1, actor_kind, actor_pos)
            for _ in range(4):
                ek = rng.choice(enemy_land)
                world.spawn(2, ek, (rng.uniform(10.5, 16.5), rng.uniform(9.5, 13.5)))
            if coastal:
                for _ in range(3):
                    wk = rng.choice(enemy_water)
                    world.spawn(2, wk, (rng.uniform(10.5, 16.5), rng.uniform(14.5, 19.5)))
            view = world.observe(1)
            m = menu(view, actor, REFERENCE_RULES, home, (28, 28))
            _assert_menu_invariants(self, m)
            _issue_all_menu_orders_in_forks(self, world, 1, actor, m, steps=2)


if __name__ == "__main__":
    unittest.main()
