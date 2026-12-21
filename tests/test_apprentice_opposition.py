"""Offline tests for stateless view-only apprentice sparring opposition."""
from __future__ import annotations

from math import dist
import unittest

from sim import Grid, Order, Rules, Slot, World
from sim.combat import can_target
from sim.run import run
from training.apprentice.opposition import (
    MODES,
    RETREAT_STEP,
    SAFE_HOME_RADIUS,
    policy,
)


def _rejected(world: World) -> list[dict]:
    return [e for e in world.events if e["event"] == "rejected"]


def _accepted(world: World, owner: int | None = None) -> list[dict]:
    return [
        e
        for e in world.events
        if e["event"] == "accepted" and (owner is None or e["owner"] == owner)
    ]


class ContractAndStatelessTests(unittest.TestCase):
    def setUp(self):
        self.rules = Rules.load()

    def test_validation_and_default_mode(self):
        self.assertEqual(MODES, ("hold", "press", "bait"))
        with self.assertRaises(TypeError):
            policy("not_rules", (5, 5))
        for bad_home in (None, (5,), (5, 5, 5), (-1, 5), (5, -0.1), (True, 5), (float("nan"), 1), (float("inf"), 1)):
            with self.assertRaises(ValueError):
                policy(self.rules, bad_home)
        for bad_mode in ("", "rush", "guard", None):
            with self.assertRaises(ValueError):
                policy(self.rules, (5, 5), mode=bad_mode)

        fn = policy(self.rules, (5, 5))
        with self.assertRaises(TypeError):
            fn({"not": "a view"})

        w = World(Grid.plain(24, 24), [Slot(1, team=1), Slot(2, team=2)], rules=self.rules)
        k = w.spawn(1, "knight", (6.5, 6.5))
        with self.assertRaises(TypeError):
            fn(w)
        # Default mode is 'hold': mobile combat unit guards in place.
        self.assertEqual(fn(w.observe(1)), (Order(k, "guard"),))

    def test_stateless_and_independent_homes(self):
        w = World(Grid.plain(40, 24), [Slot(11, team=3), Slot(27, team=9)], rules=self.rules)
        v_left = w.spawn(11, "villager", (14.5, 12.0))
        v_right = w.spawn(27, "villager", (18.5, 12.0))
        p_left = policy(self.rules, (6.0, 12.0), mode="bait")
        p_right = policy(self.rules, (34.0, 12.0), mode="bait")

        v11 = w.observe(11)
        v27 = w.observe(27)
        o11_a = p_left(v11)
        o27_a = p_right(v27)
        o11_b = p_left(v11)
        o27_b = p_right(v27)

        self.assertEqual(o11_a, o11_b)
        self.assertEqual(o27_a, o27_b)
        self.assertEqual(len(o11_a), 1)
        self.assertEqual(len(o27_a), 1)
        self.assertEqual((o11_a[0].actor, o11_a[0].verb), (v_left, "move"))
        self.assertEqual((o27_a[0].actor, o27_a[0].verb), (v_right, "move"))
        # Each seat retreats toward its own independent home, in opposite directions.
        self.assertLess(o11_a[0].point[0], 14.5)
        self.assertGreater(o27_a[0].point[0], 18.5)
        self.assertAlmostEqual(dist((14.5, 12.0), o11_a[0].point), RETREAT_STEP, places=6)
        self.assertAlmostEqual(dist((18.5, 12.0), o27_a[0].point), RETREAT_STEP, places=6)


class ModeBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.rules = Rules.load()

    def test_hold_guards_in_place_without_chasing(self):
        w = World(Grid.plain(32, 24), [Slot(5, team=1), Slot(9, team=2)], rules=self.rules, hz=4, trace=True)
        k = w.spawn(5, "knight", (10.5, 12.0))
        w.spawn(9, "militia", (15.5, 12.0))  # visible (dist 5 <= sight 7), outside melee reach

        hold = policy(self.rules, (6.0, 12.0), mode="hold")
        run(w, {5: hold}, interval=0.5, until=6.0)

        self.assertEqual(_rejected(w), [])
        # Guard issued exactly once; no repeated orders across 12 ticks.
        self.assertEqual(len(_accepted(w, owner=5)), 1)
        self.assertEqual(w.units[k].order, Order(k, "guard"))
        self.assertEqual(w.units[k].pos, (10.5, 12.0))

    def test_press_targets_nearest_and_prioritizes_civilian_protection(self):
        w = World(Grid.plain(36, 24), [Slot(3, team=1), Slot(8, team=2)], rules=self.rules, hz=4, trace=True)
        k = w.spawn(3, "knight", (16.0, 12.0))
        v = w.spawn(3, "villager", (10.0, 12.0))
        # Closer enemy knight not near our villager (dist 3 from k, dist 9 from v).
        e_near = w.spawn(8, "knight", (19.0, 12.0))
        # Slightly farther enemy scout threatening our villager (dist 5 from k, dist 1 from v).
        e_raider = w.spawn(8, "scout", (11.0, 12.0))

        press = policy(self.rules, (8.0, 12.0), mode="press")
        orders = press(w.observe(3))
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].actor, k)
        self.assertEqual(orders[0].verb, "attack")
        self.assertEqual(orders[0].target, w.contact_id(3, e_raider))
        # Villager itself is untouched by 'press'.
        self.assertNotIn(v, {o.actor for o in orders})

        # Without a threatened civilian, 'press' picks the nearest attackable enemy.
        w2 = World(Grid.plain(36, 24), [Slot(3, team=1), Slot(8, team=2)], rules=self.rules, hz=4, trace=True)
        k2 = w2.spawn(3, "knight", (16.0, 12.0))
        e_close = w2.spawn(8, "militia", (19.0, 12.0))
        w2.spawn(8, "scout", (11.0, 12.0))
        orders2 = press(w2.observe(3))
        self.assertEqual(orders2, (Order(k2, "attack", target=w2.contact_id(3, e_close)),))

        # Verify no duplicate attack orders across steps while target stays the same.
        run(w2, {3: press}, interval=0.5, until=2.0)
        self.assertEqual(_rejected(w2), [])
        self.assertEqual(len(_accepted(w2, owner=3)), 1)

    def test_no_enemy_and_already_safe_do_not_wander(self):
        # 1) No visible enemy: press and bait emit nothing and units do not move.
        for mode in ("press", "bait"):
            w = World(Grid.plain(32, 24), [Slot(1, team=1), Slot(2, team=2)], rules=self.rules, hz=4, trace=True)
            v = w.spawn(1, "villager", (15.0, 12.0))
            s = w.spawn(1, "spearman", (12.0, 12.0))
            w.spawn(2, "knight", (30.0, 12.0))  # far in fog
            fn = policy(self.rules, (6.0, 12.0), mode=mode)
            self.assertEqual(fn(w.observe(1)), ())
            run(w, {1: fn}, interval=0.5, until=4.0)
            self.assertEqual(_rejected(w), [])
            self.assertEqual(_accepted(w, owner=1), [])
            self.assertEqual(w.units[v].pos, (15.0, 12.0))
            self.assertEqual(w.units[s].pos, (12.0, 12.0))

        # 2) Bait villager and warship already within SAFE_HOME_RADIUS of home do not run around.
        grid = Grid.plain(36, 30, water_y=16)
        w = World(grid, [Slot(1, team=1), Slot(2, team=2)], rules=self.rules, hz=4, trace=True)
        home_land = (10.0, 10.0)
        v_safe = w.spawn(1, "villager", (11.5, 10.0))  # dist 1.5 <= SAFE_HOME_RADIUS
        w.spawn(2, "knight", (15.0, 10.0))
        bait_land = policy(self.rules, home_land, mode="bait")
        self.assertEqual(bait_land(w.observe(1)), ())
        self.assertLessEqual(dist(w.units[v_safe].pos, home_land), SAFE_HOME_RADIUS)

        w_sea = World(grid, [Slot(1, team=1), Slot(2, team=2)], rules=self.rules, hz=4, trace=True)
        home_sea = (10.0, 22.0)
        g_safe = w_sea.spawn(1, "galley", (11.0, 22.0))  # dist 1.0 <= SAFE_HOME_RADIUS
        w_sea.spawn(2, "galley", (16.0, 22.0))
        bait_sea = policy(self.rules, home_sea, mode="bait")
        sea_orders = bait_sea(w_sea.observe(1))
        self.assertEqual(sea_orders, (Order(g_safe, "guard"),))

    def test_buildings_unrelated_economy_transport_and_fishing_untouched(self):
        grid = Grid.plain(48, 32, water_y=18)
        for mode in MODES:
            w = World(
                grid,
                [Slot(1, team=1, stock=(500, 500, 500, 500), age=2), Slot(2, team=2, age=2)],
                rules=self.rules,
                hz=4,
                trace=True,
            )
            tc = w.spawn(1, "town_center", (8.0, 8.0))
            w.spawn(1, "house", (3.0, 4.0))
            dock = w.spawn(1, "dock", (8.5, 22.5))
            wood = w.resource("wood", (3.5, 8.0), 300, medium="land")
            fish = w.resource("food", (12.5, 22.0), 300, medium="water")
            v_far = w.spawn(1, "villager", (4.5, 8.0))
            fship = w.spawn(1, "fishing_ship", (14.0, 22.0))
            tship = w.spawn(1, "transport", (15.0, 25.0))
            knight = w.spawn(1, "knight", (24.0, 10.0))
            garrisoned = w.spawn(1, "archer", (5.5, 8.0))
            # Enemies right beside the fishing ship, transport, and knight — far from v_far.
            w.spawn(2, "galley", (18.0, 23.0))
            w.spawn(2, "militia", (28.0, 10.0))

            # Give existing economy/production/transport work before activating opposition policy.
            w.issue(
                {
                    1: [
                        Order(tc, "train", item="villager"),
                        Order(dock, "train", item="galley"),
                        Order(v_far, "gather", target=w.resource_handle(1, wood)),
                        Order(fship, "gather", target=w.resource_handle(1, fish)),
                        Order(tship, "move", point=(16.0, 26.0)),
                        Order(garrisoned, "board", target=tc),
                    ]
                }
            )
            w.advance(until=1.0)
            self.assertEqual(w.units[garrisoned].inside, tc)
            self.assertEqual(_rejected(w), [])
            protected = {tc, dock, v_far, fship, tship, garrisoned}
            before_orders = {uid: w.units[uid].order for uid in protected}

            fn = policy(self.rules, (8.0, 10.0), mode=mode)
            issued = fn(w.observe(1))
            self.assertFalse({o.actor for o in issued} & protected, f"mode={mode} touched protected actor")
            # Run a real short skirmish step and ensure production & economic work keep progressing.
            run(w, {1: fn}, interval=0.5, until=5.0)
            self.assertEqual(_rejected(w), [])
            self.assertEqual(len(w.units[tc].queue), 1)
            self.assertEqual(len(w.units[dock].queue), 1)
            self.assertEqual(w.units[v_far].order, before_orders[v_far])
            self.assertEqual(w.units[fship].order, before_orders[fship])
            # Also confirm knight actually got controlled in every mode.
            self.assertIn(knight, {e["actor"] for e in _accepted(w, owner=1)})

    def test_press_protects_water_civilians_and_custom_melee_water_can_target(self):
        grid = Grid.plain(40, 28, water_y=12)
        w = World(grid, [Slot(1, team=1, age=2), Slot(2, team=2, age=2)], rules=self.rules, hz=4, trace=True)
        own_g = w.spawn(1, "galley", (16.0, 20.0))
        fship = w.spawn(1, "fishing_ship", (10.0, 20.0))
        # Closer non-threatening enemy fishing ship vs slightly farther enemy galley threatening our fishing ship.
        w.spawn(2, "fishing_ship", (19.0, 20.0))
        e_raider = w.spawn(2, "galley", (12.0, 20.0))
        press = policy(self.rules, (8.0, 20.0), mode="press")
        orders = press(w.observe(1))
        self.assertEqual(orders, (Order(own_g, "attack", target=w.contact_id(1, e_raider)),))
        self.assertNotIn(fship, {o.actor for o in orders})

        # Custom rules with a melee water unit (reach < 1): cannot target land mobile unit.
        raw = self.rules.export()
        raw["types"]["ram_boat"] = {
            "hp": 90,
            "speed": 1.2,
            "sight": 8,
            "medium": "water",
            "group": "ship",
            "attack": 6,
            "reach": 0.5,
        }
        custom = Rules.from_dict(raw)
        self.assertFalse(can_target(custom.types["ram_boat"], custom.types["militia"]))
        w_custom = World(grid, [Slot(1, team=1), Slot(2, team=2)], rules=custom, hz=4, trace=True)
        w_custom.spawn(1, "ram_boat", (14.0, 14.0))
        w_custom.spawn(2, "militia", (14.0, 10.5))
        self.assertEqual(policy(custom, (8.0, 18.0), mode="press")(w_custom.observe(1)), ())
        run(w_custom, {1: policy(custom, (8.0, 18.0), mode="press")}, interval=0.5, until=2.0)
        self.assertEqual(_rejected(w_custom), [])

    def test_duplicate_orders_suppressed_across_modes_and_systems_view(self):
        # Verify immediate re-query after applying orders emits () in hold, press, and bait,
        # and verify SystemsView + tech profile compatibility.
        for mode in MODES:
            w = World(
                Grid.plain(40, 24),
                [Slot(1, team=1, age=2, techs=("fletching",)), Slot(2, team=2, age=2)],
                rules=self.rules,
                hz=4,
                trace=True,
                systems={"relations": {}},
            )
            w.spawn(1, "archer", (11.0, 12.0))
            w.spawn(1, "spearman", (12.0, 12.0))
            w.spawn(1, "villager", (16.5, 12.0))
            w.spawn(2, "militia", (20.0, 12.0))
            fn = policy(self.rules, (8.0, 12.0), mode=mode)
            first = fn(w.observe(1))
            self.assertTrue(first, f"expected initial orders for mode={mode}")
            self.assertEqual(len(first), len({o.actor for o in first}))
            receipts = w.issue({1: first})
            self.assertTrue(all(reason == "" for _, _, reason in receipts))
            # Immediately re-querying after orders are installed must emit no duplicates.
            self.assertEqual(fn(w.observe(1)), (), f"duplicate orders emitted in mode={mode}")
            self.assertEqual(_rejected(w), [])


class AlliesReachabilityAndFogTests(unittest.TestCase):
    def setUp(self):
        self.rules = Rules.load()

    def test_two_teams_with_allies_arbitrary_slot_ids(self):
        # Asymmetric 2v1 with non-contiguous seat IDs: slots 7 & 19 share team 4; slot 31 is team 8.
        slots = [Slot(7, team=4), Slot(19, team=4), Slot(31, team=8)]
        w = World(Grid.plain(44, 24), slots, rules=self.rules, hz=4, trace=True)
        k7 = w.spawn(7, "knight", (12.0, 12.0))
        v7 = w.spawn(7, "villager", (15.0, 12.0))
        ally19 = w.spawn(19, "knight", (16.5, 12.0))  # right next to seat 7's villager
        enemy31 = w.spawn(31, "knight", (36.0, 12.0))  # hidden in fog initially

        for mode in ("press", "bait"):
            fn = policy(self.rules, (6.0, 12.0), mode=mode)
            # Only ally is visible: must neither attack ally nor retreat from ally.
            self.assertEqual(fn(w.observe(7)), (), f"mode={mode} reacted to ally")

        # Now bring enemy into sight (still farther than ally).
        w2 = World(Grid.plain(44, 24), slots, rules=self.rules, hz=4, trace=True)
        k7_b = w2.spawn(7, "knight", (12.0, 12.0))
        w2.spawn(19, "knight", (13.5, 12.0))  # closer ally
        e31_b = w2.spawn(31, "militia", (17.0, 12.0))  # farther enemy
        press7 = policy(self.rules, (6.0, 12.0), mode="press")
        orders = press7(w2.observe(7))
        self.assertEqual(orders, (Order(k7_b, "attack", target=w2.contact_id(7, e31_b)),))
        # Step real 2v1 skirmish with independent policies for all three seats.
        run(
            w2,
            {
                7: press7,
                19: policy(self.rules, (10.0, 8.0), mode="hold"),
                31: policy(self.rules, (30.0, 12.0), mode="press"),
            },
            interval=0.5,
            until=5.0,
        )
        self.assertEqual(_rejected(w2), [])
        self.assertEqual(w2.losses[19, "knight"], 0)
        self.assertNotEqual(ally19, enemy31)
        self.assertNotEqual(k7, v7)

    def test_land_sea_unreachability_reuses_can_target_without_rejections(self):
        grid = Grid.plain(36, 30, water_y=16)
        w = World(grid, [Slot(2, team=1, age=2), Slot(6, team=2, age=2)], rules=self.rules, hz=4, trace=True)
        knight = w.spawn(2, "knight", (14.0, 14.0))
        spear = w.spawn(2, "spearman", (15.0, 14.0))
        archer = w.spawn(2, "archer", (16.0, 14.0))
        galley_own = w.spawn(2, "galley", (12.0, 18.0))
        enemy_galley = w.spawn(6, "galley", (16.0, 18.0))
        enemy_fship = w.spawn(6, "fishing_ship", (14.0, 17.5))

        self.assertFalse(can_target(self.rules.types["knight"], self.rules.types["galley"]))
        self.assertFalse(can_target(self.rules.types["spearman"], self.rules.types["fishing_ship"]))
        self.assertTrue(can_target(self.rules.types["archer"], self.rules.types["galley"]))
        self.assertTrue(can_target(self.rules.types["galley"], self.rules.types["galley"]))

        for mode in MODES:
            w_copy = w.fork()
            fn = policy(self.rules, (8.0, 12.0), mode=mode)
            orders = fn(w_copy.observe(2))
            by_actor = {o.actor: o for o in orders}
            # Melee land troops must never receive an attack order against water ships.
            for melee in (knight, spear):
                if melee in by_actor:
                    self.assertNotEqual(by_actor[melee].verb, "attack")
            if mode == "press":
                self.assertEqual(by_actor[archer].verb, "attack")
                self.assertEqual(by_actor[galley_own].verb, "attack")
                self.assertIn(by_actor[archer].target, (w_copy.contact_id(2, enemy_galley), w_copy.contact_id(2, enemy_fship)))
            run(w_copy, {2: fn}, interval=0.5, until=4.0)
            self.assertEqual(_rejected(w_copy), [])

    def test_invisible_and_memory_only_targets_are_never_used(self):
        # 1) Moving hidden enemies in fog must not change decisions.
        for mode in MODES:
            outs = []
            for hidden_x in (28.0, 34.0, 38.0):
                w = World(Grid.plain(44, 24), [Slot(1, team=1), Slot(2, team=2)], rules=self.rules)
                w.spawn(1, "knight", (8.0, 12.0))
                w.spawn(1, "villager", (12.0, 12.0))
                w.spawn(2, "knight", (hidden_x, 12.0))
                outs.append(policy(self.rules, (6.0, 12.0), mode=mode)(w.observe(1)))
            self.assertEqual(outs[0], outs[1])
            self.assertEqual(outs[1], outs[2])

        # 2) Enemy seen once and then left behind in view.memory (out of view.visible).
        w = World(Grid.plain(44, 24), [Slot(1, team=1), Slot(2, team=2)], rules=self.rules, hz=4, trace=True)
        k = w.spawn(1, "knight", (12.0, 12.0))
        w.spawn(2, "militia", (17.5, 12.0))
        self.assertEqual(len(w.observe(1).visible), 1)
        # Our knight withdraws out of sight so the enemy stays in view.memory only.
        w.advance({1: [Order(k, "move", point=(4.0, 12.0))]}, until=7.0)
        view = w.observe(1)
        self.assertEqual(view.visible, ())
        self.assertEqual(len(view.memory), 1)
        self.assertEqual(policy(self.rules, (4.0, 12.0), mode="press")(view), ())
        self.assertEqual(policy(self.rules, (4.0, 12.0), mode="bait")(view), ())
        self.assertEqual(policy(self.rules, (4.0, 12.0), mode="hold")(view), (Order(k, "guard"),))
        self.assertEqual(_rejected(w), [])


class BaitFollowupAndSkirmishTests(unittest.TestCase):
    def setUp(self):
        self.rules = Rules.load()

    def test_land_bait_retreat_and_escort_pounce_when_enemy_follows(self):
        # Forward villager lures an enemy knight toward home; spearman waits in guard, then pounces.
        w = World(Grid.plain(40, 24), [Slot(1, team=1, age=2), Slot(2, team=2, age=3)], rules=self.rules, hz=4, trace=True)
        home = (8.0, 12.0)
        escort = w.spawn(1, "spearman", (10.5, 12.0))
        villager = w.spawn(1, "villager", (16.5, 12.0))
        raider = w.spawn(2, "knight", (20.5, 12.0))

        bait = policy(self.rules, home, mode="bait")
        press = policy(self.rules, (30.0, 12.0), mode="press")

        # Tick 0: villager short-retreats toward home; escort waits in guard (enemy is 10 tiles away).
        o0 = {o.actor: o for o in bait(w.observe(1))}
        self.assertEqual(o0[villager].verb, "move")
        self.assertAlmostEqual(dist((16.5, 12.0), o0[villager].point), RETREAT_STEP, places=6)
        self.assertLess(o0[villager].point[0], 16.5)
        self.assertEqual(o0[escort], Order(escort, "guard"))

        # Step real skirmish: raider presses after villager, pulling into escort pounce range.
        escort_attacked = False
        villager_moves = 0
        for step_idx in range(1, 33):
            v1 = w.observe(1)
            v2 = w.observe(2)
            a1 = bait(v1)
            a2 = press(v2)
            # No duplicate actor entries inside any decision.
            self.assertEqual(len(a1), len({o.actor for o in a1}))
            for o in a1:
                if o.actor == escort and o.verb == "attack":
                    escort_attacked = True
                if o.actor == villager and o.verb == "move":
                    villager_moves += 1
            w.advance({1: a1, 2: a2}, until=step_idx * 0.5)
            if w.outcome is not None:
                break

        self.assertEqual(_rejected(w), [])
        self.assertTrue(escort_attacked, "melee escort should pounce once enemy follows bait")
        # Short retreat must not spam a new move order every single step.
        self.assertLessEqual(villager_moves, 3)
        # Escort actually landed damage on the chasing knight.
        damage_to_raider = sum(
            e["damage"] for e in w.events if e["event"] == "damage" and e["target"] == raider
        )
        self.assertGreater(damage_to_raider, 0)
        # Villager moved closer to home (or survived safely near home).
        if villager in w.units:
            self.assertLess(dist(w.units[villager].pos, home), dist((16.5, 12.0), home))

    def test_land_bait_negative_enemy_does_not_follow(self):
        # Enemy holds position instead of chasing: villager finishes one short step and stops; escort never charges.
        w = World(Grid.plain(40, 24), [Slot(1, team=1, age=2), Slot(2, team=2, age=3)], rules=self.rules, hz=4, trace=True)
        home = (8.0, 12.0)
        escort = w.spawn(1, "spearman", (10.5, 12.0))
        villager = w.spawn(1, "villager", (16.5, 12.0))
        w.spawn(2, "knight", (20.5, 12.0))

        bait = policy(self.rules, home, mode="bait")
        hold = policy(self.rules, (30.0, 12.0), mode="hold")
        run(w, {1: bait, 2: hold}, interval=0.5, until=10.0)

        self.assertEqual(_rejected(w), [])
        # Villager stopped after a single ~3.5-tile step (around x=13.0), did not run all the way to x=8.0.
        self.assertAlmostEqual(w.units[villager].pos[0], 13.0, delta=0.35)
        self.assertEqual(w.units[escort].pos, (10.5, 12.0))
        self.assertEqual(w.units[escort].order, Order(escort, "guard"))

    def test_naval_bait_only_closest_warship_retreats_and_cover_holds(self):
        grid = Grid.plain(44, 24, water_y=0)
        w = World(grid, [Slot(4, team=1, age=2), Slot(9, team=2, age=2)], rules=self.rules, hz=4, trace=True)
        home = (8.0, 12.0)
        ship_back = w.spawn(4, "galley", (14.0, 12.0))
        ship_front = w.spawn(4, "galley", (20.0, 12.0))
        fship = w.spawn(4, "fishing_ship", (21.0, 14.0))
        tship = w.spawn(4, "transport", (21.0, 10.0))
        w.spawn(9, "galley", (26.0, 12.0))

        bait = policy(self.rules, home, mode="bait")
        o0 = {o.actor: o for o in bait(w.observe(4))}
        self.assertEqual(set(o0), {ship_front, ship_back})
        self.assertEqual(o0[ship_front].verb, "move")
        self.assertLess(o0[ship_front].point[0], 20.0)
        self.assertAlmostEqual(dist((20.0, 12.0), o0[ship_front].point), RETREAT_STEP, places=6)
        self.assertEqual(o0[ship_back], Order(ship_back, "guard"))
        self.assertNotIn(fship, o0)
        self.assertNotIn(tship, o0)

        # Step skirmish against pressing enemy galley: zero rejections, back ship stays anchored in guard.
        run(
            w,
            {4: bait, 9: policy(self.rules, (36.0, 12.0), mode="press")},
            interval=0.5,
            until=8.0,
        )
        self.assertEqual(_rejected(w), [])
        self.assertEqual(w.units[ship_back].pos, (14.0, 12.0))
        self.assertEqual(w.units[fship].pos, (21.0, 14.0))
        self.assertEqual(w.units[tship].pos, (21.0, 10.0))

    def test_multi_seed_and_mirror_skirmishes_have_zero_rejections(self):
        width = 40
        for seed in (0, 3, 7, 13):
            summaries = []
            for mirror in (False, True):
                def mx(x):
                    return width - x if mirror else x

                w = World(
                    Grid.plain(width, 24),
                    [
                        Slot(1, team=1, age=2, facing=-1 if mirror else 1),
                        Slot(2, team=2, age=3, facing=1 if mirror else -1),
                    ],
                    seed=seed,
                    rules=self.rules,
                    hz=4,
                    trace=True,
                )
                w.spawn(1, "spearman", (mx(11.0), 12.0))
                w.spawn(1, "archer", (mx(10.0), 10.0))
                w.spawn(1, "villager", (mx(16.5), 12.0))
                w.spawn(2, "knight", (mx(20.5), 12.0))
                w.spawn(2, "archer", (mx(21.5), 14.0))

                rep = run(
                    w,
                    {
                        1: policy(self.rules, (mx(8.0), 12.0), mode="bait"),
                        2: policy(self.rules, (mx(30.0), 12.0), mode="press"),
                    },
                    interval=0.5,
                    until=12.0,
                )
                self.assertEqual(_rejected(w), [])
                summaries.append((rep["players"]["1"]["lost"], rep["players"]["2"]["lost"]))
            self.assertEqual(summaries[0], summaries[1], f"mirror mismatch for seed={seed}")

    def test_allied_2v1_multi_seed_mirror_skirmish_and_zero_friendly_fire(self):
        width = 44
        for seed in (1, 5, 11):
            summaries = []
            for mirror in (False, True):
                def mx(x):
                    return width - x if mirror else x

                w = World(
                    Grid.plain(width, 24),
                    [
                        Slot(10, team=2, age=2, facing=-1 if mirror else 1),
                        Slot(20, team=2, age=2, facing=-1 if mirror else 1),
                        Slot(30, team=5, age=3, facing=1 if mirror else -1),
                    ],
                    seed=seed,
                    rules=self.rules,
                    hz=4,
                    trace=True,
                )
                owners = {
                    w.spawn(10, "villager", (mx(17.0), 12.0)): 10,
                    w.spawn(10, "spearman", (mx(11.5), 12.0)): 10,
                    w.spawn(20, "archer", (mx(11.0), 10.0)): 20,
                    w.spawn(30, "knight", (mx(21.0), 12.0)): 30,
                    w.spawn(30, "militia", (mx(21.5), 14.0)): 30,
                }

                rep = run(
                    w,
                    {
                        10: policy(self.rules, (mx(8.0), 12.0), mode="bait"),
                        20: policy(self.rules, (mx(8.0), 9.0), mode="hold"),
                        30: policy(self.rules, (mx(34.0), 12.0), mode="press"),
                    },
                    interval=0.5,
                    until=10.0,
                )
                self.assertEqual(_rejected(w), [])
                # No friendly fire between allies 10 and 20.
                for ev in w.events:
                    if ev["event"] == "damage":
                        self.assertFalse({owners[ev["actor"]], owners[ev["target"]]} == {10, 20})
                summaries.append(
                    (rep["players"]["10"]["lost"], rep["players"]["20"]["lost"], rep["players"]["30"]["lost"])
                )
            self.assertEqual(summaries[0], summaries[1], f"allied mirror mismatch for seed={seed}")


if __name__ == "__main__":
    unittest.main()
