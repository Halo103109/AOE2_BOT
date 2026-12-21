"""Offline unit and integration tests for tools.sim_siege_orders."""
from __future__ import annotations

import ast
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import unittest

from sim import Order, Rules, Slot, World
from sim.map import Grid
from sim.match import Match, openings as load_openings, setup as setup_match
from sim.run import run as run_sim
from sim.settlement import Governor
from tools import sim_siege_orders as sso

ROOT = Path(__file__).resolve().parents[1]
STANDARD_RULES_PATH = ROOT / "sim" / "standard.json"


class SiegeOrderModifierContractTests(unittest.TestCase):
    def test_constructor_validates_public_rules_and_terrain(self):
        rules = Rules.load()
        grid = Grid.plain(20, 20)
        mod_from_grid = sso.SiegeOrderModifier(rules, grid)
        mod_from_rows = sso.SiegeOrderModifier(rules, grid.rows)
        self.assertEqual(mod_from_grid.terrain.rows, mod_from_rows.terrain.rows)

        with self.assertRaises(TypeError):
            sso.SiegeOrderModifier("not-rules", grid)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sso.SiegeOrderModifier(rules, "....")
        with self.assertRaises(ValueError):
            sso.SiegeOrderModifier(rules, [])

    def test_modifier_ast_does_not_reference_world_or_private_referee_state(self):
        src = (ROOT / "tools" / "sim_siege_orders.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls_node = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SiegeOrderModifier"
        )
        forbidden_names = {"World", "world", "_world"}
        forbidden_attrs = {"units", "players", "events", "contact_id", "resource_handle"}
        for node in ast.walk(cls_node):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden_names)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden_attrs)

    def test_preserves_non_ram_orders_and_prevents_duplicate_ram_orders(self):
        rules = Rules.load(STANDARD_RULES_PATH)
        grid = Grid.plain(34, 24, water_y=20)
        w = World(
            grid,
            [Slot(2, team=1, age=3, stock=(400, 400, 400, 100)), Slot(7, team=2, age=3)],
            seed=5,
            rules=rules,
        )
        tc = w.spawn(2, "town_center", (6, 10))
        w.spawn(2, "house", (2, 16))
        ws = w.spawn(2, "workshop", (11.5, 10.5))
        vill = w.spawn(2, "villager", (8.5, 10.5))
        kn = w.spawn(2, "knight", (13.5, 10.5))
        mang = w.spawn(2, "mangonel", (13.5, 12.5))
        ram1 = w.spawn(2, "ram", (14.5, 10.5))
        ram2 = w.spawn(2, "ram", (14.5, 13.5))
        tr = w.spawn(2, "transport", (14.5, 21.5))
        w.resource("wood", (2.5, 10.5), 300)
        w.spawn(7, "barracks", (18.5, 10.5))
        # Queue a ram in workshop (unfielded) to ensure queued rams are never addressed.
        w.issue({2: [Order(ws, "train", item="ram")]})

        view = w.observe(2)
        node_handle = view.resources[0][0]
        enemy_handle = view.visible[0].id
        incoming = [
            Order(tc, "train", item="villager"),
            Order(vill, "gather", node_handle),
            Order(kn, "attack", enemy_handle),
            Order(mang, "attack", enemy_handle),
            # Adversarial duplicate orders for ram1:
            Order(ram1, "move", point=(20.0, 10.5)),
            Order(ram1, "attack", enemy_handle),
            # Non-combat board order for ram2 must be preserved untouched:
            Order(ram2, "board", tr),
        ]
        incoming_copy = list(incoming)
        mod = sso.SiegeOrderModifier(rules, grid)
        out = mod.apply(view, incoming)

        # Input list was not mutated.
        self.assertEqual(incoming, incoming_copy)
        self.assertIsInstance(out, tuple)

        # All non-managed orders (including mangonel and ram2's board order) preserved verbatim in order.
        preserved = [o for o in out if o.actor != ram1]
        expected_preserved = [
            Order(tc, "train", item="villager"),
            Order(vill, "gather", node_handle),
            Order(kn, "attack", enemy_handle),
            Order(mang, "attack", enemy_handle),
            Order(ram2, "board", tr),
        ]
        self.assertEqual(preserved, expected_preserved)

        # ram1 appears at most once, with an allowed verb, and targets only own actors.
        ram1_orders = [o for o in out if o.actor == ram1]
        self.assertEqual(len(ram1_orders), 1)
        self.assertIn(ram1_orders[0].verb, ("move", "attack", "guard", "idle"))
        own_ids = {u.id for u in view.own}
        self.assertTrue(all(o.actor in own_ids for o in out))

        # World accepts the entire output with zero conflicts.
        receipts = w.issue({2: out})
        self.assertTrue(all(reason == "" for _, _, reason in receipts), receipts)

    def test_preserves_real_governor_non_ram_orders_verbatim(self):
        rules = Rules.load()
        grid = Grid.plain(36, 24)
        w = World(
            grid,
            [Slot(1, team=1, age=3, stock=(300, 400, 200, 100)), Slot(2, team=2, age=3)],
            seed=7,
        )
        w.spawn(1, "town_center", (6, 12))
        w.spawn(1, "villager", (2.5, 12.5))
        w.spawn(1, "knight", (11.5, 12.5))
        ram = w.spawn(1, "ram", (10.5, 12.5))
        w.resource("wood", (2.5, 9.5), 400)
        w.spawn(2, "villager", (15.5, 12.5))
        w.spawn(2, "barracks", (16.5, 14.5))

        gov = sso._make_governor(grid.rows, rules, (6, 12), [(28, 12)], wave=1)
        view = w.observe(1)
        base_orders = gov(view)
        self.assertTrue(any(o.actor != ram for o in base_orders))

        mod = sso.SiegeOrderModifier(rules, grid)
        mod_orders = mod.apply(view, base_orders)
        self.assertEqual([o for o in mod_orders if o.actor != ram], [o for o in base_orders if o.actor != ram])
        ram_orders = [o for o in mod_orders if o.actor == ram]
        self.assertLessEqual(len(ram_orders), 1)
        receipts = w.issue({1: mod_orders})
        self.assertTrue(all(reason == "" for _, _, reason in receipts), receipts)

    def test_ignores_embarked_and_boarding_rams(self):
        rules = Rules.load()
        grid = Grid.plain(26, 20, water_y=14)
        w = World(grid, [Slot(1, team=1, age=3), Slot(2, team=2, age=3)], seed=3)
        tr = w.spawn(1, "transport", (10.5, 14.5))
        ram_boarding = w.spawn(1, "ram", (10.5, 13.5))
        w.spawn(2, "barracks", (14.5, 11.5))
        w.issue({1: [Order(ram_boarding, "board", tr)]})

        mod = sso.SiegeOrderModifier(rules, grid)
        # While boarding (verb == 'board'), modifier must not hijack it.
        view_boarding = w.observe(1)
        self.assertEqual(mod.apply(view_boarding, ()), ())

        # Step until ram is embarked (inside transport).
        w.advance(until=5.0)
        view_inside = w.observe(1)
        ram_own = next(u for u in view_inside.own if u.id == ram_boarding)
        self.assertEqual(ram_own.inside, tr)
        self.assertEqual(mod.apply(view_inside, ()), ())

    def test_supports_custom_melee_siege_name_from_public_rules(self):
        data = Rules.load().export()
        data["label"] = "custom-battering-v1"
        data["types"]["heavy_battering"] = dict(data["types"]["ram"], hp=220)
        custom_rules = Rules.from_dict(data)
        grid = Grid.plain(30, 20)
        w = World(grid, [Slot(1, team=1, age=3), Slot(2, team=2, age=3)], seed=1, rules=custom_rules)
        siege_id = w.spawn(1, "heavy_battering", (10.5, 10.5))
        w.spawn(2, "villager", (13.5, 10.5))
        w.spawn(2, "barracks", (15.5, 10.5))

        view = w.observe(1)
        vil_h = next(c.id for c in view.visible if c.kind == "villager")
        bar_h = next(c.id for c in view.visible if c.kind == "barracks")
        mod = sso.SiegeOrderModifier(custom_rules, grid)
        out = mod.apply(view, [Order(siege_id, "attack", vil_h)])
        self.assertEqual(out, (Order(siege_id, "attack", bar_h),))

    def test_hidden_targets_do_not_influence_orders(self):
        rules = Rules.load()
        grid = Grid.plain(48, 24)
        w1 = World(grid, [Slot(2, team=1, age=3), Slot(7, team=2, age=3)], seed=9, limit_s=12.0)
        w2 = World(grid, [Slot(2, team=1, age=3), Slot(7, team=2, age=3)], seed=9, limit_s=12.0)
        for w in (w1, w2):
            w.spawn(2, "town_center", (6, 12))
            w.spawn(2, "ram", (11.5, 12.5))
            w.spawn(7, "town_center", (40, 12))
        # Extra hidden enemies in fog far outside sight in w2 only:
        w2.spawn(7, "barracks", (30.5, 12.5))
        w2.spawn(7, "knight", (29.5, 10.5))
        w2.spawn(7, "villager", (28.5, 14.5))

        gov1 = sso._make_governor(grid.rows, rules, (6, 12), [(40, 12)], wave=1)
        gov2 = deepcopy(gov1)
        mod1 = sso.SiegeOrderModifier(rules, grid)
        mod2 = sso.SiegeOrderModifier(rules, grid)
        v1, v2 = w1.observe(2), w2.observe(2)
        self.assertEqual(v1, v2)
        o1 = mod1.apply(v1, gov1(v1))
        o2 = mod2.apply(v2, gov2(v2))
        self.assertEqual(o1, o2)

        # Also run 10 seconds via sim.run: ram state stays identical while enemies remain hidden.
        run_sim(w1, {2: sso.SiegeController(gov1, mod1), 7: sso._static_defender()}, interval=0.5, until=10.0)
        run_sim(w2, {2: sso.SiegeController(gov2, mod2), 7: sso._static_defender()}, interval=0.5, until=10.0)
        r1 = next(u for u in w1.units.values() if u.owner == 2 and u.kind == "ram")
        r2 = next(u for u in w2.units.values() if u.owner == 2 and u.kind == "ram")
        self.assertEqual(r1.pos, r2.pos)
        self.assertEqual(r1.order, r2.order)

    def test_deepcopy_compatibility_matches_original_run(self):
        rules = Rules.load()
        grid = Grid.plain(36, 20)
        w = World(grid, [Slot(2, team=1, age=3), Slot(7, team=2, age=3)], seed=13, limit_s=20.0)
        w.spawn(2, "town_center", (6, 10))
        w.spawn(2, "ram", (12.5, 10.5))
        w.spawn(7, "barracks", (17.5, 10.5))
        gov = sso._make_governor(grid.rows, rules, (6, 10), [(17.5, 10.5)], wave=1)
        ctrls = {2: sso.wrap_governor(gov), 7: sso._static_defender()}

        w_copy, ctrls_copy = deepcopy((w, ctrls))
        run_sim(w, ctrls, interval=0.5)
        run_sim(w_copy, ctrls_copy, interval=0.5)
        self.assertEqual(w.checksum(), w_copy.checksum())


class SiegeTacticalBehaviorTests(unittest.TestCase):
    def test_no_enemy_contrast_stops_lone_blind_march(self):
        row = sso.run_contrast_case("no_enemy", seed=17)
        b, m = row["baseline"], row["modified"]
        self.assertGreater(b["ram_distance"], 8.0)
        self.assertEqual(m["ram_distance"], 0.0)
        self.assertGreater(m["ram_wait_s"], b["ram_wait_s"])
        self.assertEqual(m["rejected_ram_orders"], 0)
        self.assertEqual(m["conflicts"], 0)

    def test_decoy_mobile_contrast_ignores_villager_lure(self):
        row = sso.run_contrast_case("decoy_mobile", seed=17)
        b, m = row["baseline"], row["modified"]
        self.assertGreater(b["ram_hp_lost"], 0.0)
        self.assertEqual(m["ram_hp_lost"], 0.0)
        self.assertLess(m["ram_distance"], b["ram_distance"])
        self.assertEqual(m["mobile_damage"], 0.0)
        self.assertEqual(m["rejected_ram_orders"], 0)

    def test_market_vs_military_prefers_military_production(self):
        row = sso.run_contrast_case("market_vs_military", seed=17)
        b, m = row["baseline"], row["modified"]
        self.assertEqual(b["military_damage"], 0.0)
        self.assertGreater(b["market_damage"], 0.0)
        self.assertGreater(m["military_damage"], 0.0)
        self.assertEqual(m["market_damage"], 0.0)
        self.assertEqual(m["rejected_ram_orders"], 0)

    def test_wall_breach_smashes_sealing_wall_then_barracks(self):
        row = sso.run_contrast_case("wall_breach", seed=17)
        b, m = row["baseline"], row["modified"]
        self.assertEqual(b["building_damage"], 0.0)
        self.assertGreater(b["blocked_events"], 0)
        self.assertGreaterEqual(m["wall_damage"], 900.0)
        self.assertGreater(m["military_damage"], 0.0)
        self.assertEqual(m["rejected_ram_orders"], 0)

    def test_terrain_blocked_immediately_switches_to_reachable_building(self):
        row = sso.run_contrast_case("terrain_blocked", seed=17)
        b, m = row["baseline"], row["modified"]
        self.assertEqual(b["building_damage"], 0.0)
        self.assertGreater(m["building_damage"], 500.0)
        self.assertEqual(m["blocked_events"], 0)
        self.assertEqual(m["rejected_ram_orders"], 0)

    def test_unescorted_tc_risk_exits_remembered_fire_and_survives(self):
        row = sso.run_contrast_case("unescorted_tc_risk", seed=17)
        b, m = row["baseline"], row["modified"]
        self.assertEqual(b["ram_survived"], 0)
        self.assertEqual(b["ram_hp_lost"], 175.0)
        self.assertEqual(m["ram_survived"], 1)
        self.assertLess(m["ram_hp_lost"], 30.0)
        self.assertGreater(m["ram_wait_s"], b["ram_wait_s"])

    def test_escorted_ram_engages_town_center(self):
        rules = Rules.load()
        grid = Grid.plain(36, 22)
        w = World(grid, [Slot(2, team=1, age=3), Slot(7, team=2, age=3)], seed=17, limit_s=40.0)
        w.spawn(2, "town_center", (6, 11))
        ram = w.spawn(2, "ram", (15.5, 11.5))
        w.spawn(2, "knight", (16.5, 9.5))
        w.spawn(2, "knight", (16.5, 13.5))
        w.spawn(7, "town_center", (22, 11), garrison=6)
        gov = sso._make_governor(grid.rows, rules, (6, 11), [(22, 11)], wave=1)
        metrics = sso._measure_run(
            w,
            {2: sso.wrap_governor(gov), 7: sso._static_defender()},
            subject_slot=2,
            ram_ids=(ram,),
            interval=0.5,
        )
        self.assertGreater(metrics["tc_damage"], 500.0)
        self.assertEqual(metrics["rejected_ram_orders"], 0)

    def test_escort_followup_moves_straggler_ram_and_deals_damage(self):
        row = sso.run_contrast_case("escort_followup", seed=17)
        b, m = row["baseline"], row["modified"]
        self.assertLess(m["ram_wait_s"], b["ram_wait_s"])
        self.assertGreater(m["building_damage"], b["building_damage"])
        self.assertEqual(m["rejected_ram_orders"], 0)

    def test_asymmetric_2v1_uses_allied_escorts_and_never_attacks_allies(self):
        row = sso.run_contrast_case("asymmetric_2v1", seed=17, slots=(3, 8, 14))
        b, m = row["baseline"], row["modified"]
        self.assertLess(m["ram_wait_s"], b["ram_wait_s"])
        self.assertGreater(m["military_damage"], b["military_damage"])
        self.assertEqual(m["ram_survived"], 1)
        self.assertEqual(m["rejected_ram_orders"], 0)

        # Direct ally-safety check: only allied buildings visible -> ram must not attack them.
        rules = Rules.load()
        grid = Grid.plain(26, 20)
        w = World(grid, [Slot(3, team=1, age=3), Slot(8, team=1, age=3), Slot(14, team=2, age=3)], seed=1)
        ram = w.spawn(3, "ram", (10.5, 10.5))
        w.spawn(8, "barracks", (14.5, 10.5))
        w.spawn(14, "town_center", (23, 10))
        view = w.observe(3)
        mod = sso.SiegeOrderModifier(rules, grid)
        out = mod.apply(view, [])
        self.assertFalse(any(o.verb == "attack" for o in out))
        self.assertEqual(mod.last_reasons.get(ram), "standby_no_target")

    def test_target_vanished_clean_transition_and_congestion_flank(self):
        row = sso.run_contrast_case("target_vanished", seed=17)
        b, m = row["baseline"], row["modified"]
        self.assertEqual(b["military_damage"], 0.0)
        self.assertGreater(m["military_damage"], 0.0)
        self.assertEqual(m["rejected_ram_orders"], 0)

    def test_runtime_stall_reroutes_on_blocking_forest_and_not_during_reload(self):
        rules = Rules.load()
        grid = Grid.plain(24, 16)
        # Dynamic blocking forest seals x=12 across the corridor (not in static Grid.rows!).
        w = World(grid, [Slot(1, team=1, age=3), Slot(2, team=2, age=3)], seed=11, limit_s=40.0)
        ram = w.spawn(1, "ram", (10.5, 8.5))
        for fy in range(1, 15):
            w.resource("wood", (12.5, fy + 0.5), 200, blocks=True)
        w.spawn(2, "barracks", (15.5, 8.5))  # blocked only by dynamic forest
        w.spawn(2, "market", (7.0, 12.0))    # reachable on ram's side
        gov = sso._make_governor(grid.rows, rules, (4.5, 8.5), [(15.5, 8.5)], wave=1)
        metrics = sso._measure_run(
            w,
            {1: sso.wrap_governor(gov), 2: sso._static_defender()},
            subject_slot=1,
            ram_ids=(ram,),
            interval=0.5,
        )
        # Stall detector kicks in and reroutes ram to hit the reachable market.
        self.assertGreater(metrics["market_damage"], 200.0)
        self.assertEqual(metrics["rejected_ram_orders"], 0)

        # Verify legal 5-second reload in melee reach does NOT trigger false stall.
        w_reload = World(grid, [Slot(1, team=1, age=3), Slot(2, team=2, age=3)], seed=11, limit_s=18.0)
        ram2 = w_reload.spawn(1, "ram", (11.5, 8.5))
        b_id = w_reload.spawn(2, "barracks", (13.5, 8.5))
        w_reload.spawn(2, "market", (7.0, 12.0))
        gov2 = sso._make_governor(grid.rows, rules, (4.5, 8.5), [(13.5, 8.5)], wave=1)
        ctrl2 = sso.wrap_governor(gov2)
        m2 = sso._measure_run(
            w_reload,
            {1: ctrl2, 2: sso._static_defender()},
            subject_slot=1,
            ram_ids=(ram2,),
            interval=0.5,
        )
        self.assertGreaterEqual(m2["military_damage"], 381.0)
        self.assertEqual(m2["market_damage"], 0.0)
        self.assertNotIn(w_reload.contact_id(1, b_id), ctrl2.modifier._states[1, ram2].avoid_until)


class SymmetryNegativeAndIntegrationTests(unittest.TestCase):
    def test_left_right_mirror_symmetry_across_all_default_contrasts(self):
        for name in sso.DEFAULT_CASES:
            with self.subTest(case=name):
                left = sso.run_contrast_case(name, seed=17, mirrored=False)
                right = sso.run_contrast_case(name, seed=17, mirrored=True)
                for arm in ("baseline", "modified"):
                    for metric in (
                        "ram_survived",
                        "ram_distance",
                        "ram_wait_s",
                        "effective_damage",
                        "building_damage",
                        "military_damage",
                        "tc_damage",
                        "market_damage",
                        "wall_damage",
                        "ram_hp_lost",
                        "rejected_ram_orders",
                        "conflicts",
                    ):
                        self.assertAlmostEqual(
                            left[arm][metric],
                            right[arm][metric],
                            places=2,
                            msg=f"{name}/{arm}/{metric}",
                        )

    def test_seat_id_swap_invariance_and_replay_determinism(self):
        a = sso.run_contrast_case("market_vs_military", seed=17, slots=(2, 7))
        b = sso.run_contrast_case("market_vs_military", seed=17, slots=(7, 2))
        self.assertEqual(a["modified"]["military_damage"], b["modified"]["military_damage"])
        self.assertEqual(a["modified"]["ram_distance"], b["modified"]["ram_distance"])

        a2 = sso.run_contrast_case("asymmetric_2v1", seed=17, slots=(3, 8, 14))
        b2 = sso.run_contrast_case("asymmetric_2v1", seed=17, slots=(19, 4, 11))
        self.assertEqual(a2["modified"]["military_damage"], b2["modified"]["military_damage"])
        self.assertEqual(a2["modified"]["building_damage"], b2["modified"]["building_damage"])
        self.assertEqual(a2["modified"]["ram_wait_s"], b2["modified"]["ram_wait_s"])

        # Exact replay determinism for identical seed.
        again = sso.run_contrast_case("wall_breach", seed=17)
        first = sso.run_contrast_case("wall_breach", seed=17)
        self.assertEqual(first["modified"]["end_checksum"], again["modified"]["end_checksum"])

    def test_multi_seed_stability(self):
        for seed in (7, 17, 29):
            with self.subTest(seed=seed):
                decoy = sso.run_contrast_case("decoy_mobile", seed=seed)
                self.assertEqual(decoy["modified"]["ram_hp_lost"], 0.0)
                breach = sso.run_contrast_case("wall_breach", seed=seed)
                self.assertGreater(breach["modified"]["military_damage"], 0.0)
                asym = sso.run_contrast_case("asymmetric_2v1", seed=seed)
                self.assertGreater(asym["modified"]["military_damage"], 0.0)

    def test_negative_controls_speed_limit_and_hidden_garrison(self):
        # 1. Physical speed limit: lone 0.5-speed ram cannot outrun a 1.35-speed melee knight.
        ambush = sso.run_contrast_case("ambush_no_escort", seed=17)
        self.assertEqual(ambush["modified"]["ram_survived"], 0)
        self.assertEqual(ambush["modified"]["ram_hp_lost"], 175.0)
        self.assertEqual(ambush["modified"]["rejected_ram_orders"], 0)

        # 2. Hidden garrison count in View.Contact: empty TC and garrisoned TC look identical.
        rules = Rules.load()
        grid = Grid.plain(36, 20)
        w_empty = World(grid, [Slot(2, team=1, age=3), Slot(7, team=2, age=3)], seed=1)
        w_full = World(grid, [Slot(2, team=1, age=3), Slot(7, team=2, age=3)], seed=1)
        for w, gar in ((w_empty, 0), (w_full, 10)):
            w.spawn(2, "town_center", (6, 10))
            w.spawn(2, "ram", (15.5, 10.5))
            w.spawn(7, "town_center", (22, 10), garrison=gar)
        v_empty, v_full = w_empty.observe(2), w_full.observe(2)
        self.assertEqual(v_empty, v_full)
        o_empty = sso.SiegeOrderModifier(rules, grid).apply(v_empty, [])
        o_full = sso.SiegeOrderModifier(rules, grid).apply(v_full, [])
        self.assertEqual(o_empty, o_full)

    def test_full_match_integration_and_cli(self):
        fm = sso.run_full_match_check(seed=17, seconds=480)
        m = fm["modified"]
        self.assertGreater(m["rams_produced"], 0)
        self.assertGreater(m["ram_building_damage"], 0.0)
        self.assertGreater(m["villagers_produced"], 0)
        self.assertEqual(m["conflicts"], 0)
        self.assertEqual(m["ram_rejected"], 0)

        buf = StringIO()
        with redirect_stdout(buf):
            rc = sso.main(["--no-full-match", "--json", "--seed", "17"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(len(parsed["contrasts"]), len(sso.DEFAULT_CASES))


if __name__ == "__main__":
    unittest.main()
