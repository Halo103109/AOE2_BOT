"""Offline unit, symmetry, toggle, boundary, and paired Governor tests for sim_safe_pursuit."""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import unittest

from sim import Grid, Order, Rules, Slot, World
from sim.economy import audit
from sim.match import Match, setup as match_setup
from sim.run import run as run_world
from tools import sim_safe_pursuit as sp

COMPARE_KEYS = (
    "knights_survived",
    "hp_lost",
    "dmg_from_defense",
    "dmg_from_spears",
    "bait_strikes",
    "baits_killed",
    "saw_disengage",
    "reengaged",
    "villager_trained",
)


class SafePursuitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def test_scope_and_passthrough_invariants(self):
        """Only deployed melee cavalry combat/move orders change; all else passes through verbatim."""
        grid = Grid.plain(48, 32)
        w = World(grid, [Slot(1, team=1, age=3, stock=(400, 400, 200, 0)), Slot(2, team=2, age=3)],
                  seed=5, rules=self.rules, hz=4)
        tc = w.spawn(1, "town_center", (8.0, 14.0))
        w.spawn(1, "house", (4.0, 10.0))
        w.spawn(1, "house", (4.0, 14.0))
        castle = w.spawn(1, "castle", (8.0, 22.0))
        stable = w.spawn(1, "stable", (12.5, 10.5))
        vil = w.spawn(1, "villager", (11.0, 16.5))
        vil_board = w.spawn(1, "villager", (10.5, 14.0))
        xbow = w.spawn(1, "crossbowman", (18.0, 16.0))
        pike = w.spawn(1, "pikeman", (18.5, 17.5))
        ram = w.spawn(1, "ram", (17.5, 15.0))
        knight_out = w.spawn(1, "knight", (20.0, 16.0))
        knight_board = w.spawn(1, "knight", (10.5, 22.0))
        node = w.resource("wood", (11.0, 18.0), 400)
        # Enemy TC and pikeman threatening knight_out (both within knight's 7-tile sight).
        e_tc = w.spawn(2, "town_center", (26.0, 16.0), garrison=8)
        e_pike = w.spawn(2, "pikeman", (22.5, 16.0))

        view = w.observe(1)
        e_pike_h = w.contact_id(1, e_pike)
        e_tc_h = w.contact_id(1, e_tc)
        node_h = w.resource_handle(1, node)
        self.assertIsNotNone(e_pike_h)
        self.assertIsNotNone(e_tc_h)
        self.assertIsNotNone(node_h)

        # Also verify garrisoned/embarked cavalry (u.inside != 0) is never revised.
        garrisoned_own = tuple(
            replace(u, inside=castle) if u.id == knight_board else u for u in view.own
        )
        view_with_garrison = replace(view, own=garrisoned_own)
        ctrl_g = sp.SafePursuitController(self.rules, grid.rows, home=(8.0, 14.0), facing=1)
        gar_order = Order(knight_board, "attack", e_pike_h)
        gar_out = ctrl_g.apply(view_with_garrison, [gar_order])
        self.assertEqual([o for o in gar_out if o.actor == knight_board], [gar_order])

        passthrough_expected = [
            Order(tc, "train", item="villager"),
            Order(stable, "train", item="knight"),
            Order(vil, "gather", node_h),
            Order(vil_board, "board", tc),
            Order(xbow, "attack", e_pike_h),
            Order(pike, "attack", e_pike_h),
            Order(ram, "attack", e_tc_h),
            Order(knight_board, "board", castle),
            Order(999999, "guard"),  # unknown actor passes through untouched
        ]
        incoming = [
            passthrough_expected[0],
            Order(knight_out, "attack", e_pike_h),
            *passthrough_expected[1:],
        ]
        ctrl = sp.SafePursuitController(self.rules, grid.rows, home=(8.0, 14.0), facing=1)
        revised = ctrl.apply(view, incoming)

        # Single order per actor.
        actors = [o.actor for o in revised]
        self.assertEqual(len(actors), len(set(actors)))

        # Every non-eligible / non-combat order passed through verbatim in relative order.
        kept = [o for o in revised if o.actor != knight_out]
        self.assertEqual(kept, passthrough_expected)

        # Deployed melee cavalry attacking pikeman near enemy TC must actively move away (not guard!).
        k_order = next(o for o in revised if o.actor == knight_out)
        self.assertEqual(k_order.verb, "move")
        self.assertIsNotNone(k_order.point)
        self.assertTrue(grid.allows(k_order.point, "land"))

        # Revised orders (excluding synthetic unknown actor) execute cleanly in World with 0 rejections.
        exec_orders = [o for o in revised if o.actor != 999999]
        receipts = w.issue({1: exec_orders})
        self.assertEqual([r for r in receipts if r[2]], [])
        w.step()
        audit(w)

    def test_optional_terrain_none_constructor_works(self):
        """Controller can be constructed with Rules only (terrain=None) and emits executable orders."""
        grid = Grid.plain(48, 32)
        w = World(grid, [Slot(1, team=1, age=3), Slot(2, team=2, age=3)], seed=3, rules=self.rules, hz=4)
        w.spawn(1, "town_center", (8.0, 14.0))
        k = w.spawn(1, "knight", (20.0, 16.0))
        e_pike = w.spawn(2, "pikeman", (22.0, 16.0))
        view = w.observe(1)
        eh = w.contact_id(1, e_pike)
        ctrl = sp.SafePursuitController(self.rules)
        out = ctrl.apply(view, [Order(k, "attack", eh)])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].verb, "move")
        receipts = w.issue({1: list(out)})
        self.assertEqual([r for r in receipts if r[2]], [])

    def test_toggle_switches_and_exact_disabled_passthrough(self):
        """Master and per-behavior toggles work independently; enabled=False is exact passthrough."""
        # 1. Exact checksum match on a real Governor match when enabled=False.
        cfg = Match(
            teams=(None, None),
            strategies=("rush", "balanced"),
            terrain="open",
            spacing=32,
            limit_s=360,
            hz=2,
            interval=2,
            ages=(2, 2),
            stock=(400, 400, 200, 150),
        )
        w1, b1 = match_setup(cfg, seed=7, rules=self.rules)
        run_world(w1, b1, interval=cfg.interval)

        w2, b2 = match_setup(cfg, seed=7, rules=self.rules)
        b2_wrapped = sp.attach_safe_pursuit(b2, [1, 2], enabled=False)
        run_world(w2, b2_wrapped, interval=cfg.interval)
        self.assertEqual(w1.checksum(), w2.checksum())

        # 2. Spear toggle off: knights do NOT bypass spears, taking spear damage like baseline.
        spear_off = sp._run_small_scenario(
            "spear_screen_bypass",
            safe=True,
            controller_kwargs=dict(avoid_fire=True, bypass_spears=False, retreat_low_hp=False),
            rules=self.rules,
        )
        spear_on = sp._run_small_scenario(
            "spear_screen_bypass",
            safe=True,
            controller_kwargs=dict(avoid_fire=False, bypass_spears=True, retreat_low_hp=False),
            rules=self.rules,
        )
        self.assertGreater(spear_off["dmg_from_spears"], 100.0)
        self.assertEqual(spear_on["dmg_from_spears"], 0.0)
        self.assertEqual(spear_on["baits_killed"], 2)

        # 3. Fire toggle off vs on on known TC lure.
        fire_off = sp._run_small_scenario(
            "lure_tc_known",
            safe=True,
            controller_kwargs=dict(avoid_fire=False, bypass_spears=True, retreat_low_hp=False),
            rules=self.rules,
        )
        fire_on = sp._run_small_scenario(
            "lure_tc_known",
            safe=True,
            controller_kwargs=dict(avoid_fire=True, bypass_spears=False, retreat_low_hp=False),
            rules=self.rules,
        )
        self.assertEqual(fire_off["knights_survived"], 0)
        self.assertEqual(fire_on["knights_survived"], 1)
        self.assertEqual(fire_on["dmg_from_defense"], 0.0)

        # 4. Low-HP toggle off vs on.
        low_off = sp._run_small_scenario(
            "low_hp_disengage",
            safe=True,
            controller_kwargs=dict(avoid_fire=False, bypass_spears=False, retreat_low_hp=False),
            rules=self.rules,
        )
        low_on = sp._run_small_scenario(
            "low_hp_disengage",
            safe=True,
            controller_kwargs=dict(avoid_fire=False, bypass_spears=False, retreat_low_hp=True),
            rules=self.rules,
        )
        self.assertEqual(low_off["knights_survived"], 0)
        self.assertEqual(low_on["knights_survived"], 1)

    def test_no_threat_and_safe_edge_raid_zero_false_positives(self):
        """Does not block safe raids (open field or stationary villager safely outside TC reach)."""
        base = sp._run_small_scenario("no_threat_raid", safe=False, rules=self.rules)
        safe = sp._run_small_scenario("no_threat_raid", safe=True, rules=self.rules)
        self.assertEqual(safe["interventions"], 0)
        self.assertEqual(safe["bait_strikes"], base["bait_strikes"])
        self.assertEqual(safe["baits_killed"], 2)
        self.assertEqual(safe["hp_lost"], 0.0)
        self.assertEqual(safe["villager_trained"], 1)

        # Stationary villager outside known TC reach (TC at x=38, reach edge 29.62; villager at x=26.0).
        grid = Grid.plain(56, 32)
        w = World(grid, [Slot(1, team=1, age=3), Slot(2, team=2, age=3)], seed=9, rules=self.rules, hz=4, limit_s=24)
        w.spawn(1, "town_center", (6.0, 12.0))
        tc = w.spawn(2, "town_center", (38.0, 18.0), garrison=8)
        scout = w.spawn(1, "scout", (33.5, 13.5))
        w.issue({2: [Order(tc, "idle")], 1: [Order(scout, "move", point=(14.0, 8.0))]})
        w.advance(until=10.0)
        w.issue({2: [Order(tc, "guard")]})
        vil = w.spawn(2, "villager", (26.0, 18.5))
        k = w.spawn(1, "knight", (21.5, 18.5))
        ctrl = sp.SafePursuitController(self.rules, grid.rows, home=(8.0, 16.0), facing=1)
        while w.outcome is None and vil in w.units:
            v = w.observe(1)
            base_orders = sp._baseline_raid_orders(v, self.rules)
            rev = ctrl.apply(v, base_orders)
            w.issue({1: list(rev)})
            w.step()
        audit(w)
        self.assertNotIn(vil, w.units)
        self.assertIn(k, w.units)
        self.assertEqual(w.units[k].hp, 100.0)
        self.assertEqual(ctrl.stats["fire_brakes"], 0)

    def test_lure_tc_and_coastal_castle_known_and_hidden(self):
        """Known TC/coastal castle avoided with 0 damage; hidden proves no fog leak and escapes alive."""
        for name in ("lure_tc_known", "lure_coastal_known"):
            with self.subTest(scenario=name):
                base = sp._run_small_scenario(name, safe=False, rules=self.rules)
                safe = sp._run_small_scenario(name, safe=True, rules=self.rules)
                self.assertEqual(base["knights_survived"], 0)
                self.assertEqual(base["dmg_from_defense"], 100.0)
                self.assertEqual(safe["knights_survived"], 1)
                self.assertEqual(safe["dmg_from_defense"], 0.0)
                self.assertEqual(safe["danger_s"], 0.0)
                self.assertTrue(safe["saw_disengage"])
                self.assertEqual(safe["villager_trained"], 1)

        # Known TC lure still lands a safe strike before braking.
        tc_safe = sp._run_small_scenario("lure_tc_known", safe=True, rules=self.rules)
        self.assertGreaterEqual(tc_safe["bait_strikes"], 1)

        # Hidden coastal castle: castle reach (10.38) > knight sight (7.0), so knight cannot pre-brake.
        hc_base = sp._run_small_scenario("lure_coastal_hidden", safe=False, rules=self.rules)
        hc_safe = sp._run_small_scenario("lure_coastal_hidden", safe=True, rules=self.rules)
        self.assertEqual(hc_base["knights_survived"], 0)
        self.assertEqual(hc_safe["knights_survived"], 1)
        self.assertEqual(hc_safe["known_danger_s"], 0.0)
        self.assertGreater(hc_safe["danger_s"], 0.0)
        self.assertGreater(hc_safe["dmg_from_defense"], 0.0)
        self.assertLess(hc_safe["dmg_from_defense"], hc_base["dmg_from_defense"])
        self.assertGreater(hc_safe["ambush_escapes"], 0)

        # Hidden TC: baseline dies, safe survives upon sighting/taking fire.
        ht_base = sp._run_small_scenario("lure_tc_hidden", safe=False, rules=self.rules)
        ht_safe = sp._run_small_scenario("lure_tc_hidden", safe=True, rules=self.rules)
        self.assertEqual(ht_base["knights_survived"], 0)
        self.assertEqual(ht_safe["knights_survived"], 1)
        self.assertLess(ht_safe["dmg_from_defense"], ht_base["dmg_from_defense"])

    def test_spear_screen_bypass_kills_villagers_without_spear_hits(self):
        base = sp._run_small_scenario("spear_screen_bypass", safe=False, rules=self.rules)
        safe = sp._run_small_scenario("spear_screen_bypass", safe=True, rules=self.rules)
        self.assertGreater(base["dmg_from_spears"], 100.0)
        self.assertEqual(safe["knights_survived"], 2)
        self.assertEqual(safe["dmg_from_spears"], 0.0)
        self.assertEqual(safe["baits_killed"], 2)
        self.assertTrue(safe["saw_disengage"])
        self.assertTrue(safe["reengaged"])

    def test_low_hp_disengage_and_healing_reengage(self):
        base = sp._run_small_scenario("low_hp_disengage", safe=False, rules=self.rules)
        safe = sp._run_small_scenario("low_hp_disengage", safe=True, rules=self.rules)
        self.assertEqual(base["knights_survived"], 0)
        self.assertEqual(safe["knights_survived"], 1)
        self.assertTrue(safe["saw_disengage"])
        self.assertGreater(safe["low_hp_disengages"], 0)

        # Verify low_hp_locked clears once HP recovers above reengage_hp_ratio (e.g. via monk heal).
        grid = Grid.plain(40, 24)
        w = World(grid, [Slot(1, team=1, age=3), Slot(2, team=2, age=3)], seed=2, rules=self.rules, hz=4)
        w.spawn(1, "town_center", (6.0, 12.0))
        k = w.spawn(1, "knight", (18.0, 12.0), hp=28)
        arch = w.spawn(2, "archer", (21.5, 12.0))
        ctrl = sp.SafePursuitController(self.rules, grid.rows, home=(6.0, 12.0), facing=1)
        v1 = w.observe(1)
        ah = w.contact_id(1, arch)
        o1 = ctrl.apply(v1, [Order(k, "attack", ah)])
        self.assertEqual(o1[0].verb, "move")
        # Simulate healed View (hp=70 > 55% threshold) -> re-engages enemy archer!
        healed_own = tuple(replace(u, hp=70.0) if u.id == k else u for u in v1.own)
        v2 = replace(v1, tick=v1.tick + 4, own=healed_own)
        o2 = ctrl.apply(v2, [Order(k, "attack", ah)])
        self.assertEqual(o2[0], Order(k, "attack", ah))

    def test_allied_units_and_disengage_reengage_cycles(self):
        # 1. Allied castle + allied pikeman next to enemy villager: never mistaken for threats.
        ally_base = sp._run_small_scenario("allied_defense_and_spears", safe=False, ally_slot=3, rules=self.rules)
        ally_safe = sp._run_small_scenario("allied_defense_and_spears", safe=True, ally_slot=3, rules=self.rules)
        self.assertEqual(ally_safe["interventions"], 0)
        self.assertEqual(ally_safe["baits_killed"], 1)
        self.assertEqual(ally_safe["bait_strikes"], ally_base["bait_strikes"])

        # 2. Ally crossbows clear enemy spear while knight kites safely, then knight re-engages and kills villager.
        clear_base = sp._run_small_scenario("ally_clears_spears_reengage", safe=False, ally_slot=3, rules=self.rules)
        clear_safe = sp._run_small_scenario("ally_clears_spears_reengage", safe=True, ally_slot=3, rules=self.rules)
        self.assertGreater(clear_base["dmg_from_spears"], 0.0)
        self.assertEqual(clear_safe["dmg_from_spears"], 0.0)
        self.assertEqual(clear_safe["baits_killed"], 1)
        self.assertTrue(clear_safe["saw_disengage"])
        self.assertTrue(clear_safe["reengaged"])

        # 3. TC lure -> disengage -> villager leaves TC -> re-engage and kill.
        re_base = sp._run_small_scenario("disengage_and_reengage_tc", safe=False, rules=self.rules)
        re_safe = sp._run_small_scenario("disengage_and_reengage_tc", safe=True, rules=self.rules)
        self.assertEqual(re_base["knights_survived"], 0)
        self.assertEqual(re_safe["knights_survived"], 1)
        self.assertEqual(re_safe["dmg_from_defense"], 0.0)
        self.assertEqual(re_safe["baits_killed"], 1)
        self.assertTrue(re_safe["saw_disengage"])
        self.assertTrue(re_safe["reengaged"])

    def test_slot_swap_spatial_mirror_multiseed_and_multihz(self):
        # Slot ID invariance: (1, 2) vs (5, 9).
        for name in ("lure_tc_known", "spear_screen_bypass", "disengage_and_reengage_tc"):
            a = sp._run_small_scenario(name, safe=True, slots=(1, 2), seed=11, rules=self.rules)
            b = sp._run_small_scenario(name, safe=True, slots=(5, 9), seed=11, rules=self.rules)
            for k in COMPARE_KEYS:
                self.assertEqual(a[k], b[k], msg=f"{name} slot-swap mismatch on {k}")

        # Spatial mirror invariance: mirrored=False vs mirrored=True.
        for name in ("no_threat_raid", "lure_tc_known", "lure_coastal_known", "spear_screen_bypass", "disengage_and_reengage_tc"):
            left = sp._run_small_scenario(name, safe=True, mirrored=False, seed=11, rules=self.rules)
            right = sp._run_small_scenario(name, safe=True, mirrored=True, seed=11, rules=self.rules)
            for k in COMPARE_KEYS:
                self.assertEqual(left[k], right[k], msg=f"{name} mirror mismatch on {k}")

        # Multi-seed & higher Hz (8 Hz).
        for seed in (1, 11, 42):
            r = sp._run_small_scenario("lure_tc_known", safe=True, seed=seed, rules=self.rules)
            self.assertEqual(r["knights_survived"], 1)
            self.assertEqual(r["dmg_from_defense"], 0.0)
        r8 = sp._run_small_scenario("lure_tc_known", safe=True, seed=11, hz=8, rules=self.rules)
        self.assertEqual(r8["knights_survived"], 1)
        self.assertEqual(r8["dmg_from_defense"], 0.0)

    def test_governor_integration_paired_open_coast_and_team_matches(self):
        """Runnable SafePursuitGovernor wrapper works on open, coast, mirrored, and 2v1 Governor matches."""
        open_cfg = Match(
            teams=(None, None),
            strategies=("rush", "balanced"),
            terrain="open",
            spacing=32,
            limit_s=1080,
            hz=2,
            interval=2,
        )
        p_fwd = sp.run_governor_pair(open_cfg, seed=1, seat=1, reverse=False, rules=self.rules)
        p_rev = sp.run_governor_pair(open_cfg, seed=1, seat=1, reverse=True, rules=self.rules)
        # Mirror invariance on real Governor match.
        for key in ("cav_lost", "cav_dmg_from_def", "cav_dmg_from_spear", "own_loss_value", "interventions"):
            self.assertEqual(p_fwd["safe"][key], p_rev["safe"][key], msg=f"Governor mirror mismatch on {key}")
        # SafePursuit reduces cavalry TC fire damage and cavalry losses vs baseline Governor.
        self.assertGreater(p_fwd["baseline"]["cav_dmg_from_def"], 0.0)
        self.assertEqual(p_fwd["safe"]["cav_dmg_from_def"], 0.0)
        self.assertLessEqual(p_fwd["safe"]["cav_lost"], p_fwd["baseline"]["cav_lost"])

        # Coastal match + 2v1 allied team match.
        coast_cfg = Match(
            teams=(None, None),
            strategies=("rush", "balanced"),
            terrain="coast",
            spacing=32,
            limit_s=720,
            hz=2,
            interval=2,
            ages=(2, 2),
            stock=(500, 500, 300, 150),
        )
        pc = sp.run_governor_pair(coast_cfg, seed=1, seat=1, rules=self.rules)
        self.assertLess(pc["safe"]["cav_dmg_from_def"], pc["baseline"]["cav_dmg_from_def"])
        self.assertLessEqual(pc["safe"]["cav_lost"], pc["baseline"]["cav_lost"])

        team_cfg = Match(
            teams=(1, 1, 2),
            strategies=("rush", "balanced", "balanced"),
            terrain="open",
            spacing=32,
            limit_s=720,
            hz=2,
            interval=2,
            ages=(2, 2, 2),
            stock=(450, 450, 250, 150),
        )
        pt_res = sp.run_governor_pair(team_cfg, seed=1, seat=1, rules=self.rules)
        self.assertLess(pt_res["safe"]["cav_dmg_from_def"], pt_res["baseline"]["cav_dmg_from_def"])
        self.assertLessEqual(pt_res["safe"]["cav_lost"], pt_res["baseline"]["cav_lost"])

    def test_no_private_attribute_bypass_and_no_training_imports(self):
        src = Path(sp.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        bad_attrs = [
            (node.lineno, node.attr)
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not (isinstance(node.value, ast.Name) and node.value.id == "self")
        ]
        self.assertEqual(bad_attrs, [])
        bad_imports = [
            node.lineno
            for node in ast.walk(tree)
            if (isinstance(node, ast.Import) and any(a.name.startswith("training") for a in node.names))
            or (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("training"))
        ]
        self.assertEqual(bad_imports, [])

    def test_cli_smoke(self):
        buf = StringIO()
        with redirect_stdout(buf):
            rc = sp.main(["--mode", "small", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertIn("small_worlds", payload)
        self.assertEqual(len(payload["small_worlds"]), 20)


if __name__ == "__main__":
    unittest.main()
