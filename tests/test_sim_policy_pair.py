"""Offline unit and real-simulation tests for tools.sim_policy_pair."""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from math import hypot
from pathlib import Path
import tempfile
import unittest

from sim import Order, Rules, View, match
from tools import sim_policy_pair as spp

ROOT = Path(__file__).resolve().parents[1]
STANDARD_RULES = ROOT / "sim" / "standard.json"
COMBINED_BOOK = ROOT / "sim" / "combined.json"


def _dist(a, b) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


class TestSimPolicyPair(unittest.TestCase):
    def test_module_isolation_no_training_imports_or_file_writes(self):
        source = (ROOT / "tools" / "sim_policy_pair.py").read_text(encoding="utf8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("training"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith("training"))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(node.func.attr, ("write_text", "write_bytes"))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(node.func.id, "open")

    def test_factory_contract_isolation_and_no_state_leakage(self):
        cfg = match.Match(teams=(None, None), terrain="open", limit_s=24, hz=2, interval=3)
        book = match.openings()
        original_book = deepcopy(book)
        seen_calls = []

        def recording_factory(tag: str, *, mutate: bool = False):
            def factory(base_controller, rules, terrain):
                self.assertIsInstance(rules, Rules)
                self.assertIsInstance(terrain, tuple)
                self.assertTrue(all(isinstance(row, str) for row in terrain))
                self.assertTrue(callable(base_controller))
                history = []
                seen_calls.append((tag, id(base_controller), terrain, history))
                if mutate:
                    # Mutating own base_controller or nested book copy must not leak.
                    base_controller.placements["poison"] = (0, 0)
                    base_controller.book["stock"][0] = 999999

                def decide(view):
                    self.assertIsInstance(view, View)
                    self.assertEqual(view.owner, 1)
                    history.append(view.tick)
                    return tuple(base_controller(view))
                return decide
            return factory

        with tempfile.TemporaryDirectory() as tmp:
            before = list(Path(tmp).iterdir())
            report = spp.pair(
                cfg, 7, 1,
                recording_factory("cand", mutate=True),
                recording_factory("base", mutate=False),
                book=book,
            )
            self.assertEqual(list(Path(tmp).iterdir()), before)

        self.assertEqual(book, original_book)
        # 4 independent runs -> 4 distinct base_controller instances and 4 independent tick histories starting at 0.
        self.assertEqual(len(seen_calls), 4)
        self.assertEqual(len({ctrl_id for _, ctrl_id, _, _ in seen_calls}), 4)
        for _, _, _, hist in seen_calls:
            self.assertGreater(len(hist), 1)
            self.assertEqual(hist[0], 0)
            self.assertEqual(hist, sorted(hist))
            self.assertEqual(len(hist), len(set(hist)))
        # Forward and reverse terrains are distinct mirrors.
        self.assertEqual(seen_calls[0][2], seen_calls[1][2])
        self.assertEqual(seen_calls[2][2], seen_calls[3][2])
        self.assertEqual(seen_calls[2][2], tuple(r[::-1] for r in seen_calls[0][2]))
        # No raw trace list in JSON output, strictly JSON-serializable.
        raw = json.dumps(report, allow_nan=False)
        self.assertIn(spp.SCHEMA, raw)
        for d in ("forward", "reverse"):
            for arm in ("candidate", "baseline"):
                self.assertNotIn("events", report["directions"][d][arm])
                self.assertIn("events_digest", report["directions"][d][arm])

    def test_identity_reproducibility_and_zero_delta_multi_seed(self):
        cfg = match.Match(teams=(None, None), terrain="open", limit_s=45, hz=2, interval=3)
        for seed in (7, 19):
            r1 = spp.pair(cfg, seed, 1, spp.identity, spp.identity)
            r2 = spp.pair(cfg, seed, 1, spp.identity, spp.identity)
            self.assertEqual(
                json.dumps(r1, sort_keys=True, allow_nan=False),
                json.dumps(r2, sort_keys=True, allow_nan=False),
            )
            self.assertTrue(all(r1["summary"]["checks"].values()))
            self.assertTrue(r1["summary"]["actions"]["seat"]["same_orders_both_directions"])
            self.assertTrue(r1["summary"]["actions"]["seat"]["candidate_mirror_exact"])
            self.assertTrue(r1["summary"]["actions"]["seat"]["baseline_mirror_exact"])
            for scope in ("seat", "global"):
                self.assertTrue(all(v == 0 for v in r1["summary"]["actions"][scope]["delta"].values()))
                self.assertTrue(all(v == 0 for v in r1["summary"]["outcomes"][scope]["delta"].values()))
            for d in ("forward", "reverse"):
                branch = r1["directions"][d]
                self.assertEqual(branch["candidate"]["final_checksum"], branch["baseline"]["final_checksum"])
                self.assertEqual(branch["candidate"]["events_digest"], branch["baseline"]["events_digest"])

    def test_active_order_intervention_separates_actions_outcomes_and_seat_vs_global(self):
        cfg = match.Match(
            teams=(1, 1, 2), strategies=("balanced", "rush", "boom"),
            terrain="open", limit_s=60, hz=2, interval=3,
        )

        def skip_train(base_controller, rules, terrain):
            return lambda view: tuple(o for o in base_controller(view) if o.verb != "train")

        report = spp.pair(cfg, 7, 3, skip_train, spp.identity)
        self.assertTrue(all(report["summary"]["checks"].values()))
        self.assertFalse(report["summary"]["actions"]["seat"]["same_orders_both_directions"])
        self.assertTrue(report["summary"]["actions"]["seat"]["candidate_mirror_exact"])
        self.assertTrue(report["summary"]["actions"]["seat"]["baseline_mirror_exact"])

        # Action score shows fewer train orders and zero rejections.
        self.assertLess(report["summary"]["actions"]["seat"]["delta"]["accepted"], 0)
        self.assertEqual(report["summary"]["actions"]["seat"]["candidate"]["rejected"], 0)

        # Actual outcome score shows zero trained units for seat 3 while global still trains via frozen seats 1 & 2.
        fwd_cand = report["directions"]["forward"]["candidate"]
        self.assertEqual(fwd_cand["outcomes"]["seat"]["production"]["trained_total"], 0)
        self.assertGreater(fwd_cand["outcomes"]["global"]["production"]["trained_total"], 0)
        self.assertLess(report["summary"]["outcomes"]["seat"]["delta"]["trained_total"], 0)
        self.assertLess(report["summary"]["outcomes"]["seat"]["delta"]["delivered_total"], 0)

        # Other seats (1 and 2) remained completely frozen and produced identical orders on matching views.
        for d in ("forward", "reverse"):
            frozen = report["directions"][d]["frozen_other_seats"]
            self.assertEqual(set(frozen["per_seat"]), {"1", "2"})
            for sk, row in frozen["per_seat"].items():
                self.assertTrue(row["controller_unchanged"], sk)
                self.assertEqual(row["mismatched_order_ticks_on_same_view"], 0, sk)
                self.assertGreater(row["matching_order_ticks_on_same_view"], 0, sk)

    def test_illegal_commands_explicitly_recorded_and_separated_from_outcomes(self):
        cfg = match.Match(teams=(None, None), terrain="open", limit_s=30, hz=2, interval=3)

        # Part 1: Standalone illegal order changes action score (+1 rejected) with zero outcome delta.
        def lone_invalid(base_controller, rules, terrain):
            def decide(view):
                orders = list(base_controller(view))
                if view.tick == 0:
                    orders.append(Order(999999, "attack", 999999))
                return tuple(orders)
            return decide

        r_lone = spp.pair(cfg, 7, 1, lone_invalid, spp.identity)
        self.assertTrue(all(r_lone["summary"]["checks"].values()))
        self.assertEqual(r_lone["summary"]["actions"]["seat"]["delta"]["submitted"], 1)
        self.assertEqual(r_lone["summary"]["actions"]["seat"]["delta"]["accepted"], 0)
        self.assertEqual(r_lone["summary"]["actions"]["seat"]["delta"]["rejected"], 1)
        self.assertTrue(all(v == 0 for v in r_lone["summary"]["outcomes"]["seat"]["delta"].values()))
        inv_fwd = r_lone["directions"]["forward"]["candidate"]["actions"]["seat"]["invalid_orders"]
        self.assertEqual(len(inv_fwd), 1)
        self.assertEqual((inv_fwd[0]["verb"], inv_fwd[0]["reason"], inv_fwd[0]["count"]), ("attack", "unavailable", 1))
        self.assertEqual(inv_fwd[0]["first_sample"]["actor"], 999999)

        # Part 2: Diverse illegal orders all explicitly captured by verb & reason.
        def multi_invalid(base_controller, rules, terrain):
            def decide(view):
                if view.tick == 0:
                    tc = next(u.id for u in view.own if u.kind == "town_center")
                    scout = next(u.id for u in view.own if u.kind == "scout")
                    vils = [u.id for u in view.own if u.kind == "villager"]
                    return (
                        Order(999999, "guard"),
                        Order(scout, "teleport"),
                        Order(vils[0], "move", point=(-9.0, -9.0)),
                        Order(vils[1], "attack", 999999),
                        Order(tc, "train", item="nonexistent_unit"),
                        Order(vils[2], "guard"),
                        Order(vils[2], "idle"),
                    )
                return tuple(base_controller(view))
            return decide

        r_multi = spp.pair(cfg, 7, 1, multi_invalid, spp.identity)
        self.assertTrue(all(r_multi["summary"]["checks"].values()))
        for d in ("forward", "reverse"):
            act_seat = r_multi["directions"][d]["candidate"]["actions"]["seat"]
            reasons = act_seat["rejected_by_reason"]
            for expected in ("unavailable", "unknown", "invalid_destination",
                             "no_visible_enemy", "unknown_or_outdated_unit", "conflict"):
                self.assertGreaterEqual(reasons.get(expected, 0), 1, f"missing {expected} in {d}")
            self.assertEqual(reasons["conflict"], 2)
            recorded_pairs = {(row["verb"], row["reason"]) for row in act_seat["invalid_orders"]}
            self.assertIn(("teleport", "unknown"), recorded_pairs)
            self.assertIn(("move", "invalid_destination"), recorded_pairs)
            self.assertIn(("attack", "no_visible_enemy"), recorded_pairs)
            self.assertIn(("train", "unknown_or_outdated_unit"), recorded_pairs)
            # Other seat remained untouched and has 0 rejected orders.
            self.assertEqual(r_multi["directions"][d]["candidate"]["actions"]["other_seats"]["2"]["rejected"], 0)

    def test_asymmetric_teams_civs_ages_rotation_and_direction_reversal(self):
        rules = Rules.load(STANDARD_RULES)
        book = match.openings(COMBINED_BOOK)
        cfg = match.Match(
            teams=(1, 1, 2),
            strategies=("balanced", "rush", "boom"),
            civs=("agrarian", "cavalry", "maritime"),
            ages=(1, 2, 3),
            terrain="coast",
            rotation=1,
            limit_s=36,
            hz=2,
            interval=3,
        )
        # Seat 3 is the solo defender (maritime/boom/age 3) against allied seats 1 and 2.
        # Pass COMBINED_BOOK as a Path to verify Path-based book loading works identically.
        report = spp.pair(cfg, 11, 3, spp.identity, spp.identity, rules=rules, book=COMBINED_BOOK)
        self.assertTrue(all(report["summary"]["checks"].values()))
        smap = report["seat_mapping"]
        self.assertEqual(smap["canonical_seats"], [1, 2, 3])
        self.assertEqual(smap["by_seat"]["3"]["civ"], "maritime")
        self.assertEqual(smap["by_seat"]["3"]["age"], 3)
        self.assertEqual(smap["by_seat"]["3"]["strategy"], "boom")
        self.assertEqual(smap["by_seat"]["3"]["side"], "team:2")
        self.assertEqual(smap["by_seat"]["1"]["side"], "team:1")
        self.assertEqual(smap["by_seat"]["2"]["side"], "team:1")
        self.assertEqual(smap["by_seat"]["3"]["reverse_facing"], -smap["by_seat"]["3"]["forward_facing"])

        # Coordinate-asymmetric policy (hardcodes world x=2.0) breaks mirror exactness while preserving canonical seat.
        def fixed_world_point(base_controller, rules_arg, terrain):
            def decide(view):
                orders = [o for o in base_controller(view) if o.verb != "move"]
                scout = next((u for u in view.own if u.kind == "scout"), None)
                if scout is not None:
                    orders = [o for o in orders if o.actor != scout.id]
                    orders.append(Order(scout.id, "move", point=(2.0, 2.0)))
                return tuple(orders)
            return decide

        cfg_open = match.Match(teams=(None, None), terrain="open", limit_s=36, hz=2, interval=3)
        r_asym = spp.pair(cfg_open, 5, 1, fixed_world_point, spp.identity)
        self.assertTrue(all(r_asym["summary"]["checks"].values()))
        self.assertEqual(r_asym["directions"]["forward"]["candidate"]["seat"], 1)
        self.assertEqual(r_asym["directions"]["reverse"]["candidate"]["seat"], 1)
        self.assertNotEqual(
            r_asym["directions"]["forward"]["candidate"]["actions"]["seat"]["orders_digest"],
            r_asym["directions"]["forward"]["baseline"]["actions"]["seat"]["orders_digest"],
        )

        # Islands 3-way FFA uses IslandGovernor on frozen seats.
        cfg_isl = match.Match(teams=(None, None, None), terrain="islands", limit_s=24, hz=2, interval=3)
        r_isl = spp.pair(cfg_isl, 3, 2, spp.identity, spp.identity)
        self.assertTrue(all(r_isl["summary"]["checks"].values()))
        for sk in ("1", "3"):
            self.assertEqual(
                r_isl["directions"]["forward"]["frozen_other_seats"]["per_seat"][sk]["controller_class"],
                "IslandGovernor",
            )

    def test_real_combat_raiding_tc_fire_ram_engagement_and_unresolved_timeout(self):
        # Build a valid public sim.openings.v1 book starting with knights and rams on each seat
        # (and shelter=2 so enemy TC fires while leaving villagers outside to raid).
        book = deepcopy(match.openings())
        book["tactics"]["shelter"] = 2
        book["start"] = list(book["start"]) + [
            ["knight", 3.5, 0.5], ["knight", 3.5, 1.5], ["knight", 4.0, -0.5],
            ["ram", 4.5, 0.5], ["ram", 4.5, 1.5],
        ]
        cfg = match.Match(
            teams=(None, None), strategies=("rush", "balanced"),
            terrain="open", spacing=25, limit_s=75, hz=2, interval=1,
            ages=(3, 3), stock=(400, 400, 200, 150),
        )

        def idle_raiders(base_controller, rules, terrain):
            """Baseline withholds orders from starting knights and rams while normal economy runs."""
            def decide(view):
                raiders = {u.id for u in view.own if u.kind in ("knight", "ram")}
                return tuple(o for o in base_controller(view) if o.actor not in raiders)
            return decide

        def active_raid_and_siege(base_controller, rules, terrain):
            """Candidate sends knights after enemy villagers/TC and rams into enemy buildings."""
            width = len(terrain[0])

            def decide(view):
                tc = next((u for u in view.own if u.kind == "town_center"), None)
                enemy_hint = (width - tc.pos[0], tc.pos[1]) if tc is not None else (width / 2.0, len(terrain) / 2.0)
                raiders = [u for u in view.own if u.kind in ("knight", "ram")]
                raider_ids = {u.id for u in raiders}
                orders = [o for o in base_controller(view) if o.actor not in raider_ids]

                enemies = [c for c in view.visible if c.owner not in view.allies]
                enemy_workers = [c for c in enemies if c.kind == "villager"]
                enemy_buildings = [c for c in enemies if rules.types[c.kind].footprint]
                for u in raiders:
                    if u.kind == "knight":
                        target = (min(enemy_workers, key=lambda c: (_dist(u.pos, c.pos), c.id))
                                  if enemy_workers
                                  else min(enemies, key=lambda c: (_dist(u.pos, c.pos), c.id)) if enemies else None)
                        if target is not None:
                            orders.append(Order(u.id, "attack", target.id))
                        else:
                            orders.append(Order(u.id, "move", point=enemy_hint))
                    elif u.kind == "ram":
                        target = (min(enemy_buildings, key=lambda c: (_dist(u.pos, c.pos), c.id))
                                  if enemy_buildings else None)
                        if target is not None:
                            orders.append(Order(u.id, "attack", target.id))
                        else:
                            orders.append(Order(u.id, "move", point=enemy_hint))
                return tuple(orders)
            return decide

        report = spp.pair(cfg, 17, 1, active_raid_and_siege, idle_raiders, book=book)
        self.assertTrue(all(report["summary"]["checks"].values()))
        json.dumps(report, allow_nan=False)

        for d in ("forward", "reverse"):
            cand = report["directions"][d]["candidate"]
            base = report["directions"][d]["baseline"]
            c_seat = cand["outcomes"]["seat"]
            c_glob = cand["outcomes"]["global"]

            # Deliveries & production observed and distinct between seat and global.
            self.assertGreater(c_seat["deliveries"]["delivered"]["total"], 0)
            self.assertGreater(c_glob["deliveries"]["delivered"]["total"], c_seat["deliveries"]["delivered"]["total"])
            self.assertEqual(
                c_glob["deliveries"]["delivered"]["total"],
                sum(c_glob["deliveries"]["delivered"][r] for r in ("food", "wood", "gold", "stone")),
            )
            self.assertEqual(
                c_glob["deliveries"]["delivered"]["total"],
                sum(row["delivered_total"] for row in c_glob["by_seat"].values()),
            )
            self.assertGreater(c_seat["production"]["trained_total"], 0)

            # Raiding, TC fire, casualties, and ram engagement all genuinely observed on candidate.
            self.assertGreater(c_seat["raiding"]["enemy_worker_damage"], 0)
            self.assertGreater(c_seat["raiding"]["enemy_worker_kills"], 0)
            self.assertGreater(c_seat["raiding"]["enemy_building_damage"], 0)
            self.assertGreater(c_seat["tc_fire"]["taken_from_enemy_tc"]["actual"], 0)
            self.assertGreater(c_seat["tc_fire"]["taken_from_enemy_tc"]["hits"], 0)
            self.assertGreater(c_seat["tc_fire"]["taken_from_enemy_tc"]["direct_deaths"], 0)
            self.assertGreater(c_seat["tc_fire"]["taken_from_enemy_tc"]["exposure_samples"], 0)
            self.assertGreater(c_seat["casualties"]["deaths"], 0)
            self.assertGreater(c_seat["casualties"]["kills_enemy"], 0)
            self.assertEqual(c_seat["rams"]["total"], 2)
            self.assertGreater(c_seat["rams"]["with_enemy_building_damage"], 0)
            self.assertGreater(c_seat["rams"]["enemy_building_damage"]["actual"], 0)
            self.assertEqual(base["outcomes"]["seat"]["rams"]["with_enemy_building_damage"], 0)
            self.assertEqual(base["outcomes"]["seat"]["rams"]["never_ordered_without_building_damage"], 2)

            # Unresolved timeout stays explicit with empty winners.
            self.assertEqual(c_glob["status"], "timeout")
            self.assertEqual(c_glob["winners"], [])
            self.assertTrue(c_glob["unresolved_timeout"])
            self.assertEqual(c_seat["result"], "timeout")
            self.assertFalse(c_seat["won"])
            self.assertTrue(c_glob["timeout_attribution"]["primary_category"])

            # Frozen opponent (seat 2) genuinely saw the raid diverge its view, yet matched every shared-view tick.
            opp = report["directions"][d]["frozen_other_seats"]["per_seat"]["2"]
            self.assertTrue(opp["controller_unchanged"])
            self.assertIsNotNone(opp["first_view_divergence_tick"])
            self.assertGreater(opp["matching_view_ticks"], 0)
            self.assertEqual(opp["mismatched_order_ticks_on_same_view"], 0)

        # Positive deltas on raiding, ram building damage, and TC fire exposure vs idle_raiders baseline.
        delta_s = report["summary"]["outcomes"]["seat"]["delta"]
        self.assertGreater(delta_s["enemy_worker_damage"], 0)
        self.assertGreater(delta_s["rams_enemy_building_damage_actual"], 0)
        self.assertGreater(delta_s["tc_fire_taken_actual"], 0)

    def test_decisive_resign_vs_unresolved_timeout(self):
        rules = Rules.load(STANDARD_RULES)
        book = match.openings(COMBINED_BOOK)
        cfg = match.Match(teams=(1, 1, 2), terrain="open", limit_s=24, hz=2, interval=3)

        def resign_immediately(base_controller, rules_arg, terrain):
            def decide(view):
                return (Order(view.own[0].id, "resign"),) if view.own else ()
            return decide

        report = spp.pair(cfg, 7, 3, resign_immediately, spp.identity, rules=rules, book=book)
        self.assertTrue(all(report["summary"]["checks"].values()))
        seat_sum = report["summary"]["outcomes"]["seat"]
        self.assertEqual(seat_sum["losses"]["candidate"], 2)
        self.assertEqual(seat_sum["unresolved_timeouts"]["candidate"], 0)
        self.assertEqual(seat_sum["unresolved_timeouts"]["baseline"], 2)
        for d in ("forward", "reverse"):
            cand_g = report["directions"][d]["candidate"]["outcomes"]["global"]
            self.assertEqual(cand_g["status"], "win")
            self.assertEqual(cand_g["winners"], [1, 2])
            self.assertFalse(cand_g["unresolved_timeout"])
            base_g = report["directions"][d]["baseline"]["outcomes"]["global"]
            self.assertEqual(base_g["status"], "timeout")
            self.assertEqual(base_g["winners"], [])
            self.assertTrue(base_g["unresolved_timeout"])

    def test_validation_and_negative_controls(self):
        cfg = match.Match(teams=(None, None), limit_s=12, hz=2, interval=3)
        with self.assertRaises(TypeError):
            spp.pair("not_a_match", 0, 1, spp.identity, spp.identity)
        for bad_seed in (-1, True, "7"):
            with self.assertRaises(ValueError):
                spp.pair(cfg, bad_seed, 1, spp.identity, spp.identity)
        for bad_seat in (0, 3, True, "1"):
            with self.assertRaises(ValueError):
                spp.pair(cfg, 0, bad_seat, spp.identity, spp.identity)
        with self.assertRaises(TypeError):
            spp.pair(cfg, 0, 1, None, spp.identity)
        with self.assertRaises(TypeError):
            spp.pair(cfg, 0, 1, spp.identity, 123)
        with self.assertRaises(TypeError):
            spp.pair(cfg, 0, 1, spp.identity, spp.identity, rules="not_rules")
        with self.assertRaises(TypeError):
            spp.pair(cfg, 0, 1, lambda b, r, t: "not_callable", spp.identity)
        with self.assertRaises(TypeError):
            spp.pair(cfg, 0, 1, lambda b, r, t: (lambda v: ("not_an_order",)), spp.identity)

        # Negative control: corrupted setup mapping under reversal is rejected.
        fwd_w, fwd_b = match.setup(cfg, seed=1, trace=True, reverse=False)
        rev_w, rev_b = match.setup(cfg, seed=1, trace=True, reverse=True)
        book = match.openings()
        fwd_map = spp._verify_setup_mapping(fwd_w, fwd_b, cfg, book)
        rev_map = spp._verify_setup_mapping(rev_w, rev_b, cfg, book)
        bad_rev_map = deepcopy(rev_map)
        bad_rev_map["1"]["home"] = list(fwd_map["1"]["home"])
        with self.assertRaises(ValueError):
            spp._verify_mirror_mapping(fwd_map, bad_rev_map, fwd_w.grid.rows, rev_w.grid.rows)

        # Negative control: frozen other-seat controller emitting different orders on identical View raises.
        with self.assertRaises(AssertionError):
            spp._verify_frozen_other_seats(
                fwd_map, fwd_map,
                {2: [(0, "v0", "o_cand")]},
                {2: [(0, "v0", "o_base")]},
                seat=1,
            )

    def test_cli_smoke(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = spp.main([
                "--teams", "None,None", "--terrain", "open", "--seat", "1",
                "--seed", "7", "--seconds", "18", "--candidate", "append_invalid", "--baseline", "identity",
            ])
        self.assertEqual(code, 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["schema"], spp.SCHEMA)
        self.assertEqual(doc["summary"]["actions"]["seat"]["delta"]["rejected"], 1)
        self.assertTrue(all(doc["summary"]["checks"].values()))


if __name__ == "__main__":
    unittest.main()
