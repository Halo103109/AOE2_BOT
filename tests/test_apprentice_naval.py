"""Tests for deterministic naval apprentice scenarios (N02, N03, N04)."""
from __future__ import annotations

from math import hypot, isfinite
import unittest

from sim import combat
from sim.model import Order
from sim.rules import Rules
from sim.scenario import reset
from training.apprentice import naval

RULES = Rules.load()


def _actor_unit(world, out):
    seat = out["seat"]
    actor_row = next(u for u in out["scene"]["units"] if u["label"] == out["actor"])
    pos = tuple(actor_row["pos"])
    matches = [u for u in world.units.values()
               if u.owner == seat and u.pos == pos and u.kind == "galley"]
    assert len(matches) == 1
    return matches[0]


def _run_30s(i: int, variant: int, mirror: bool, policy: str):
    out = naval.make(i, variant, mirror)
    w = reset(out["scene"], rules=RULES)
    seat, home = out["seat"], out["home"]
    aid = _actor_unit(w, out).id
    far_x = 2.5 if mirror else naval.WIDTH - 2.5
    steps = int(out["scene"]["limit_s"] * out["scene"]["hz"])
    for t in range(steps):
        if w.outcome is not None:
            break
        view = w.observe(seat)
        own = {u.id: u for u in view.own}
        order = None
        if aid in own:
            au = own[aid]
            vis_ships = [c for c in view.visible if c.owner != seat and c.kind != "castle"]
            if policy == "home" and t == 0:
                order = Order(aid, "move", point=home)
            elif policy == "home_guard":
                if t == 0:
                    order = Order(aid, "move", point=home)
                elif au.order.verb == "idle" and hypot(au.pos[0] - home[0], au.pos[1] - home[1]) < 1.0:
                    order = Order(aid, "guard")
            elif policy == "chase_right" and vis_ships:
                target = max(vis_ships, key=lambda c: -c.pos[0] if mirror else c.pos[0])
                order = Order(aid, "attack", target=target.id)
            elif policy == "chase_left" and vis_ships:
                target = min(vis_ships, key=lambda c: -c.pos[0] if mirror else c.pos[0])
                order = Order(aid, "attack", target=target.id)
            elif policy == "attack_nearest" and vis_ships:
                target = min(vis_ships, key=lambda c: hypot(c.pos[0] - au.pos[0], c.pos[1] - au.pos[1]))
                order = Order(aid, "attack", target=target.id)
            elif policy == "break_south" and t == 0:
                order = Order(aid, "move", point=(far_x, 16.5))
            elif policy == "break_north" and t == 0:
                order = Order(aid, "move", point=(far_x, 7.25))
        w.step({seat: [order]} if order else None)
    alive = aid in w.units
    return {
        "alive": alive,
        "hp": w.units[aid].hp if alive else 0,
        "pos": w.units[aid].pos if alive else None,
        "foe_kills": sum(c for (owner, _), c in w.losses.items() if owner != seat),
        "own_losses": sum(c for (owner, _), c in w.losses.items() if owner == seat),
    }


class ApprenticeNavalTest(unittest.TestCase):
    def test_contract_and_input_validation(self):
        out = naval.make(0)
        self.assertEqual(set(out), {"scene", "home", "seat", "actor", "tags"})
        scene = out["scene"]
        self.assertEqual(scene["schema"], "sim.scenario.v1")
        self.assertEqual(scene["hz"], 4)
        self.assertEqual(scene["limit_s"], 30.0)
        self.assertIsInstance(out["home"], tuple)
        self.assertEqual(len(out["home"]), 2)
        self.assertTrue(all(isinstance(v, float) and isfinite(v) for v in out["home"]))
        self.assertIsInstance(out["seat"], int)
        self.assertIn(out["seat"], {s["id"] for s in scene["slots"]})
        self.assertIsInstance(out["actor"], str)
        self.assertIsInstance(out["tags"], list)
        self.assertTrue(out["tags"] and all(isinstance(t, str) for t in out["tags"]))

        for bad in ((-1, 0, False), (True, 0, False), (1.0, 0, False), ("0", 0, False),
                    (0, -1, False), (0, 4, False), (0, True, False),
                    (0, 0, 1), (0, 0, "false")):
            with self.assertRaises(ValueError):
                naval.make(*bad)

    def test_first_20_groups_reset_control_and_invariants(self):
        actor_positions = {0: set(), 1: set(), 2: set()}
        seen_seats = set()
        for i in range(20):
            for variant in range(4):
                for mirror in (False, True):
                    out = naval.make(i, variant, mirror)
                    self.assertEqual(set(out), {"scene", "home", "seat", "actor", "tags"})
                    scene = out["scene"]
                    self.assertEqual(scene["hz"], 4)
                    self.assertEqual(scene["limit_s"], 30.0)

                    # Actor must not receive an automatic attack (or any) starting order.
                    self.assertFalse(any(o["actor"] == out["actor"] for o in scene["orders"]))

                    w = reset(scene, rules=RULES)
                    seat = out["seat"]
                    seen_seats.add(seat)
                    actor = _actor_unit(w, out)
                    actor_spec = w.spec(actor)
                    self.assertEqual(actor.kind, "galley")
                    self.assertEqual(actor.order.verb, "idle")
                    self.assertTrue(w.grid.allows(actor.pos, "water"))
                    self.assertTrue(w.grid.allows(out["home"], "water"))
                    self.assertTrue(w.grid.route(actor.pos, out["home"], "water", 0.0))

                    if not mirror and variant == 0:
                        actor_positions[i % 3].add(actor.pos)

                    units = list(w.units.values())
                    for a in range(len(units)):
                        for b in range(a + 1, len(units)):
                            ua, ub = units[a], units[b]
                            sa, sb = w.spec(ua), w.spec(ub)
                            if not sa.footprint and not sb.footprint:
                                gap = hypot(ua.x - ub.x, ua.y - ub.y)
                                self.assertGreaterEqual(gap, sa.radius + sb.radius + 0.05)

                    for u in units:
                        sp = w.spec(u)
                        if sp.medium == "water" and not sp.footprint and u.id != actor.id:
                            self.assertTrue(w.grid.route(actor.pos, u.pos, "water", 0.5))

                    all_enemies = [u for u in units if u.owner != seat]
                    visible_ids = w.players[seat].visible
                    in_range = [u for u in all_enemies
                                if u.id in visible_ids and combat.can_fire(actor, u, actor_spec, w.spec(u))]
                    hidden = [u for u in all_enemies if u.id not in visible_ids]
                    if "in_range" in out["tags"]:
                        self.assertTrue(in_range)
                    else:
                        self.assertEqual(in_range, [])
                    if variant == 2:
                        self.assertTrue(hidden)
                    else:
                        self.assertEqual(hidden, [])

                    # Actor can be immediately controlled without rejection.
                    receipts = w.issue({seat: [Order(actor.id, "move", point=out["home"])]})
                    self.assertEqual(receipts, ((seat, actor.id, ""),))

        self.assertGreaterEqual(len(seen_seats), 3)
        for family, positions in actor_positions.items():
            self.assertGreaterEqual(len(positions), 4, f"family {family} lacks continuous variation")

    def test_mirror_symmetry_and_evolution(self):
        for i in (0, 1, 2, 3, 4, 5, 11, 14):
            for variant in range(4):
                base = naval.make(i, variant, False)
                mir = naval.make(i, variant, True)
                self.assertEqual(base["seat"], mir["seat"])
                self.assertEqual(base["actor"], mir["actor"])
                self.assertEqual(base["tags"], mir["tags"])
                self.assertEqual(base["scene"]["seed"], mir["scene"]["seed"])
                self.assertEqual(mir["home"], (naval.WIDTH - base["home"][0], base["home"][1]))
                self.assertEqual(mir["scene"]["map"], [r[::-1] for r in base["scene"]["map"]])
                for s0, s1 in zip(base["scene"]["slots"], mir["scene"]["slots"]):
                    self.assertEqual(s0["id"], s1["id"])
                    self.assertEqual(s0["team"], s1["team"])
                    self.assertEqual(s0["facing"], -s1["facing"])
                for u0, u1 in zip(base["scene"]["units"], mir["scene"]["units"]):
                    self.assertEqual(u0["label"], u1["label"])
                    self.assertEqual(u0["owner"], u1["owner"])
                    self.assertEqual(u0["kind"], u1["kind"])
                    self.assertEqual(u0.get("hp"), u1.get("hp"))
                    self.assertEqual(u1["pos"], [naval.WIDTH - u0["pos"][0], u0["pos"][1]])
                for o0, o1 in zip(base["scene"]["orders"], mir["scene"]["orders"]):
                    self.assertEqual(o0["owner"], o1["owner"])
                    self.assertEqual(o0["actor"], o1["actor"])
                    self.assertEqual(o0["verb"], o1["verb"])
                    if "point" in o0:
                        self.assertEqual(o1["point"], [naval.WIDTH - o0["point"][0], o0["point"][1]])

        # Mirrored 30s simulation equivalence across all three families and all variants.
        for i in (0, 1, 2):
            for variant in range(4):
                r0 = _run_30s(i, variant, False, "home")
                r1 = _run_30s(i, variant, True, "home")
                self.assertEqual(r0["alive"], r1["alive"])
                self.assertEqual(r0["hp"], r1["hp"])
                self.assertEqual(r0["foe_kills"], r1["foe_kills"])
                self.assertEqual(r0["own_losses"], r1["own_losses"])
                if r0["alive"]:
                    self.assertAlmostEqual(naval.WIDTH - r0["pos"][0], r1["pos"][0], places=6)
                    self.assertAlmostEqual(r0["pos"][1], r1["pos"][1], places=6)

    def test_seat_visibility_and_hidden_enemies(self):
        # N02: enemies visible on both sides of actor; v=2 hides shore fort while matching v=0 visible count.
        for i in (0, 3):
            for mirror in (False, True):
                vis_counts = {}
                for v in range(4):
                    out = naval.make(i, v, mirror)
                    w = reset(out["scene"], rules=RULES)
                    view = w.observe(out["seat"])
                    actor = _actor_unit(w, out)
                    vis_foes = [c for c in view.visible if c.owner != out["seat"]]
                    vis_counts[v] = len(vis_foes)
                    left = [c for c in vis_foes if c.pos[0] < actor.x]
                    right = [c for c in vis_foes if c.pos[0] > actor.x]
                    self.assertTrue(left and right)
                self.assertEqual(vis_counts[0], 2)
                self.assertEqual(vis_counts[1], 3)
                self.assertEqual(vis_counts[2], 2)
                self.assertEqual(vis_counts[3], 3)

        # N03 v=2: only 1 vanguard enemy visible initially, 2 hidden behind it.
        out = naval.make(1, 2, False)
        w = reset(out["scene"], rules=RULES)
        vis_foes = [c for c in w.observe(out["seat"]).visible if c.owner != out["seat"]]
        self.assertEqual(len(vis_foes), 1)

        # N04 v=1 vs v=2: identical visible contacts at t=0 from actor's seat, but v=2 hides 2 ambushers.
        for i in (2, 5):
            o1, o2 = naval.make(i, 1, False), naval.make(i, 2, False)
            w1, w2 = reset(o1["scene"], rules=RULES), reset(o2["scene"], rules=RULES)
            v1 = [(c.kind, c.pos) for c in w1.observe(o1["seat"]).visible if c.owner != o1["seat"]]
            v2 = [(c.kind, c.pos) for c in w2.observe(o2["seat"]).visible if c.owner != o2["seat"]]
            self.assertEqual(v1, v2)
            self.assertEqual(len(v1), 2)
            self.assertEqual(sum(1 for u in w2.units.values() if u.owner != o2["seat"]), 4)

    def test_reset_and_evolution_determinism(self):
        for i, v, m in ((0, 1, False), (1, 0, True), (2, 2, False), (5, 3, True)):
            a = naval.make(i, v, m)
            b = naval.make(i, v, m)
            self.assertEqual(a, b)
            wa = reset(a["scene"], rules=RULES)
            wb = reset(b["scene"], rules=RULES)
            self.assertEqual(wa.checksum(), wb.checksum())
            seat = a["seat"]
            aid_a, aid_b = _actor_unit(wa, a).id, _actor_unit(wb, b).id
            wa.step({seat: [Order(aid_a, "move", point=a["home"])]})
            wb.step({seat: [Order(aid_b, "move", point=b["home"])]})
            for _ in range(119):
                wa.step()
                wb.step()
            self.assertEqual(wa.checksum(), wb.checksum())
            self.assertEqual(wa.result(), wb.result())

    def test_30s_tactical_contrasts(self):
        # N02 (i=0): safe chase vs visible fort vs hidden fort vs in-range fort.
        self.assertTrue(_run_30s(0, 0, False, "chase_right")["alive"])
        self.assertEqual(_run_30s(0, 0, False, "chase_right")["foe_kills"], 1)
        self.assertTrue(_run_30s(0, 0, False, "chase_left")["alive"])
        self.assertEqual(_run_30s(0, 0, False, "chase_left")["foe_kills"], 1)

        for v in (1, 3):
            self.assertFalse(_run_30s(0, v, False, "chase_right")["alive"])
            self.assertTrue(_run_30s(0, v, False, "chase_left")["alive"])
            self.assertTrue(_run_30s(0, v, False, "home")["alive"])
        self.assertTrue(_run_30s(0, 2, False, "idle")["alive"])
        self.assertFalse(_run_30s(0, 2, False, "chase_right")["alive"])
        self.assertTrue(_run_30s(0, 2, False, "chase_left")["alive"])

        # N03 (i=1, 4): outnumbered rally vs rallied counter vs hidden reinforce.
        for idx in (1, 4):
            self.assertFalse(_run_30s(idx, 0, False, "attack_nearest")["alive"])
            rallied = _run_30s(idx, 0, False, "home_guard")
            self.assertTrue(rallied["alive"])
            self.assertGreaterEqual(rallied["foe_kills"], 2)
            counter = _run_30s(idx, 1, False, "attack_nearest")
            self.assertTrue(counter["alive"])
            self.assertEqual(counter["foe_kills"], 2)
            self.assertFalse(_run_30s(idx, 2, False, "attack_nearest")["alive"])
            self.assertTrue(_run_30s(idx, 2, False, "home")["alive"])

        # N04 (i=2 south_gap, i=5 north_gap): sealed vs wing gap vs hidden ambush vs allied breakout.
        for idx, open_pol, shut_pol in ((2, "break_south", "break_north"),
                                        (5, "break_north", "break_south")):
            self.assertTrue(_run_30s(idx, 0, False, "home")["alive"])
            self.assertFalse(_run_30s(idx, 0, False, open_pol)["alive"])
            self.assertFalse(_run_30s(idx, 0, False, shut_pol)["alive"])

            escaped = _run_30s(idx, 1, False, open_pol)
            self.assertTrue(escaped["alive"])
            self.assertEqual(escaped["hp"], 110)
            self.assertGreater(escaped["pos"][0], 25.0)
            self.assertFalse(_run_30s(idx, 1, False, shut_pol)["alive"])

            self.assertTrue(_run_30s(idx, 2, False, "home")["alive"])
            self.assertFalse(_run_30s(idx, 2, False, open_pol)["alive"])

            breakout = _run_30s(idx, 3, False, "attack_nearest")
            self.assertTrue(breakout["alive"])
            self.assertGreaterEqual(breakout["foe_kills"], 1)


if __name__ == "__main__":
    unittest.main()
