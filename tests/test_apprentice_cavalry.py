"""Tests for deterministic apprentice cavalry raid scenarios (L02, L03, L04)."""
from __future__ import annotations

from copy import deepcopy
from math import hypot
import unittest

from sim.combat import can_fire
from sim.model import Order
from sim.rules import Rules
from sim.scenario import reset
from training.apprentice.cavalry import ACTOR, HEIGHT, SEAT, WIDTH, make


def _uid_labels(scene: dict) -> dict[int, str]:
    seq: dict[int, int] = {}
    out: dict[int, str] = {}
    for row in scene["units"]:
        owner = row["owner"]
        idx = seq.get(owner, 1)
        out[(owner << 32) + idx] = row["label"]
        seq[owner] = idx + 1
    return out


def _actor_unit(w, seat: int):
    return next(u for u in w.units.values() if u.owner == seat and u.kind == "knight")


def _run_30s(task: dict, policy: str, rules: Rules) -> dict:
    w = reset(task["scene"], rules=rules)
    seat = task["seat"]
    labels = _uid_labels(task["scene"])
    init_hp = _actor_unit(w, seat).hp
    for step in range(120):
        if w.outcome is not None:
            break
        knight = next((u for u in w.units.values() if u.owner == seat and u.kind == "knight"), None)
        intents = None
        if knight is not None and step % 4 == 0:
            view = w.observe(seat)
            vills = [c for c in view.visible if c.kind == "villager"]
            if policy == "home":
                intents = {seat: [Order(knight.id, "move", point=task["home"])]}
            elif policy == "raid_first" and vills:
                tgt = min(vills, key=lambda c: labels[w.players[seat].identities[c.id]])
                intents = {seat: [Order(knight.id, "attack", target=tgt.id)]}
            elif policy == "raid_last" and vills:
                tgt = max(vills, key=lambda c: labels[w.players[seat].identities[c.id]])
                intents = {seat: [Order(knight.id, "attack", target=tgt.id)]}
        w.step(intents)
    knight = next((u for u in w.units.values() if u.owner == seat and u.kind == "knight"), None)
    return {
        "hp": knight.hp if knight is not None else 0,
        "init_hp": init_hp,
        "vill_kills": w.losses[2, "villager"],
        "enemy_kills": sum(cnt for (owner, _), cnt in w.losses.items() if owner == 2),
        "time": w.time,
        "status": w.result()["status"],
        "checksum": w.checksum(),
    }


class ApprenticeCavalryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def test_contract_and_input_validation(self):
        task = make(0, 0, False)
        self.assertEqual(set(task.keys()), {"scene", "home", "seat", "actor", "tags"})
        scene = task["scene"]
        self.assertEqual(scene["schema"], "sim.scenario.v1")
        self.assertEqual(scene["hz"], 4)
        self.assertEqual(scene["limit_s"], 30)
        self.assertEqual(scene["map"], {"width": WIDTH, "height": HEIGHT})
        self.assertEqual(task["seat"], SEAT)
        self.assertEqual(task["actor"], ACTOR)
        self.assertIsInstance(task["home"], tuple)
        self.assertEqual(len(task["home"]), 2)
        self.assertTrue(all(isinstance(c, float) for c in task["home"]))
        self.assertIsInstance(task["tags"], list)
        self.assertTrue(all(isinstance(t, str) and t for t in task["tags"]))

        # Fresh copy returned on each call.
        snap = deepcopy(task)
        task["tags"].append("mutated")
        task["scene"]["orders"].clear()
        self.assertEqual(make(0, 0, False), snap)

        for bad_i in (-1, True, 1.5, "0"):
            with self.assertRaises(ValueError):
                make(bad_i)
        for bad_v in (-1, 4, False, "1"):
            with self.assertRaises(ValueError):
                make(0, bad_v)
        for bad_m in (0, 1, "false", None):
            with self.assertRaises(ValueError):
                make(0, 0, bad_m)

    def test_first_20_groups_variants_and_mirrors_reset_and_control(self):
        checked = 0
        for i in range(20):
            for variant in range(4):
                for mirror in (False, True):
                    task = make(i, variant, mirror)
                    scene = task["scene"]
                    self.assertEqual(set(task.keys()), {"scene", "home", "seat", "actor", "tags"})
                    self.assertFalse(any(o["actor"] == task["actor"] for o in scene["orders"]))

                    w = reset(scene, rules=self.rules)
                    rejected = [ev for ev in w.events if ev["event"] == "rejected"]
                    self.assertEqual(rejected, [], f"rejected start order at {(i, variant, mirror)}")
                    self.assertTrue(w.grid.allows(task["home"], "land"))

                    # Verify medium, bounds, and zero overlaps among mobile units.
                    mobiles = [u for u in w.units.values() if not w.spec(u).footprint]
                    for u in mobiles:
                        self.assertEqual(w.spec(u).medium, "land")
                        self.assertTrue(w.grid.allows(u.pos, "land"))
                    for a_idx in range(len(mobiles)):
                        for b_idx in range(a_idx + 1, len(mobiles)):
                            a, b = mobiles[a_idx], mobiles[b_idx]
                            gap = hypot(a.x - b.x, a.y - b.y)
                            min_gap = w.spec(a).radius + w.spec(b).radius + 0.05
                            self.assertGreaterEqual(gap, min_gap, f"overlap at {(i, variant, mirror)}")

                    # Verify actor is unique knight on seat and accepts move and attack orders.
                    seat = task["seat"]
                    knights = [u for u in w.units.values() if u.owner == seat and u.kind == "knight"]
                    self.assertEqual(len(knights), 1)
                    knight = knights[0]
                    rec_move = w.issue({seat: [Order(knight.id, "move", point=task["home"])]})
                    self.assertEqual(rec_move, ((seat, knight.id, ""),))

                    view = w.observe(seat)
                    self.assertGreater(len(view.visible), 0)
                    first_target = view.visible[0]
                    rec_atk = w.issue({seat: [Order(knight.id, "attack", target=first_target.id)]})
                    self.assertEqual(rec_atk, ((seat, knight.id, ""),))
                    checked += 1
        self.assertEqual(checked, 160)

    def test_mirror_symmetry_and_seat_vision(self):
        for i in (0, 1, 2, 3, 4, 7, 13, 19):
            for variant in range(4):
                left = make(i, variant, False)
                right = make(i, variant, True)
                self.assertEqual(left["seat"], right["seat"])
                self.assertEqual(left["actor"], right["actor"])
                self.assertEqual(left["tags"], right["tags"])
                self.assertEqual((WIDTH - left["home"][0], left["home"][1]), right["home"])

                sl, sr = left["scene"], right["scene"]
                self.assertEqual(sl["seed"], sr["seed"])
                self.assertEqual(
                    [(s["id"], s["age"], -s["facing"]) for s in sl["slots"]],
                    [(s["id"], s["age"], s["facing"]) for s in sr["slots"]],
                )
                for ul, ur in zip(sl["units"], sr["units"], strict=True):
                    self.assertEqual(ul["label"], ur["label"])
                    self.assertEqual(ul["owner"], ur["owner"])
                    self.assertEqual(ul["kind"], ur["kind"])
                    self.assertEqual((WIDTH - ul["pos"][0], ul["pos"][1]), ur["pos"])
                for nl, nr in zip(sl["nodes"], sr["nodes"], strict=True):
                    self.assertEqual(nl["label"], nr["label"])
                    self.assertEqual(nl["kind"], nr["kind"])
                    self.assertEqual((WIDTH - nl["pos"][0], nl["pos"][1]), nr["pos"])
                for ol, or_ in zip(sl["orders"], sr["orders"], strict=True):
                    self.assertEqual(ol["owner"], or_["owner"])
                    self.assertEqual(ol["actor"], or_["actor"])
                    self.assertEqual(ol["verb"], or_["verb"])
                    self.assertEqual(ol.get("target"), or_.get("target"))
                    if "point" in ol:
                        self.assertEqual((WIDTH - ol["point"][0], ol["point"][1]), or_["point"])

                wl = reset(sl, rules=self.rules)
                wr = reset(sr, rules=self.rules)
                vl, vr = wl.observe(SEAT), wr.observe(SEAT)
                self.assertEqual(
                    sorted((c.kind, round(WIDTH - c.pos[0], 6), round(c.pos[1], 6)) for c in vl.visible),
                    sorted((c.kind, round(c.pos[0], 6), round(c.pos[1], 6)) for c in vr.visible),
                )

    def test_vision_hidden_enemies_range_and_diversity(self):
        vis_vill_count = 0
        vis_spear_count = 0
        hidden_threat_count = 0
        in_fire_count = 0
        out_fire_count = 0
        knight_positions = set()

        for i in range(20):
            base_bldg = make(i, 0, False)["scene"]["units"][0]["pos"]
            for variant in range(4):
                task = make(i, variant, False)
                self.assertEqual(task["scene"]["units"][0]["pos"], base_bldg)
                w = reset(task["scene"], rules=self.rules)
                view = w.observe(SEAT)
                knight = _actor_unit(w, SEAT)
                knight_positions.add((i, variant, knight.pos))

                vis_ids = {w.players[SEAT].identities[c.id] for c in view.visible}
                enemies = [u for u in w.units.values() if u.owner != SEAT]
                vis_enemies = [u for u in enemies if u.id in vis_ids]
                hid_enemies = [u for u in enemies if u.id not in vis_ids]

                if any(u.kind == "villager" for u in vis_enemies):
                    vis_vill_count += 1
                if any(u.kind in ("spearman", "pikeman") for u in vis_enemies):
                    vis_spear_count += 1

                hid_threat = [
                    u for u in hid_enemies
                    if (not w.spec(u).footprint and w.spec(u).group != "worker")
                    or (w.spec(u).footprint and w.spec(u).attack > 0
                        and (not w.spec(u).needs_crew or u.capacity_used > 0))
                ]
                if hid_threat:
                    hidden_threat_count += 1
                if "hidden_enemy" in task["tags"]:
                    self.assertTrue(hid_threat, f"expected hidden threat at {(i, variant)}")

                if "two_sided" in task["tags"]:
                    above = [u for u in vis_enemies if u.y > knight.y + 0.5]
                    below = [u for u in vis_enemies if u.y < knight.y - 0.5]
                    self.assertTrue(above and below, f"expected two-sided visible targets at {(i, variant)}")

                under_fire = any(
                    can_fire(u, knight, w.spec(u), w.spec(knight))
                    for u in enemies if w.spec(u).reach >= 2
                )
                if under_fire:
                    in_fire_count += 1
                else:
                    out_fire_count += 1
                if "out_of_range" in task["tags"]:
                    self.assertFalse(under_fire, f"unexpected fire in range at {(i, variant)}")

        self.assertEqual(vis_vill_count, 80)
        self.assertGreaterEqual(vis_spear_count, 28)
        self.assertGreater(hidden_threat_count, 0)
        self.assertLess(hidden_threat_count, 80)
        self.assertGreater(in_fire_count, 0)
        self.assertGreater(out_fire_count, 0)
        # Continuous perturbation across groups of the same family.
        same_family_positions = {
            make(i, 0, False)["scene"]["units"][1]["pos"] for i in (0, 5, 10, 15)
        }
        self.assertEqual(len(same_family_positions), 4)

    def test_reset_and_rollout_determinism(self):
        for args in ((2, 0, False), (1, 1, True)):
            t1 = make(*args)
            t2 = make(*args)
            self.assertEqual(t1, t2)
            w1 = reset(t1["scene"], rules=self.rules)
            w2 = reset(t2["scene"], rules=self.rules)
            self.assertEqual(w1.checksum(), w2.checksum())
            r1 = _run_30s(t1, "raid_last", self.rules)
            r2 = _run_30s(t2, "raid_last", self.rules)
            self.assertEqual(r1, r2)
            self.assertEqual(r1["time"], 30.0)
            self.assertEqual(r1["status"], "timeout")

    def test_30s_simulations_show_tactical_differences_and_mirror_equivalence(self):
        # Family 2 (TC lure): bait into garrisoned TC kills knight; empty TC or outer flank stays alive.
        tc_lure_bait = _run_30s(make(2, 0, False), "raid_first", self.rules)
        tc_lure_outer = _run_30s(make(2, 0, False), "raid_last", self.rules)
        tc_empty_bait = _run_30s(make(2, 1, False), "raid_first", self.rules)
        self.assertEqual(tc_lure_bait["hp"], 0)
        self.assertEqual(tc_lure_outer["hp"], 100)
        self.assertGreaterEqual(tc_lure_outer["vill_kills"], 1)
        self.assertEqual(tc_empty_bait["hp"], 100)
        self.assertGreaterEqual(tc_empty_bait["vill_kills"], 1)

        # Family 0 (infantry screen): militia screen vs spear screen vs allied crossbow handoff.
        militia_raid = _run_30s(make(0, 0, False), "raid_first", self.rules)
        spear_raid = _run_30s(make(0, 1, False), "raid_first", self.rules)
        allied_pull = _run_30s(make(0, 3, False), "home", self.rules)
        self.assertGreater(militia_raid["hp"], 0)
        self.assertGreaterEqual(militia_raid["vill_kills"], 1)
        self.assertEqual(spear_raid["hp"], 0)
        self.assertEqual(allied_pull["hp"], 100)
        self.assertGreaterEqual(allied_pull["enemy_kills"], 2)

        # Family 3 (solo worker vs hidden tower guard).
        solo_safe = _run_30s(make(3, 0, False), "raid_last", self.rules)
        solo_tower = _run_30s(make(3, 2, False), "raid_last", self.rules)
        self.assertEqual(solo_safe["hp"], 100)
        self.assertLess(solo_tower["hp"], 100)
        self.assertGreaterEqual(solo_tower["vill_kills"], 1)

        # Family 4 (injured knight in TC fire range): retreat survives, diving dies.
        in_range_home = _run_30s(make(4, 3, False), "home", self.rules)
        in_range_dive = _run_30s(make(4, 3, False), "raid_first", self.rules)
        self.assertGreater(in_range_home["hp"], 0)
        self.assertEqual(in_range_dive["hp"], 0)

        # Mirror equivalence across 30s simulations.
        for args, pol in (((2, 0), "raid_last"), ((0, 3), "home"), ((3, 2), "raid_last")):
            r_l = _run_30s(make(args[0], args[1], False), pol, self.rules)
            r_r = _run_30s(make(args[0], args[1], True), pol, self.rules)
            self.assertEqual(
                (r_l["hp"], r_l["vill_kills"], r_l["enemy_kills"], r_l["time"]),
                (r_r["hp"], r_r["vill_kills"], r_r["enemy_kills"], r_r["time"]),
            )


if __name__ == "__main__":
    unittest.main()
