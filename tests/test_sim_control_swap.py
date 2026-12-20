"""Offline A/B, swap, fallback, slot-swap and interface-boundary tests for sim_control_swap."""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from sim import Order, Rules, Slot, World
from sim.economy import audit
from sim.map import Grid
from tools.command_control import CommandControl
from tools import sim_control_swap as swap

COMPARE_KEYS = (
    "danger_time_s", "known_danger_time_s", "hp_lost", "final_hp", "survived",
    "strikes", "damage_dealt", "bait_killed", "accepted_squad", "accepted_queue",
    "fallback_guards", "rejected", "cancelled", "unknown", "revoked", "released",
    "fallback_reasons", "max_orders_per_actor_tick", "post_loss_pursuit_ticks",
    "queued", "trained", "production_spent", "duplicate_payments",
)


class ControlSwapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def _assert_common_invariants(self, r: dict):
        self.assertLessEqual(r["max_orders_per_actor_tick"], 1)
        self.assertEqual(r["post_loss_pursuit_ticks"], 0)
        self.assertEqual(r["duplicate_payments"], 0)
        self.assertEqual(r["production_spent"][1:], (0, 0, 0))
        self.assertEqual(r["production_spent"][0], r["queued"] * self.rules.types["villager"].cost[0])

    def test_no_threat_both_controllers_attack_and_kill_bait(self):
        prep = swap.prepare_raid("none", rules=self.rules)
        blind = swap.run_case(prep, "none_blind", initial="blind")
        cautious = swap.run_case(prep, "none_cautious", initial="cautious")
        self.assertEqual(blind["start_checksum"], cautious["start_checksum"])
        self.assertEqual(blind["first_view_digest"], cautious["first_view_digest"])
        for r in (blind, cautious):
            self._assert_common_invariants(r)
            self.assertEqual(r["danger_time_s"], 0.0)
            self.assertEqual(r["hp_lost"], 0.0)
            self.assertTrue(r["survived"])
            self.assertEqual(r["strikes"], 3)
            self.assertEqual(r["damage_dealt"], 25.0)
            self.assertTrue(r["bait_killed"])
            self.assertEqual(r["queued"], 2)
            self.assertEqual(r["trained"], 1)
            self.assertEqual(r["production_spent"], (100, 0, 0, 0))

    def test_known_town_center_and_coastal_castle_ab(self):
        for threat in ("town_center", "castle"):
            with self.subTest(threat=threat):
                prep = swap.prepare_raid(threat, rules=self.rules)
                blind = swap.run_case(prep, f"{threat}_blind", initial="blind")
                cautious = swap.run_case(prep, f"{threat}_cautious", initial="cautious")
                self.assertEqual(blind["start_checksum"], cautious["start_checksum"])
                self.assertEqual(blind["first_view_digest"], cautious["first_view_digest"])
                for r in (blind, cautious):
                    self._assert_common_invariants(r)
                    self.assertEqual(r["queued"], 2)
                    self.assertEqual(r["trained"], 1)
                    self.assertEqual(r["production_spent"], (100, 0, 0, 0))
                self.assertGreater(blind["danger_time_s"], 0.0)
                self.assertEqual(blind["known_danger_time_s"], blind["danger_time_s"])
                self.assertEqual(blind["hp_lost"], 100.0)
                self.assertFalse(blind["survived"])
                # Cautious actively lands a strike before braking outside known danger.
                self.assertGreaterEqual(cautious["strikes"], 1)
                self.assertEqual(cautious["danger_time_s"], 0.0)
                self.assertEqual(cautious["known_danger_time_s"], 0.0)
                self.assertEqual(cautious["hp_lost"], 0.0)
                self.assertTrue(cautious["survived"])

    def test_mid_battle_swap_early_and_late_under_fire(self):
        for threat in ("town_center", "castle"):
            prep = swap.prepare_raid(threat, rules=self.rules)
            early = swap.run_case(prep, f"{threat}_swap_28", initial="blind", swap_tick=28, swap_to="cautious")
            self._assert_common_invariants(early)
            self.assertEqual(early["strikes"], 1)
            self.assertEqual(early["danger_time_s"], 0.0)
            self.assertEqual(early["hp_lost"], 0.0)
            self.assertTrue(early["survived"])
            self.assertEqual(early["fallback_guards"], 1)
            self.assertEqual(early["fallback_reasons"], ("revoked", "hold"))
            self.assertEqual(early["production_spent"], (100, 0, 0, 0))
            self.assertEqual(early["trained"], 1)

        # Late swap under active TC fire: extracts alive with much less exposure and HP loss.
        tc_prep = swap.prepare_raid("town_center", rules=self.rules)
        blind = swap.run_case(tc_prep, "tc_blind", initial="blind")
        late = swap.run_case(tc_prep, "tc_swap_42", initial="blind", swap_tick=42, swap_to="cautious")
        self._assert_common_invariants(late)
        self.assertTrue(late["survived"])
        self.assertGreater(late["danger_time_s"], 0.0)
        self.assertLess(late["danger_time_s"], blind["danger_time_s"])
        self.assertLess(late["hp_lost"], blind["hp_lost"])
        self.assertEqual(late["fallback_guards"], 1)
        self.assertEqual(late["production_spent"], blind["production_spent"])

    def test_failure_fallbacks_and_independent_production(self):
        prep = swap.prepare_raid("town_center", rules=self.rules)

        ttl_out = swap.run_case(prep, "ttl_out", initial="blind", squad_ttl=16)
        self._assert_common_invariants(ttl_out)
        self.assertEqual(ttl_out["danger_time_s"], 0.0)
        self.assertEqual(ttl_out["hp_lost"], 0.0)
        self.assertEqual(ttl_out["fallback_guards"], 1)
        self.assertEqual(ttl_out["fallback_reasons"], ("timeout", "hold"))
        self.assertEqual(ttl_out["production_spent"], (100, 0, 0, 0))
        self.assertEqual(ttl_out["trained"], 1)

        crash_hold = swap.run_case(prep, "crash_hold", initial="blind", fault="crash", fault_tick=28)
        self._assert_common_invariants(crash_hold)
        self.assertEqual(crash_hold["danger_time_s"], 0.0)
        self.assertEqual(crash_hold["hp_lost"], 0.0)
        self.assertEqual(crash_hold["fallback_guards"], 1)
        self.assertEqual(crash_hold["fallback_reasons"], ("revoked", "hold"))
        self.assertEqual(crash_hold["production_spent"], (100, 0, 0, 0))

        crash_rec = swap.run_case(prep, "crash_rec", initial="blind", fault="crash", fault_tick=28, recover_to="cautious")
        self._assert_common_invariants(crash_rec)
        self.assertTrue(crash_rec["survived"])
        self.assertEqual(crash_rec["danger_time_s"], 0.0)
        self.assertGreater(crash_rec["accepted_squad"], crash_hold["accepted_squad"])
        self.assertEqual(crash_rec["production_spent"], (100, 0, 0, 0))

        bad_hold = swap.run_case(prep, "bad_hold", initial="blind", fault="bad_order", fault_tick=28)
        self._assert_common_invariants(bad_hold)
        self.assertEqual(bad_hold["rejected"], 1)
        self.assertEqual(bad_hold["fallback_guards"], 1)
        self.assertEqual(bad_hold["fallback_reasons"], ("dispatch_failed", "hold"))
        self.assertEqual(bad_hold["production_spent"], (100, 0, 0, 0))

        bad_rec = swap.run_case(prep, "bad_rec", initial="blind", fault="bad_order", fault_tick=28, recover_to="cautious")
        self._assert_common_invariants(bad_rec)
        self.assertTrue(bad_rec["survived"])
        self.assertEqual(bad_rec["danger_time_s"], 0.0)
        self.assertEqual(bad_rec["rejected"], 1)
        self.assertGreater(bad_rec["accepted_squad"], bad_hold["accepted_squad"])

        # Independent queue TTL expiry preserves paid villager while squad keeps running normally.
        q_exp = swap.run_case(prep, "queue_ttl", initial="cautious", queue_ttl=4)
        self._assert_common_invariants(q_exp)
        self.assertEqual(q_exp["queued"], 1)
        self.assertEqual(q_exp["trained"], 1)
        self.assertEqual(q_exp["production_spent"], (50, 0, 0, 0))
        self.assertEqual(q_exp["fallback_reasons"], ("timeout", "preserve_queue"))
        self.assertEqual(q_exp["fallback_guards"], 0)
        self.assertEqual(q_exp["danger_time_s"], 0.0)

    def test_slot_id_swap_invariance(self):
        base = swap.default_suite(slots=(2, 7), seed=11, hz=4)
        swapped = swap.default_suite(slots=(7, 2), seed=11, hz=4)
        self.assertEqual(len(base), len(swapped))
        for a, b in zip(base, swapped):
            self.assertEqual(a["case"], b["case"])
            self.assertNotEqual(a["slots"], b["slots"])
            for k in COMPARE_KEYS:
                self.assertEqual(a[k], b[k], msg=f"{a['case']} mismatch on {k}")

        # Non-default slot pair (5, 11) vs (11, 5) on coastal castle swap.
        p1 = swap.prepare_raid("castle", slots=(5, 11), seed=7, rules=self.rules)
        p2 = swap.prepare_raid("castle", slots=(11, 5), seed=7, rules=self.rules)
        r1 = swap.run_case(p1, "swap_5_11", initial="blind", swap_tick=28, swap_to="cautious")
        r2 = swap.run_case(p2, "swap_11_5", initial="blind", swap_tick=28, swap_to="cautious")
        for k in COMPARE_KEYS:
            self.assertEqual(r1[k], r2[k], msg=f"slot pair mismatch on {k}")

    def test_multi_seed_multi_hz_and_spatial_mirror(self):
        for seed in (1, 11, 42):
            prep = swap.prepare_raid("town_center", seed=seed, rules=self.rules)
            cautious = swap.run_case(prep, f"s{seed}", initial="cautious")
            self._assert_common_invariants(cautious)
            self.assertEqual(cautious["danger_time_s"], 0.0)
            self.assertTrue(cautious["survived"])

        # Spatial mirror (left-to-right vs right-to-left) keeps outcomes invariant.
        left = swap.prepare_raid("castle", mirrored=False, rules=self.rules)
        right = swap.prepare_raid("castle", mirrored=True, rules=self.rules)
        for mode in ("blind", "cautious"):
            rl = swap.run_case(left, f"L_{mode}", initial=mode)
            rr = swap.run_case(right, f"R_{mode}", initial=mode)
            for k in COMPARE_KEYS:
                self.assertEqual(rl[k], rr[k], msg=f"mirror {mode} mismatch on {k}")

        # Higher tick rate (8 Hz) preserves A/B separation and invariants.
        prep8 = swap.prepare_raid("town_center", hz=8, rules=self.rules)
        b8 = swap.run_case(prep8, "b8", initial="blind")
        c8 = swap.run_case(prep8, "c8", initial="cautious")
        self._assert_common_invariants(b8)
        self._assert_common_invariants(c8)
        self.assertFalse(b8["survived"])
        self.assertTrue(c8["survived"])
        self.assertEqual(c8["danger_time_s"], 0.0)
        self.assertGreaterEqual(c8["strikes"], 1)

    def test_unscouted_ambush_boundary_proves_no_hidden_info_leak(self):
        # Negative / fog-of-war case: knight.sight (7) < TC fire edge (8.38) < Castle fire edge (10.38).
        for threat in ("town_center", "castle"):
            prep = swap.prepare_raid(threat, scouted=False, rules=self.rules)
            blind = swap.run_case(prep, f"unscouted_{threat}_blind", initial="blind")
            cautious = swap.run_case(prep, f"unscouted_{threat}_cautious", initial="cautious")
            self._assert_common_invariants(blind)
            self._assert_common_invariants(cautious)
            # Defense was never observed in View before arrows landed -> known_danger_time_s == 0.
            self.assertEqual(cautious["known_danger_time_s"], 0.0)
            self.assertGreater(cautious["danger_time_s"], 0.0)
            self.assertGreater(cautious["hp_lost"], 0.0)
            # Cautious still detects HP drop via View.own and escapes alive; Blind dies.
            self.assertTrue(cautious["survived"])
            self.assertFalse(blind["survived"])
            self.assertLess(cautious["hp_lost"], blind["hp_lost"])

    def test_interface_gaps_and_negative_controls(self):
        # Gap 1: No same-tick atomic handover; old lease cannot send or re-claim before release.
        prep = swap.prepare_raid("town_center", ally_slot=6, rules=self.rules)
        w = prep.snapshot.fork()
        bus = CommandControl(w)
        old = bus.grant(2, "blind", [prep.knight], kind="squad", ttl=20)
        eco = bus.grant(2, "economy", [prep.home_tc], kind="queue", ttl=20)
        # Same-team ally (slot 6) cannot claim attacker's (slot 2) squad or producer.
        self.assertRaises(ValueError, bus.grant, 6, "ally_hijack", [prep.knight], kind="squad", ttl=5)
        self.assertRaises(ValueError, bus.grant, 6, "ally_hijack", [prep.home_tc], kind="queue", ttl=5)
        v0 = w.observe(2)
        bait_handle = next(c.id for c in v0.visible if c.owner == 7)
        bus.send(old, 1, [Order(prep.knight, "attack", bait_handle)], observed_tick=v0.tick)
        # Duplicate send on same tick rejected before World.
        self.assertRaises(ValueError, bus.send, old, 2, [Order(prep.knight, "guard")], observed_tick=v0.tick)
        bus.revoke(old)
        # Closing lease blocks same-tick grant and further sends.
        self.assertRaises(ValueError, bus.grant, 2, "cautious", [prep.knight], kind="squad", ttl=20)
        self.assertRaises(ValueError, bus.send, old, 2, [Order(prep.knight, "guard")], observed_tick=v0.tick)
        r_revoke = bus.step()
        self.assertEqual([r.status for r in r_revoke], ["revoked", "cancelled", "accepted", "released"])
        self.assertEqual(w.units[prep.knight].order.verb, "guard")
        # Next tick: fresh lease succeeds; stale old lease rejected even with larger sequence.
        fresh = bus.grant(2, "cautious", [prep.knight], kind="squad", ttl=20)
        self.assertGreater(fresh.id, old.id)
        self.assertRaises(ValueError, bus.send, old, 99, [Order(prep.knight, "guard")], observed_tick=w.tick)
        self.assertIs(bus.owner(2, prep.home_tc), eco)
        audit(w)

        # Gap 2: dispatch_failed delays guard fallback by 1 physics tick while blocking handover.
        w2 = prep.snapshot.fork()
        bus2 = CommandControl(w2)
        sq2 = bus2.grant(2, "blind", [prep.knight], kind="squad", ttl=20)
        bait2 = next(c.id for c in w2.observe(2).visible if c.owner == 7)
        bus2.send(sq2, 1, [Order(prep.knight, "attack", bait2)], observed_tick=w2.tick)
        bus2.step()
        pos_before_fail = w2.units[prep.knight].pos
        bus2.send(sq2, 2, [Order(prep.knight, "attack", 999999)], observed_tick=w2.tick)
        fail_receipts = bus2.step()
        self.assertEqual([(r.status, r.reason) for r in fail_receipts],
                         [("rejected", "no_visible_enemy"), ("revoked", "dispatch_failed")])
        # Previous attack order ran 1 more tick and lease stays reserved until next tick's guard.
        self.assertGreater(w2.units[prep.knight].pos[0], pos_before_fail[0])
        self.assertIs(bus2.owner(2, prep.knight), sq2)
        self.assertRaises(ValueError, bus2.grant, 2, "cautious", [prep.knight], kind="squad", ttl=20)
        rel_receipts = bus2.step()
        self.assertEqual([(r.status, r.reason) for r in rel_receipts], [("accepted", ""), ("released", "hold")])
        self.assertEqual(w2.units[prep.knight].order.verb, "guard")
        self.assertIsNone(bus2.owner(2, prep.knight))
        audit(w2)

        # Gap 3: guard fallback inside fire stops pursuit (0 movement) but does NOT retreat.
        late_ttl = swap.run_case(prep, "late_ttl_in_fire", initial="blind", squad_ttl=42)
        self._assert_common_invariants(late_ttl)
        self.assertEqual(late_ttl["post_loss_pursuit_ticks"], 0)
        self.assertEqual(late_ttl["fallback_guards"], 1)
        self.assertFalse(late_ttl["survived"])  # Standing on guard under TC fire still dies.

        # Gap 4: Transport timeout after queue commit never double-spends.
        w3 = prep.snapshot.fork()
        bus3 = CommandControl(w3)
        q3 = bus3.grant(2, "economy", [prep.home_tc], kind="queue", ttl=20)
        bus3.send(q3, 1, [Order(prep.home_tc, "train", item="villager")], observed_tick=w3.tick)
        real_issue = w3.issue

        def commit_then_timeout(batch):
            real_issue(batch)
            raise TimeoutError("lost ack")

        with patch.object(w3, "issue", side_effect=commit_then_timeout):
            res = bus3.step()
        self.assertEqual([(r.status, r.reason) for r in res],
                         [("unknown", "reply_timeout"), ("revoked", "dispatch_failed")])
        self.assertRaises(ValueError, bus3.send, q3, 2, [Order(prep.home_tc, "train", item="villager")],
                          observed_tick=w3.tick)
        self.assertEqual(bus3.step()[0].reason, "preserve_queue")
        self.assertEqual(w3.players[2].totals["spent"][0], 50)
        audit(w3)

        # Gap 5: View.Contact omits garrison count; empty and garrisoned enemy TCs look identical.
        def tc_contact(garrison: int):
            w_tc = World(Grid.plain(32, 24), [Slot(2, age=3), Slot(7, age=3)], rules=self.rules)
            w_tc.spawn(2, "scout", (10, 10))
            w_tc.spawn(7, "town_center", (15, 10), garrison=garrison)
            return asdict(w_tc.observe(2).visible[0])

        self.assertEqual(tc_contact(0), tc_contact(8))

    def test_no_private_attribute_bypass_on_external_objects(self):
        src = Path(swap.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        bad = [
            (node.lineno, node.attr) for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr.startswith("_")
            and not (isinstance(node.value, ast.Name) and node.value.id == "self")
        ]
        self.assertEqual(bad, [])

    def test_cli_smoke(self):
        buf = StringIO()
        with redirect_stdout(buf):
            rc = swap.main(["--json"])
        self.assertEqual(rc, 0)
        rows = json.loads(buf.getvalue())
        self.assertEqual(len(rows), 11)
        self.assertTrue(all(r["duplicate_payments"] == 0 for r in rows))


if __name__ == "__main__":
    unittest.main()
