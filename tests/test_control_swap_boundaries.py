"""Independent boundary and counterfactual tests for tools.sim_control_swap.

Focuses on visibility constraints (hidden garrison, fog completion, hidden tech,
ally sight isolation), post-target-loss behavior, stop-pursuit side effects,
multi-frequency tick-unit boundaries, 2v1 slot-swap invariance, receipt/revoke
overshoot, and duplicate-payment prevention. Does not duplicate existing
coverage in tests/test_sim_control_swap.py or tests/test_command_control.py.
"""
from __future__ import annotations

from dataclasses import asdict
import unittest
from unittest.mock import patch

from sim import Order, Rules, Slot, World
from sim.economy import audit
from sim.map import Grid
from sim.rules import digest
from tools import sim_control_swap as swap
from tools.command_control import CommandControl

INVARIANT_COMPARE_KEYS = (
    "danger_time_s", "known_danger_time_s", "hp_lost", "final_hp", "survived",
    "strikes", "damage_dealt", "bait_killed", "accepted_squad", "accepted_queue",
    "fallback_guards", "rejected", "cancelled", "unknown", "revoked", "released",
    "fallback_reasons", "max_orders_per_actor_tick", "post_loss_pursuit_ticks",
    "queued", "trained", "production_spent", "duplicate_payments",
)


def _prepare_tc_garrison(rules: Rules, *, garrison: int = 0, board_in_fog: bool = False,
                         scouted: bool = True, slots: tuple[int, int] = (2, 7),
                         seed: int = 11, hz: int = 4) -> swap.PreparedRaid:
    attacker, defender = slots
    w = World(Grid.plain(swap.MAP_W, swap.MAP_H), [
        Slot(attacker, team=1, age=3, stock=(200, 0, 100, 0), facing=1),
        Slot(defender, team=2, age=3, facing=-1),
    ], seed=seed, rules=rules, hz=hz, limit_s=swap.PREP_S + 30.0)
    home_tc = w.spawn(attacker, "town_center", (6.0, 12.0))
    defense = w.spawn(defender, "town_center", (38.0, 18.0), garrison=garrison)
    scout_rest = (18.0, 8.0)
    scout = w.spawn(attacker, "scout", (34.0, 13.5) if scouted else scout_rest)
    w.issue({defender: [Order(defense, "idle")]})
    if scouted:
        w.issue({attacker: [Order(scout, "move", point=scout_rest)]})
    w.advance(until=4.0)
    if board_in_fog:
        # Scout is already out of TC sight at t=4.0s; villagers board via normal Order.
        crew = [w.spawn(defender, "villager", (41.0 + (i % 4) * 0.6, 17.5 + (i // 4) * 0.6)) for i in range(8)]
        w.issue({defender: [Order(v, "board", defense) for v in crew]})
    w.advance(until=swap.PREP_S)
    w.issue({defender: [Order(defense, "guard")]})
    knight = w.spawn(attacker, "knight", (18.5, 18.5))
    bait = w.spawn(defender, "villager", (23.0, 18.5))
    snap = w.snapshot()
    return swap.PreparedRaid(
        "town_center", slots, scouted, False, seed, hz, snap, snap.checksum(),
        digest(asdict(snap.observe(attacker))), knight, home_tc, bait, defense,
        (12.0, 18.5), (35.0, 18.5),
    )


def _prepare_tower_foundation(rules: Rules, *, finish_in_fog: bool) -> swap.PreparedRaid:
    prep_s = 24.0
    w = World(Grid.plain(swap.MAP_W, swap.MAP_H), [
        Slot(2, team=1, age=3, stock=(200, 0, 100, 0), facing=1),
        Slot(7, team=2, age=3, facing=-1),
    ], seed=11, rules=rules, hz=4, limit_s=prep_s + 32.0)
    home_tc = w.spawn(2, "town_center", (6.0, 12.0))
    tower = w.spawn(7, "tower", (39.0, 18.0), foundation=True)
    scout = w.spawn(2, "scout", (34.0, 13.5))
    w.issue({2: [Order(scout, "move", point=(18.0, 8.0))]})
    w.advance(until=3.0)
    builders = []
    if finish_in_fog:
        builders = [w.spawn(7, "villager", (41.0 + (i % 4) * 0.6, 17.5 + (i // 4) * 0.6)) for i in range(16)]
        w.issue({7: [Order(b, "finish", tower) for b in builders]})
    w.advance(until=prep_s)
    if finish_in_fog:
        w.issue({7: [Order(b, "move", point=(52.0, 28.0)) for b in builders]})
    w.advance(until=prep_s + 2.0)
    knight = w.spawn(2, "knight", (18.5, 18.5))
    bait = w.spawn(7, "villager", (23.0, 18.5))
    snap = w.snapshot()
    return swap.PreparedRaid(
        "town_center", (2, 7), True, False, 11, 4, snap, snap.checksum(),
        digest(asdict(snap.observe(2))), knight, home_tc, bait, tower,
        (12.0, 18.5), (35.0, 18.5),
    )


def _move_when_idle(goal: tuple[float, float]):
    def decide(lease, view, receipts):
        own = {u.id: u for u in view.own if u.id in lease.actors}
        desired = tuple(Order(a, "move", point=goal) for a in lease.actors if a in own)
        return desired if desired and any(
            own[o.actor].order.verb == "idle"
            and ((own[o.actor].pos[0] - goal[0]) ** 2 + (own[o.actor].pos[1] - goal[1]) ** 2) > 0.09
            for o in desired
        ) else ()
    return decide


def _record_cautious_orders(prepared: swap.PreparedRaid) -> list[tuple[int, tuple[Order, ...]]]:
    """Run CautiousPursuit through CommandControl and capture exact per-tick orders."""
    attacker, defender = prepared.slots
    w = prepared.snapshot.fork()
    bus, t0 = CommandControl(w), w.tick
    sq = bus.grant(attacker, "cautious", [prepared.knight], kind="squad", ttl=400)
    bait_l = bus.grant(defender, "bait", [prepared.bait], kind="squad", ttl=400)
    pol = swap.CautiousPursuit(w.rules, prepared.rally)
    bpol = _move_when_idle(prepared.lure_goal)
    seq, bseq, inbox, binbox, log = 0, 0, (), (), []
    while w.outcome is None:
        v, ev = w.observe(attacker), w.observe(defender)
        bo = bpol(bait_l, ev, binbox)
        if bo:
            bseq += 1
            bus.send(bait_l, bseq, bo, observed_tick=ev.tick)
        o = pol.decide(sq, v, inbox)
        if o:
            seq += 1
            bus.send(sq, seq, o, observed_tick=v.tick)
            log.append((w.tick - t0, o))
        rec = bus.step()
        inbox = tuple(r for r in rec if r.lease is sq)
        binbox = tuple(r for r in rec if r.lease is bait_l)
    audit(w)
    return log


class ControlSwapBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def _assert_accounting_and_rate(self, report: dict):
        self.assertLessEqual(report["max_orders_per_actor_tick"], 1)
        self.assertEqual(report["duplicate_payments"], 0)
        self.assertEqual(report["production_spent"][1:], (0, 0, 0))
        self.assertEqual(report["production_spent"][0], report["queued"] * self.rules.types["villager"].cost[0])

    def test_hidden_garrison_dynamic_board_equivalence_and_false_positive_side_effect(self):
        # Paired counterfactual: scout sees an empty TC, leaves, then 8 enemy villagers
        # either stay absent (capacity_used=0) or board the TC in fog (capacity_used=8).
        empty = _prepare_tc_garrison(self.rules, garrison=0, board_in_fog=False, scouted=True)
        boarded = _prepare_tc_garrison(self.rules, garrison=0, board_in_fog=True, scouted=True)
        self.assertEqual(empty.snapshot.units[empty.defense].capacity_used, 0)
        self.assertEqual(boarded.snapshot.units[boarded.defense].capacity_used, 8)
        self.assertEqual(empty.first_view_digest, boarded.first_view_digest)

        # CautiousPursuit must emit bit-for-bit identical orders (no peeking at hidden garrison).
        self.assertEqual(_record_cautious_orders(empty), _record_cautious_orders(boarded))
        c_empty = swap.run_case(empty, "c_empty", initial="cautious")
        c_boarded = swap.run_case(boarded, "c_boarded", initial="cautious")
        for k in INVARIANT_COMPARE_KEYS:
            self.assertEqual(c_empty[k], c_boarded[k], msg=f"garrison leak on {k}")

        # Side effect: on the truly unarmed TC, BlindChase kills bait safely with 0 HP lost,
        # while CautiousPursuit suffers a conservative false-positive retreat (bait survives).
        b_empty = swap.run_case(empty, "b_empty", initial="blind")
        b_boarded = swap.run_case(boarded, "b_boarded", initial="blind")
        for r in (c_empty, c_boarded, b_empty, b_boarded):
            self._assert_accounting_and_rate(r)
        self.assertTrue(b_empty["survived"])
        self.assertTrue(b_empty["bait_killed"])
        self.assertEqual(b_empty["hp_lost"], 0.0)
        self.assertEqual(b_empty["danger_time_s"], 0.0)
        self.assertFalse(b_boarded["survived"])
        self.assertFalse(c_empty["bait_killed"])
        self.assertEqual(c_empty["strikes"], 1)

        # Unscouted pair: identical first view; empty TC lets Cautious kill bait unscathed,
        # while garrisoned TC triggers HP-drop escape with zero known danger time.
        u0 = _prepare_tc_garrison(self.rules, garrison=0, scouted=False)
        u8 = _prepare_tc_garrison(self.rules, garrison=8, scouted=False)
        self.assertEqual(u0.first_view_digest, u8.first_view_digest)
        cu0 = swap.run_case(u0, "unscouted_c0", initial="cautious")
        cu8 = swap.run_case(u8, "unscouted_c8", initial="cautious")
        self._assert_accounting_and_rate(cu0)
        self._assert_accounting_and_rate(cu8)
        self.assertTrue(cu0["bait_killed"])
        self.assertEqual(cu0["hp_lost"], 0.0)
        self.assertEqual(cu0["accepted_squad"], 1)
        self.assertEqual(cu8["known_danger_time_s"], 0.0)
        self.assertGreater(cu8["hp_lost"], 0.0)
        self.assertTrue(cu8["survived"])

    def test_foundation_vs_completed_in_fog_no_peeking_and_normal_attack(self):
        unfin = _prepare_tower_foundation(self.rules, finish_in_fog=False)
        fin = _prepare_tower_foundation(self.rules, finish_in_fog=True)
        self.assertGreater(unfin.snapshot.units[unfin.defense].builders_needed, 0)
        self.assertEqual(fin.snapshot.units[fin.defense].builders_needed, 0)
        # Stale View.memory still marks the tower unfinished in both worlds.
        self.assertEqual(unfin.first_view_digest, fin.first_view_digest)
        mem_fin = [c for c in fin.snapshot.observe(2).memory if c.kind == "tower"]
        self.assertEqual(len(mem_fin), 1)
        self.assertFalse(mem_fin[0].finished)

        # Unfinished foundation is no threat: both controllers attack normally and kill bait.
        cu = swap.run_case(unfin, "fnd_cautious", initial="cautious")
        bu = swap.run_case(unfin, "fnd_blind", initial="blind")
        for r in (cu, bu):
            self._assert_accounting_and_rate(r)
            self.assertEqual(r["danger_time_s"], 0.0)
            self.assertEqual(r["hp_lost"], 0.0)
            self.assertEqual(r["strikes"], 3)
            self.assertTrue(r["bait_killed"])

        # Completed in fog: Cautious does not peek at live builders_needed; it takes
        # initial tower fire, then retreats on View.own HP drop with far less loss than Blind.
        cf = swap.run_case(fin, "fin_cautious", initial="cautious")
        bf = swap.run_case(fin, "fin_blind", initial="blind")
        self._assert_accounting_and_rate(cf)
        self._assert_accounting_and_rate(bf)
        self.assertGreater(cf["danger_time_s"], 0.0)
        self.assertGreater(cf["hp_lost"], 0.0)
        self.assertTrue(cf["survived"])
        self.assertLess(cf["hp_lost"], bf["hp_lost"])
        self.assertLess(cf["danger_time_s"], bf["danger_time_s"])

    def test_hidden_enemy_fletching_across_frequencies_proves_public_rules_only(self):
        def build(hz: int, techs: tuple[str, ...]) -> swap.PreparedRaid:
            w = World(Grid.plain(swap.MAP_W, swap.MAP_H), [
                Slot(2, team=1, age=3, stock=(200, 0, 100, 0), facing=1),
                Slot(7, team=2, age=3, techs=techs, facing=-1),
            ], seed=11, rules=self.rules, hz=hz, limit_s=swap.PREP_S + 20.0)
            home_tc = w.spawn(2, "town_center", (6.0, 12.0))
            castle = w.spawn(7, "castle", (40.0, 19.0))
            scout = w.spawn(2, "scout", (34.0, 13.5))
            w.issue({7: [Order(castle, "idle")]})
            w.issue({2: [Order(scout, "move", point=(18.0, 8.0))]})
            w.advance(until=swap.PREP_S)
            w.issue({7: [Order(castle, "guard")]})
            knight = w.spawn(2, "knight", (28.7, 13.5))
            bait = w.spawn(7, "villager", (28.7, 19.0))
            snap = w.snapshot()
            return swap.PreparedRaid(
                "castle", (2, 7), True, False, 11, hz, snap, snap.checksum(),
                digest(asdict(snap.observe(2))), knight, home_tc, bait, castle,
                (12.0, 13.5), (28.7, 19.0),
            )

        # At hz=4, wide margin (1.494 > 1.0) masks hidden +1 fletching reach.
        p4_base, p4_fl = build(4, ()), build(4, ("fletching",))
        self.assertEqual(p4_base.first_view_digest, p4_fl.first_view_digest)
        r4_base = swap.run_case(p4_base, "fl4_base", initial="cautious", squad_ttl=200, queue_ttl=200)
        r4_fl = swap.run_case(p4_fl, "fl4_yes", initial="cautious", squad_ttl=200, queue_ttl=200)
        self.assertEqual(r4_base["hp_lost"], 0.0)
        self.assertEqual(r4_fl["hp_lost"], 0.0)

        # At hz=16, tighter margin (0.861 < 1.0) exposes that Cautious only uses base Rules:
        # without fletching it kills bait at 0 HP lost; with hidden fletching it enters range 9
        # and takes fire before escaping via View.own HP drop.
        p16_base, p16_fl = build(16, ()), build(16, ("fletching",))
        self.assertEqual(p16_base.first_view_digest, p16_fl.first_view_digest)
        r16_base = swap.run_case(p16_base, "fl16_base", initial="cautious", squad_ttl=800, queue_ttl=800)
        r16_fl = swap.run_case(p16_fl, "fl16_yes", initial="cautious", squad_ttl=800, queue_ttl=800)
        self._assert_accounting_and_rate(r16_base)
        self._assert_accounting_and_rate(r16_fl)
        self.assertTrue(r16_base["bait_killed"])
        self.assertEqual(r16_base["hp_lost"], 0.0)
        self.assertGreater(r16_fl["danger_time_s"], 0.0)
        self.assertGreater(r16_fl["hp_lost"], 0.0)
        self.assertTrue(r16_fl["survived"])

    def test_target_lost_into_fog_stops_at_last_seen_and_reengages_same_lease(self):
        w = World(Grid.plain(56, 24), [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                  seed=11, rules=self.rules, hz=4, limit_s=25.0)
        knight = w.spawn(2, "knight", (10.0, 12.0))
        escout = w.spawn(7, "scout", (15.5, 12.0))
        snap = w.snapshot()

        for mode in ("blind", "cautious"):
            with self.subTest(mode=mode):
                ww = snap.fork()
                bus = CommandControl(ww)
                sq = bus.grant(2, mode, [knight], kind="squad", ttl=200)
                es = bus.grant(7, "flee", [escout], kind="squad", ttl=200)
                pol = swap.MICRO[mode](self.rules, (6.0, 12.0))
                bus.send(es, 1, [Order(escout, "move", point=(52.0, 12.0))], observed_tick=ww.tick)
                seq, inbox, lost_tick, idle_tick, v2_id = 0, (), None, None, None
                revokes = []
                while ww.outcome is None:
                    if ww.tick == 40:
                        # Before spawning a new safe enemy, confirm knight stopped at last_target
                        # rather than tracking the hidden scout across the map.
                        self.assertIsNotNone(lost_tick)
                        self.assertIsNotNone(idle_tick)
                        self.assertEqual(ww.units[knight].order.verb, "idle")
                        self.assertLess(ww.units[knight].x, 22.0)
                        self.assertGreater(ww.units[escout].x, 30.0)
                        v2_id = ww.spawn(7, "villager", (24.0, 12.0))
                        ww.issue({7: [Order(v2_id, "idle")]})
                    v = ww.observe(2)
                    if lost_tick is None and not any(c.owner == 7 for c in v.visible):
                        lost_tick = ww.tick
                    if lost_tick is not None and idle_tick is None and ww.units[knight].order.verb == "idle":
                        idle_tick = ww.tick
                    orders = pol.decide(sq, v, inbox)
                    if orders:
                        seq += 1
                        bus.send(sq, seq, orders, observed_tick=v.tick)
                    rec = bus.step()
                    inbox = tuple(r for r in rec if r.lease is sq)
                    revokes.extend(r for r in inbox if r.status in ("revoked", "released"))
                self.assertEqual(revokes, [])
                self.assertIs(bus.owner(2, knight), sq)
                self.assertEqual(seq, 2)
                self.assertNotIn(v2_id, ww.units)
                audit(ww)

    def test_target_lost_by_boarding_tc_and_coastal_transport_fail_closed(self):
        # Case A: bait boards an initially empty enemy TC while in sight (garrison 0 -> 1).
        w_tc = World(Grid.plain(48, 24), [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                     seed=11, rules=self.rules, hz=4, limit_s=20.0)
        knight = w_tc.spawn(2, "knight", (15.0, 12.0))
        bait = w_tc.spawn(7, "villager", (20.0, 12.0))
        etc = w_tc.spawn(7, "town_center", (26.0, 12.0), garrison=0)
        w_tc.issue({7: [Order(bait, "board", etc)]})
        snap_tc = w_tc.snapshot()

        results = {}
        for mode in ("blind", "cautious"):
            ww = snap_tc.fork()
            bus = CommandControl(ww)
            sq = bus.grant(2, mode, [knight], kind="squad", ttl=200)
            pol = swap.MICRO[mode](self.rules, (8.0, 12.0))
            seq, inbox = 0, ()
            while ww.outcome is None:
                v = ww.observe(2)
                o = pol.decide(sq, v, inbox)
                if o:
                    seq += 1
                    bus.send(sq, seq, o, observed_tick=v.tick)
                inbox = tuple(r for r in bus.step() if r.lease is sq)
            audit(ww)
            results[mode] = (ww.units[etc].capacity_used, ww.units[knight].hp,
                             ww.units[knight].order.verb, ww.units[etc].hp)
        self.assertEqual(results["blind"][0], 1)
        self.assertLess(results["blind"][1], 100.0)
        self.assertEqual(results["blind"][2], "attack")
        self.assertLess(results["blind"][3], 2400.0)
        self.assertEqual(results["cautious"][1], 100.0)
        self.assertEqual(results["cautious"][2], "guard")

        # Case B: bait boards an enemy coastal transport; _pick_target lacks can_target
        # filtering, so melee knight orders attack(ship) and CommandControl fails closed.
        w_ship = World(Grid.plain(48, 28, water_y=16), [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                       seed=11, rules=self.rules, hz=4, limit_s=10.0)
        k_s = w_ship.spawn(2, "knight", (15.0, 14.0))
        b_s = w_ship.spawn(7, "villager", (20.0, 15.0))
        ship = w_ship.spawn(7, "transport", (20.5, 16.5))
        snap_ship = w_ship.snapshot()

        for mode in ("blind", "cautious"):
            with self.subTest(coastal_mode=mode):
                ww = snap_ship.fork()
                bus = CommandControl(ww)
                sq = bus.grant(2, mode, [k_s], kind="squad", ttl=200)
                pol = swap.MICRO[mode](self.rules, (8.0, 14.0))
                ww.issue({7: [Order(b_s, "board", ship)]})
                seq, inbox, closing, sailed, trail = 0, (), False, False, []
                while ww.outcome is None:
                    if ww.units[b_s].inside and not sailed:
                        ww.issue({7: [Order(ship, "move", point=(45.0, 24.0))]})
                        sailed = True
                    v = ww.observe(2)
                    if sq and not closing and v.tick < sq.expires:
                        o = pol.decide(sq, v, inbox)
                        if o:
                            seq += 1
                            bus.send(sq, seq, o, observed_tick=v.tick)
                    rec = bus.step()
                    inbox = tuple(r for r in rec if r.lease is sq)
                    for r in inbox:
                        if r.status in ("rejected", "revoked", "released"):
                            trail.append((r.status, r.reason))
                        if r.status == "revoked":
                            closing = True
                        if r.status == "released":
                            sq, closing = None, False
                self.assertEqual(trail, [
                    ("rejected", "incompatible_target"),
                    ("revoked", "dispatch_failed"),
                    ("released", "hold"),
                ])
                self.assertEqual(ww.units[k_s].order.verb, "guard")
                self.assertIsNone(bus.owner(2, k_s))
                audit(ww)

    def test_sticky_retreat_latch_side_effect_under_no_threat_and_handover_reset(self):
        # No defensive structures anywhere; lone enemy villager or militia fights back.
        for enemy_kind in ("villager", "militia"):
            with self.subTest(enemy_kind=enemy_kind):
                w = World(Grid.plain(40, 24), [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                          seed=11, rules=self.rules, hz=4, limit_s=20.0)
                knight = w.spawn(2, "knight", (18.5, 12.0))
                enemy = w.spawn(7, enemy_kind, (21.0, 12.0))
                w.issue({7: [Order(enemy, "guard")]})
                snap = w.snapshot()

                outcomes = {}
                for mode in ("blind", "cautious"):
                    ww = snap.fork()
                    bus = CommandControl(ww)
                    sq = bus.grant(2, mode, [knight], kind="squad", ttl=200)
                    pol = swap.MICRO[mode](self.rules, (12.0, 12.0))
                    seq, inbox = 0, ()
                    while ww.outcome is None:
                        v = ww.observe(2)
                        o = pol.decide(sq, v, inbox)
                        if o:
                            seq += 1
                            bus.send(sq, seq, o, observed_tick=v.tick)
                        inbox = tuple(r for r in bus.step() if r.lease is sq)
                    audit(ww)
                    outcomes[mode] = (enemy not in ww.units, ww.units[knight].hp, ww.units[knight].order.verb)
                self.assertTrue(outcomes["blind"][0])
                self.assertGreaterEqual(outcomes["blind"][1], 90.0)
                # Cautious aborts a winning melee fight after 1-2 HP damage and latches retreat.
                self.assertFalse(outcomes["cautious"][0])
                self.assertGreaterEqual(outcomes["cautious"][1], 98.0)
                self.assertEqual(outcomes["cautious"][2], "guard")

        # Sticky latch persists against a brand-new passive enemy unless controller is replaced.
        w2 = World(Grid.plain(40, 24), [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                   seed=11, rules=self.rules, hz=4, limit_s=30.0)
        k2 = w2.spawn(2, "knight", (18.5, 12.0))
        fighter = w2.spawn(7, "villager", (21.0, 12.0))
        w2.issue({7: [Order(fighter, "guard")]})
        snap2 = w2.snapshot()

        killed = {}
        for swap_after in (False, True):
            ww = snap2.fork()
            bus = CommandControl(ww)
            sq = bus.grant(2, "cautious", [k2], kind="squad", ttl=200)
            pol = swap.CautiousPursuit(self.rules, (12.0, 12.0))
            seq, inbox, closing, swapped, v2_id = 0, (), False, False, None
            while ww.outcome is None:
                if ww.tick == 45:
                    ww.issue({7: [Order(fighter, "move", point=(38.0, 12.0))]})
                    v2_id = ww.spawn(7, "villager", (15.0, 12.0))
                    ww.issue({7: [Order(v2_id, "idle")]})
                if swap_after and ww.tick == 50 and sq and not closing:
                    bus.revoke(sq)
                    closing = True
                if sq is None and swap_after and not swapped:
                    sq = bus.grant(2, "cautious_fresh", [k2], kind="squad", ttl=200)
                    pol = swap.CautiousPursuit(self.rules, (12.0, 12.0))
                    seq, inbox, swapped = 0, (), True
                v = ww.observe(2)
                if sq and not closing and v.tick < sq.expires:
                    o = pol.decide(sq, v, inbox)
                    if o:
                        seq += 1
                        bus.send(sq, seq, o, observed_tick=v.tick)
                rec = bus.step()
                inbox = tuple(r for r in rec if r.lease is sq)
                for r in inbox:
                    if r.status == "released":
                        sq, closing = None, False
            audit(ww)
            killed[swap_after] = v2_id not in ww.units
        self.assertFalse(killed[False])
        self.assertTrue(killed[True])

    def test_dispatch_failed_one_tick_overshoot_vs_post_release_metric(self):
        prep = swap.prepare_raid("town_center", rules=self.rules)
        report = swap.run_case(prep, "bad_order_ref", initial="blind", fault="bad_order", fault_tick=28)
        self.assertEqual(report["post_loss_pursuit_ticks"], 0)

        w = prep.snapshot.fork()
        bus = CommandControl(w)
        sq = bus.grant(2, "blind", [prep.knight], kind="squad", ttl=200)
        bait_l = bus.grant(7, "bait", [prep.bait], kind="squad", ttl=200)
        pol, bpol = swap.BlindChase(self.rules, prep.rally), _move_when_idle(prep.lure_goal)
        seq, bseq, inbox, binbox, closing = 0, 0, (), (), False
        pos_28 = pos_after_28 = pos_after_29 = None
        rec_28 = rec_29 = ()
        for rel in range(32):
            v, ev = w.observe(2), w.observe(7)
            bo = bpol(bait_l, ev, binbox)
            if bo:
                bseq += 1
                bus.send(bait_l, bseq, bo, observed_tick=ev.tick)
            if sq and not closing:
                if rel == 28:
                    pos_28 = w.units[prep.knight].pos
                    seq += 1
                    bus.send(sq, seq, (Order(prep.knight, "attack", 999999),), observed_tick=v.tick)
                else:
                    o = pol.decide(sq, v, inbox)
                    if o:
                        seq += 1
                        bus.send(sq, seq, o, observed_tick=v.tick)
            rec = bus.step()
            inbox = tuple(r for r in rec if r.lease is sq)
            binbox = tuple(r for r in rec if r.lease is bait_l)
            if rel == 28:
                pos_after_28 = w.units[prep.knight].pos
                rec_28 = tuple((r.status, r.reason) for r in inbox)
            elif rel == 29:
                pos_after_29 = w.units[prep.knight].pos
                rec_29 = tuple((r.status, r.reason) for r in inbox)
            for r in inbox:
                if r.status == "revoked":
                    closing = True
                if r.status == "released":
                    sq, closing = None, False
        audit(w)
        self.assertEqual(rec_28, (("rejected", "no_visible_enemy"), ("revoked", "dispatch_failed")))
        self.assertEqual(rec_29, (("accepted", ""), ("released", "hold")))
        # Prior attack order still advances 1 physics tick on rel=28 before guard locks movement at rel=29.
        self.assertGreater(pos_after_28[0] - pos_28[0], 0.3)
        self.assertEqual(pos_after_29, pos_after_28)

    def test_frequency_scaling_and_2v1_slot_swap_invariance_with_ally_isolation(self):
        # Time-scaled mid-battle swap (t=7.0s, ttl=50s) succeeds uniformly across hz={2, 4, 8, 10}.
        for hz in (2, 4, 8, 10):
            with self.subTest(time_scaled_hz=hz):
                prep = swap.prepare_raid("town_center", hz=hz, rules=self.rules)
                r = swap.run_case(prep, f"swap_7s_hz{hz}", initial="blind",
                                  swap_tick=7 * hz, swap_to="cautious",
                                  squad_ttl=50 * hz, queue_ttl=50 * hz)
                self._assert_accounting_and_rate(r)
                self.assertTrue(r["survived"])
                self.assertEqual(r["danger_time_s"], 0.0)
                self.assertEqual(r["hp_lost"], 0.0)
                self.assertEqual(r["fallback_guards"], 1)
                self.assertEqual(r["fallback_reasons"], ("revoked", "hold"))

        # Hardcoded tick-unit boundary in default_suite/run_case:
        # at hz=2, fault_tick=28 (14s) lands inside fire -> knight dies on guard;
        # at hz=16, default ttl=400 (25s < 30s) expires mid-raid yet still preserves accounting.
        prep2 = swap.prepare_raid("town_center", hz=2, rules=self.rules)
        bad2 = swap.run_case(prep2, "bad2", initial="blind", fault="bad_order", fault_tick=28)
        self._assert_accounting_and_rate(bad2)
        self.assertFalse(bad2["survived"])
        self.assertEqual(bad2["fallback_guards"], 1)

        prep16 = swap.prepare_raid("town_center", hz=16, rules=self.rules)
        c16 = swap.run_case(prep16, "c16_default_ttl", initial="cautious")
        self._assert_accounting_and_rate(c16)
        self.assertEqual(c16["queued"], 1)
        self.assertEqual(c16["trained"], 1)
        self.assertIn("timeout", c16["fallback_reasons"])
        self.assertIn("preserve_queue", c16["fallback_reasons"])

        # Slot-ID swap invariance at hz=2 and hz=8, plus asymmetric 2v1 across multiple seeds.
        for hz in (2, 8):
            pa = swap.prepare_raid("town_center", slots=(2, 7), scouted=False, hz=hz, rules=self.rules)
            pb = swap.prepare_raid("town_center", slots=(7, 2), scouted=False, hz=hz, rules=self.rules)
            ra = swap.run_case(pa, f"u_a_{hz}", initial="cautious", squad_ttl=50 * hz, queue_ttl=50 * hz)
            rb = swap.run_case(pb, f"u_b_{hz}", initial="cautious", squad_ttl=50 * hz, queue_ttl=50 * hz)
            for k in INVARIANT_COMPARE_KEYS:
                self.assertEqual(ra[k], rb[k], msg=f"unscouted slot swap mismatch at hz={hz} on {k}")

        for seed in (3, 19):
            p2v1_a = swap.prepare_raid("town_center", slots=(2, 7), ally_slot=6, seed=seed, hz=4, rules=self.rules)
            p2v1_b = swap.prepare_raid("town_center", slots=(7, 2), ally_slot=11, seed=seed, hz=4, rules=self.rules)
            ra = swap.run_case(p2v1_a, f"2v1_a_{seed}", initial="blind", swap_tick=28, swap_to="cautious")
            rb = swap.run_case(p2v1_b, f"2v1_b_{seed}", initial="blind", swap_tick=28, swap_to="cautious")
            for k in INVARIANT_COMPARE_KEYS:
                self.assertEqual(ra[k], rb[k], msg=f"2v1 slot swap mismatch seed={seed} on {k}")

        # Ally vision isolation (without systems.relations): ally scout seeing enemy TC
        # does not leak into attacker's View, and ally cannot grant or revoke attacker's actors.
        w_iso = World(Grid.plain(swap.MAP_W, swap.MAP_H), [
            Slot(2, team=1, age=3), Slot(6, team=1, age=3), Slot(7, team=2, age=3),
        ], seed=11, rules=self.rules, hz=4)
        k_iso = w_iso.spawn(2, "knight", (18.5, 18.5))
        w_iso.spawn(6, "scout", (34.0, 13.5))
        w_iso.spawn(7, "town_center", (38.0, 18.0), garrison=8)
        self.assertEqual(len(w_iso.observe(6).visible), 1)
        self.assertEqual(len(w_iso.observe(2).visible), 0)
        self.assertEqual(len(w_iso.observe(2).memory), 0)
        bus_iso = CommandControl(w_iso)
        sq_iso = bus_iso.grant(2, "cautious", [k_iso], kind="squad", ttl=10)
        self.assertRaises(ValueError, bus_iso.grant, 6, "ally_takeover", [k_iso], kind="squad", ttl=10)
        self.assertIs(bus_iso.owner(2, k_iso), sq_iso)

    def test_queue_handover_timeout_recovery_stock_limit_and_multi_unit_retirement(self):
        # 1. Queue commit + TimeoutError + preserve_queue + immediate handover over 60s:
        # zero duplicate charges on the in-flight job, while fresh EconomyController(goal=2)
        # resets its local started counter (queues 2 more valid villagers over 60s -> 3 total).
        prep_q = swap.prepare_raid("none", seconds=60.0, rules=self.rules)
        wq = prep_q.snapshot.fork()
        busq = CommandControl(wq)
        q1 = busq.grant(2, "eco1", [prep_q.home_tc], kind="queue", ttl=400)
        e1 = swap.EconomyController(self.rules, goal=2)
        busq.send(q1, 1, e1.decide(q1, wq.observe(2), ()), observed_tick=wq.tick)
        real_issue = wq.issue

        def commit_then_timeout(batch):
            real_issue(batch)
            raise TimeoutError("lost ack")

        with patch.object(wq, "issue", side_effect=commit_then_timeout):
            r_to = busq.step()
        self.assertEqual([(r.status, r.reason) for r in r_to],
                         [("unknown", "reply_timeout"), ("revoked", "dispatch_failed")])
        r_rel = busq.step()
        self.assertEqual([(r.status, r.reason) for r in r_rel], [("released", "preserve_queue")])
        self.assertEqual(wq.units[prep_q.home_tc].queue[0].item, "villager")
        self.assertEqual(wq.players[2].totals["spent"][0], 50)

        q2 = busq.grant(2, "eco2", [prep_q.home_tc], kind="queue", ttl=400)
        e2 = swap.EconomyController(self.rules, goal=2)
        seq2, inbox2 = 0, ()
        while wq.outcome is None:
            v = wq.observe(2)
            o2 = e2.decide(q2, v, inbox2)
            if o2:
                seq2 += 1
                busq.send(q2, seq2, o2, observed_tick=v.tick)
            inbox2 = tuple(r for r in busq.step() if r.lease is q2)
        audit(wq)
        # Every 50 food corresponds to a real queued villager (no duplicate payment on job 1).
        self.assertEqual(wq.counts["queued"], 3)
        self.assertEqual(wq.produced[2, "villager"], 2)
        self.assertEqual(wq.players[2].totals["spent"], [150, 0, 0, 0])

        # 2. Low-stock boundary: stock=(50,0,0,0) with goal=2 queues 1 villager with 0 rejections.
        prep_low = swap.prepare_raid("none", stock=(50, 0, 0, 0), rules=self.rules)
        r_low = swap.run_case(prep_low, "low_stock", initial="cautious", train_goal=2)
        self._assert_accounting_and_rate(r_low)
        self.assertEqual(r_low["queued"], 1)
        self.assertEqual(r_low["trained"], 1)
        self.assertEqual(r_low["rejected"], 0)
        self.assertEqual(r_low["production_spent"], (50, 0, 0, 0))

        # 3. Multi-unit squad partial-casualty boundary on CommandControl itself:
        # losing 1 of 2 knights cleanly retires the squad with actor_lost -> guard -> re-grant.
        wm = World(Grid.plain(40, 24), [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
                   seed=11, rules=self.rules, hz=4)
        k1 = wm.spawn(2, "knight", (10.0, 12.0))
        k2 = wm.spawn(2, "knight", (11.0, 12.0))
        e_v = wm.spawn(7, "villager", (15.0, 12.0))
        busm = CommandControl(wm)
        sq2 = busm.grant(2, "two_knights", [k1, k2], kind="squad", ttl=20)
        target = wm.contact_id(2, e_v)
        busm.send(sq2, 1, [Order(k1, "attack", target), Order(k2, "attack", target)], observed_tick=wm.tick)
        busm.step()
        wm.kill(wm.units[k2], 0)
        res = busm.step()
        self.assertEqual([(r.status, r.reason) for r in res], [
            ("revoked", "actor_lost"), ("accepted", ""), ("released", "hold"),
        ])
        self.assertEqual(wm.units[k1].order.verb, "guard")
        self.assertIsNone(busm.owner(2, k1))
        sq1 = busm.grant(2, "survivor", [k1], kind="squad", ttl=20)
        self.assertIs(busm.owner(2, k1), sq1)
        audit(wm)


if __name__ == "__main__":
    unittest.main()
