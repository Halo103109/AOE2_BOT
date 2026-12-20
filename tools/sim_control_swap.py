"""Minimal A/B micro swap and fallback demo built on tools.command_control.

Swaps independent squad controllers on the same seat while an independent
production queue keeps running. Policies see only their Lease, current View,
own receipts, public Rules and rally point—never World or CommandControl.
"""
from __future__ import annotations

import argparse
from collections import Counter, namedtuple
from dataclasses import asdict
import json
from math import hypot

from sim import Order, Rules, Slot, View, World
from sim.combat import can_fire
from sim.economy import audit
from sim.map import Grid
from sim.rules import digest
from tools.command_control import CommandControl, Lease, Receipt

MAP_W, MAP_H, SHORE_Y, PREP_S = 56, 32, 22, 12.0
DEFENSES = frozenset(("town_center", "castle", "tower"))
PreparedRaid = namedtuple("PreparedRaid", (
    "threat slots scouted mirrored seed hz snapshot checksum first_view_digest "
    "knight home_tc bait defense rally lure_goal"))


def _edge_dist(pa, sa, pb, sb):
    w, r = (sa.footprint + sb.footprint) / 2, (0 if sa.footprint else sa.radius) + (0 if sb.footprint else sb.radius)
    return max(0.0, hypot(max(0.0, abs(pa[0] - pb[0]) - w), max(0.0, abs(pa[1] - pb[1]) - w)) - r)


def _pick_target(view: View, rules: Rules):
    enemies = sorted((c for c in view.visible if c.owner not in view.allies),
                     key=lambda c: (bool(rules.types[c.kind].footprint), c.id))
    return enemies[0] if enemies else None


class BlindChase:
    """Attacks the best visible enemy regardless of known defensive fire."""
    def __init__(self, rules: Rules, rally: tuple[float, float]):
        self.rules, self.rally = rules, rally

    def decide(self, lease: Lease, view: View, receipts: tuple[Receipt, ...]) -> tuple[Order, ...]:
        own, target = {u.id: u for u in view.own if u.id in lease.actors}, _pick_target(view, self.rules)
        desired = tuple(Order(a, "attack", target.id) for a in lease.actors) if own and target else ()
        return desired if desired and any(own[o.actor].order != o for o in desired) else ()


class CautiousPursuit:
    """Pursues visible enemies outside known threat buffers; withdraws on threat or fire."""
    def __init__(self, rules: Rules, rally: tuple[float, float]):
        self.rules, self.rally, self._hp, self._retreat = rules, rally, {}, False

    def decide(self, lease: Lease, view: View, receipts: tuple[Receipt, ...]) -> tuple[Order, ...]:
        own = {u.id: u for u in view.own if u.id in lease.actors}
        if not own:
            return ()
        threats = [c for c in (*view.visible, *view.memory) if c.owner not in view.allies
                   and c.finished and c.kind in DEFENSES and self.rules.types[c.kind].attack > 0]
        target = _pick_target(view, self.rules)
        for u in own.values():
            if u.id in self._hp and u.hp < self._hp[u.id]:
                self._retreat = True
            self._hp[u.id] = u.hp
            us = self.rules.types[u.kind]
            margin = us.speed / view.hz * 2.5 + 0.65
            for d in threats:
                ds, du = self.rules.types[d.kind], _edge_dist(u.pos, us, d.pos, self.rules.types[d.kind])
                if du <= ds.reach + margin or (
                        target is not None and du <= ds.reach + margin + 1.6
                        and _edge_dist(target.pos, self.rules.types[target.kind], d.pos, ds) <= ds.reach + margin * 0.7):
                    self._retreat = True
        if self._retreat:
            desired = tuple(
                Order(a, "guard") if hypot(own[a].pos[0] - self.rally[0], own[a].pos[1] - self.rally[1]) <= 0.3
                else Order(a, "move", point=self.rally) for a in lease.actors)
        else:
            desired = tuple(Order(a, "attack", target.id) for a in lease.actors) if target is not None else ()
        return desired if desired and any(own[o.actor].order != o for o in desired) else ()


class EconomyController:
    """Independent producer controller holding only a queue Lease."""
    def __init__(self, rules: Rules, goal: int = 2, item: str = "villager"):
        self.rules, self.goal, self.item, self.started = rules, goal, item, 0

    def decide(self, lease: Lease, view: View, receipts: tuple[Receipt, ...]) -> tuple[Order, ...]:
        self.started += sum(1 for r in receipts if r.status == "accepted" and r.order and r.order.verb == "train")
        tc, spec = next((u for u in view.own if u.id == lease.actors[0]), None), self.rules.types[self.item]
        if (self.started >= self.goal or not tc or tc.queue or view.pop + spec.pop > view.limit
                or any(have < need for have, need in zip(view.stock, spec.cost))):
            return ()
        return (Order(tc.id, "train", item=self.item),)


def _bait_step(goal: tuple[float, float]):
    def decide(lease: Lease, view: View, receipts: tuple[Receipt, ...]) -> tuple[Order, ...]:
        own = {u.id: u for u in view.own if u.id in lease.actors}
        desired = tuple(Order(a, "move", point=goal) for a in lease.actors if a in own)
        return desired if desired and any(
            own[o.actor].order.verb == "idle"
            and hypot(own[o.actor].pos[0] - goal[0], own[o.actor].pos[1] - goal[1]) > 0.3 for o in desired) else ()
    return decide


MICRO = {"blind": BlindChase, "cautious": CautiousPursuit}


def prepare_raid(
    threat: str = "town_center", *, slots: tuple[int, int] = (2, 7), ally_slot: int | None = None,
    seed: int = 11, hz: int = 4, seconds: float = 30.0, scouted: bool = True,
    mirrored: bool = False, stock: tuple[int, int, int, int] = (200, 0, 100, 0), rules: Rules | None = None,
) -> PreparedRaid:
    attacker, defender = slots
    if threat not in ("none", "town_center", "castle") or attacker == defender or ally_slot in (attacker, defender):
        raise ValueError("invalid threat or duplicate slot ids")
    rules, facing = rules or Rules.load(), -1 if mirrored else 1
    pt = lambda x, y: (float(MAP_W - x) if mirrored else float(x), float(y))
    grid = Grid.plain(MAP_W, MAP_H, water_y=SHORE_Y if threat == "castle" else None)
    roster = [Slot(attacker, team=1, age=3, stock=stock, facing=facing), Slot(defender, team=2, age=3, facing=-facing)]
    if ally_slot is not None:
        roster.append(Slot(ally_slot, team=1, age=3, facing=facing))
    world = World(grid, roster, seed=seed, rules=rules, hz=hz, limit_s=PREP_S + seconds)
    home_tc = world.spawn(attacker, "town_center", pt(6, 12))
    defense = (world.spawn(defender, "town_center", pt(38, 18), garrison=8) if threat == "town_center"
               else world.spawn(defender, "castle", pt(40, 19)) if threat == "castle" else None)
    scout_rest = pt(18, 8)
    scout = world.spawn(attacker, "scout", pt(34, 13.5) if scouted else scout_rest)
    if defense is not None:
        world.issue({defender: [Order(defense, "idle")]})
    if scouted:
        world.issue({attacker: [Order(scout, "move", point=scout_rest)]})
    world.advance(until=PREP_S)
    if defense is not None:
        world.issue({defender: [Order(defense, "guard")]})
    if ally_slot is not None:
        world.spawn(ally_slot, "scout", pt(10, 8))
    knight, bait = world.spawn(attacker, "knight", pt(18.5, 18.5)), world.spawn(defender, "villager", pt(23.0, 18.5))
    snap = world.snapshot()
    return PreparedRaid(threat, slots, scouted, mirrored, seed, hz, snap, snap.checksum(),
                        digest(asdict(snap.observe(attacker))), knight, home_tc, bait, defense,
                        pt(12.0, 18.5), pt(35.0, 18.5))


def run_case(
    prepared: PreparedRaid, name: str, *, initial: str = "cautious", swap_tick: int | None = None,
    swap_to: str | None = None, squad_ttl: int = 400, queue_ttl: int = 400, fault: str | None = None,
    fault_tick: int | None = None, recover_to: str | None = None, train_goal: int = 2,
) -> dict:
    if initial not in MICRO or (swap_to and swap_to not in MICRO) or (recover_to and recover_to not in MICRO):
        raise ValueError("unknown micro controller")
    attacker, defender = prepared.slots
    world = prepared.snapshot.fork()
    rules, bus, t0, init_hp = world.rules, CommandControl(world), world.tick, world.units[prepared.knight].hp
    ch = {
        "squad": [bus.grant(attacker, initial, [prepared.knight], kind="squad", ttl=squad_ttl),
                  MICRO[initial](rules, prepared.rally).decide, 0, (), False],
        "queue": [bus.grant(attacker, "economy", [prepared.home_tc], kind="queue", ttl=queue_ttl),
                  EconomyController(rules, goal=train_goal).decide, 0, (), False],
        "bait": [bus.grant(defender, "bait", [prepared.bait], kind="squad", ttl=world.limit - t0 + 10),
                 _bait_step(prepared.lure_goal), 0, (), False],
    }
    handover, danger, known_danger, post_loss, last_pos, max_per_tick = None, 0, 0, 0, None, 0
    counts, reasons, cursor = Counter(), [], len(world.events)
    while world.outcome is None:
        rel, view, eview = world.tick - t0, world.observe(attacker), world.observe(defender)
        k_u = world.units.get(prepared.knight)
        d_u = world.units.get(prepared.defense) if prepared.defense is not None else None
        if k_u and d_u and can_fire(d_u, k_u, world.spec(d_u), world.spec(k_u)):
            danger += 1
            dh = world.contact_id(attacker, prepared.defense)
            known_danger += int(dh is not None and any(c.id == dh for c in (*view.visible, *view.memory)))
        if ch["squad"][0] is None and handover is None and k_u:
            post_loss += int(k_u.order.verb == "attack" or (last_pos is not None and k_u.pos != last_pos))
            last_pos = k_u.pos
        else:
            last_pos = None
        if swap_tick == rel and ch["squad"][0] and not ch["squad"][4]:
            bus.revoke(ch["squad"][0])
            ch["squad"][4], handover = True, swap_to
        if ch["squad"][0] is None and handover and any(u.id == prepared.knight for u in view.own):
            ch["squad"] = [bus.grant(attacker, handover, [prepared.knight], kind="squad", ttl=squad_ttl),
                           MICRO[handover](rules, prepared.rally).decide, 0, (), False]
            handover = None
        for key, v in (("bait", eview), ("queue", view), ("squad", view)):
            lease, decide, seq, inbox, closing = ch[key]
            if not lease or closing or v.tick >= lease.expires:
                continue
            try:
                if key == "squad" and fault and fault_tick == rel:
                    if fault == "crash":
                        raise RuntimeError("injected_micro_crash")
                    if fault != "bad_order":
                        raise ValueError(f"unknown fault: {fault}")
                    orders = (Order(prepared.knight, "attack", 999999),)
                else:
                    orders = decide(lease, v, inbox)
                if orders:
                    ch[key][2] = seq + 1
                    bus.send(lease, seq + 1, orders, observed_tick=v.tick)
            except RuntimeError:
                bus.revoke(lease)
                ch[key][4], handover = True, handover or recover_to
        receipts = bus.step()
        per_tick = Counter((e["owner"], e["actor"]) for e in world.events[cursor:] if e["event"] == "accepted")
        cursor, max_per_tick = len(world.events), max(max_per_tick, max(per_tick.values(), default=0))
        for key in ch:
            ch[key][3] = tuple(r for r in receipts if r.lease is ch[key][0])
        for r in receipts:
            if r.lease.slot == attacker:
                tag = ("fb" if r.sequence == 0 and r.order and r.order.verb == "guard" else r.lease.kind) if r.status == "accepted" else r.status
                counts[tag] += 1
                if r.status in ("revoked", "released"):
                    reasons.append(r.reason)
            for key, slot_ch in ch.items():
                if r.lease is slot_ch[0]:
                    if r.status == "revoked":
                        slot_ch[4] = True
                        handover = recover_to if key == "squad" and handover is None and recover_to else handover
                    elif r.status == "released":
                        slot_ch[0], slot_ch[4] = None, False
    audit(world)
    raid_events = [e for e in world.events if e["tick"] >= t0]
    hits = [e for e in raid_events if e["event"] == "damage" and e["actor"] == prepared.knight and e["damage"] > 0]
    k_end = world.units.get(prepared.knight)
    final_hp, spent = (float(k_end.hp) if k_end else 0.0), tuple(world.players[attacker].totals.get("spent", [0, 0, 0, 0]))
    queued = sum(1 for e in raid_events if e["event"] == "queued" and e["actor"] == prepared.home_tc)
    return dict(
        case=name, threat=prepared.threat, slots=prepared.slots, initial=initial, swap_to=swap_to,
        scouted=prepared.scouted, mirrored=prepared.mirrored, seed=prepared.seed, hz=prepared.hz,
        danger_time_s=round(danger / prepared.hz, 3), known_danger_time_s=round(known_danger / prepared.hz, 3),
        hp_lost=float(init_hp - final_hp), final_hp=final_hp, survived=k_end is not None,
        strikes=len(hits), damage_dealt=float(sum(e["damage"] for e in hits)), bait_killed=prepared.bait not in world.units,
        accepted_squad=counts["squad"], accepted_queue=counts["queue"], fallback_guards=counts["fb"],
        rejected=counts["rejected"], cancelled=counts["cancelled"], unknown=counts["unknown"],
        revoked=counts["revoked"], released=counts["released"], fallback_reasons=tuple(reasons),
        max_orders_per_actor_tick=max_per_tick, post_loss_pursuit_ticks=post_loss, queued=queued,
        trained=world.produced[attacker, "villager"], production_spent=spent,
        duplicate_payments=max(0, spent[0] - queued * rules.types["villager"].cost[0]),
        start_checksum=prepared.checksum, first_view_digest=prepared.first_view_digest,
    )


def default_suite(slots: tuple[int, int] = (2, 7), seed: int = 11, hz: int = 4) -> list[dict]:
    specs = (
        ("none", "no_threat_blind", dict(initial="blind")), ("none", "no_threat_cautious", dict(initial="cautious")),
        ("town_center", "tc_blind", dict(initial="blind")), ("town_center", "tc_cautious", dict(initial="cautious")),
        ("town_center", "tc_swap_mid", dict(initial="blind", swap_tick=28, swap_to="cautious")),
        ("town_center", "tc_ttl_fallback", dict(initial="blind", squad_ttl=16)),
        ("town_center", "tc_crash_recover", dict(initial="blind", fault="crash", fault_tick=28, recover_to="cautious")),
        ("town_center", "tc_bad_order", dict(initial="blind", fault="bad_order", fault_tick=28)),
        ("castle", "castle_blind", dict(initial="blind")), ("castle", "castle_cautious", dict(initial="cautious")),
        ("castle", "castle_swap_mid", dict(initial="blind", swap_tick=28, swap_to="cautious")),
    )
    cache: dict[str, PreparedRaid] = {}
    return [run_case(cache.setdefault(t, prepare_raid(t, slots=slots, seed=seed, hz=hz)), n, **kw) for t, n, kw in specs]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run AOE2 Sim control-swap A/B and fallback scenarios.")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--swap-slots", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--hz", type=int, default=4)
    args = ap.parse_args(argv)
    reports = default_suite(slots=(7, 2) if args.swap_slots else (2, 7), seed=args.seed, hz=args.hz)
    if args.json:
        return print(json.dumps(reports, ensure_ascii=False, indent=2)) or 0
    print(f"{'case':18} {'danger_s':>8} {'known_s':>7} {'hp_lost':>7} {'hits':>4} {'kill':>4} {'sq':>2} {'qu':>2} {'fb':>2} {'food':>4} {'tr':>2} reasons")
    for r in reports:
        print(f"{r['case']:18} {r['danger_time_s']:8.2f} {r['known_danger_time_s']:7.2f} {r['hp_lost']:7.1f} {r['strikes']:4d} "
              f"{int(r['bait_killed']):4d} {r['accepted_squad']:2d} {r['accepted_queue']:2d} {r['fallback_guards']:2d} "
              f"{r['production_spent'][0]:4d} {r['trained']:2d} {','.join(r['fallback_reasons']) or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
