"""Blind pursuit vs view-only shore-guard regrouping on the sim_coast_chain world.

Reuses setup_world, DefenderPolicy, AttackerPolicy, and ChainReferee from tools.sim_coast_chain
so paired runs share identical snapshots, economy, ship types, relief reserve, opponent, and referee.
Offline synthetic benchmark only; not live-game strength evidence.
"""
from __future__ import annotations

import argparse, json
from dataclasses import dataclass, replace
from math import dist, hypot
from pathlib import Path
from statistics import mean

from sim import Order, Rules, View, World
from sim.combat import can_target, damage, separation
from sim.rules import digest
from tools.sim_coast_chain import (
    AttackerPolicy, ChainConfig, ChainReferee, CoastMap,
    DEFAULT_HZ, DEFAULT_LIMIT_S, DefenderPolicy, setup_world,
)
from tools.sim_output import write_new_file

SCHEMA, DEFAULT_SEEDS, DEFAULT_VARIANTS = "fleet_control.v1", (41, 53), ("baseline", "no_fort")
POLICIES = ("blind_chase", "guarded_regroup")

@dataclass(frozen=True)
class PublicSeaBrief:
    """Strictly public attacker/channel waypoints; excludes hidden defender and fort data."""
    channel_center: tuple[float, float]
    attacker_dock: tuple[float, float]
    harbor_mouth: tuple[float, float]

    @classmethod
    def from_coast(cls, coast: CoastMap) -> PublicSeaBrief:
        return cls(coast.channel_center, coast.attacker_dock, coast.attacker_harbor_mouth)

    @property
    def rally_point(self) -> tuple[float, float]:
        return (round((self.channel_center[0] + self.harbor_mouth[0]) / 2.0, 6), self.channel_center[1])

def _is_ship(spec) -> bool:
    return spec.medium == "water" and not spec.footprint and spec.speed > 0

def _warship(spec) -> bool:
    return _is_ship(spec) and spec.attack > 0


def _edge_gap(a: tuple[float, float], sa, b: tuple[float, float], sb) -> float:
    w = (sa.footprint + sb.footprint) / 2.0
    r = (0.0 if sa.footprint else sa.radius) + (0.0 if sb.footprint else sb.radius)
    return max(0.0, hypot(max(0.0, abs(a[0] - b[0]) - w), max(0.0, abs(a[1] - b[1]) - w)) - r)

def _emit(orders: dict[int, Order], u, verb: str, target: int = 0, point=None) -> None:
    order = Order(u.id, verb, target, point, "")
    if order != u.order:
        orders[u.id] = order

def _nearest(u, targets):
    return min(targets, key=lambda e: (dist(u.pos, e.pos), e.hp, e.id))

class GuardedFleetController:
    """View-only pluggable fleet controller: disengage on observed shore fire, regroup, then contest."""

    def __init__(self, brief: PublicSeaBrief, rules: Rules):
        self.brief, self.rules, self.mode, self.initialized = brief, rules, "engage", False
        self.vanguard_ids: set[int] = set()
        self.known_forts: dict[int, tuple[tuple[float, float], str]] = {}
        self.fire_hazards: list[tuple[float, float]] = []
        self.prev_tick, self.prev_hp, self.prev_pos, self.prev_hostiles = None, {}, {}, ()
        self.shore_guard_events = self.regroup_cycles = 0

    def _in_danger(self, pt: tuple[float, float], spec, dock: tuple[float, float]) -> bool:
        if any(_edge_gap(fp, self.rules.types[fk], pt, spec) <= self.rules.types[fk].reach + 1.5 for fp, fk in self.known_forts.values()):
            return True
        return any(dist(pt, h) <= 1.5 or (dist(pt, h) <= 14.0 and dist(pt, dock) >= dist(h, dock) - 1.0) for h in self.fire_hazards)

    def _explainable_dmg(self, u, curr_hostiles, dt: float) -> float:
        types, uspec, prev_p, total = self.rules.types, self.rules.types[u.kind], self.prev_pos.get(u.id), 0.0
        for c in {c.id: c for c in (*self.prev_hostiles, *curr_hostiles)}.values():
            cspec = types[c.kind]
            if (cspec.footprint and cspec.medium == "land") or not cspec.attack or not can_target(cspec, uspec):
                continue
            if _edge_gap(c.pos, cspec, u.pos, uspec) <= cspec.reach + 2.0 or (prev_p is not None and _edge_gap(c.pos, cspec, prev_p, uspec) <= cspec.reach + 2.0):
                total += damage(cspec, uspec) * max(1, cspec.shots) * max(1, int(dt / max(cspec.reload, 0.25)) + 1)
        return total

    def __call__(self, view: View) -> tuple[Order, ...]:
        orders, types, allies = {}, self.rules.types, set(view.allies)
        hostiles = tuple(c for c in view.visible if c.owner not in allies)
        ships = sorted((u for u in view.own if not u.inside and _warship(types[u.kind])), key=lambda u: u.id)
        if not self.initialized:
            self.vanguard_ids, self.initialized = {u.id for u in ships}, True
        self.known_forts = {c.id: (c.pos, c.kind) for c in (*view.memory, *view.visible) if c.owner not in allies and types[c.kind].footprint and types[c.kind].medium == "land" and types[c.kind].attack}
        dock, rally, ch, mouth = self.brief.attacker_dock, self.brief.rally_point, self.brief.channel_center, self.brief.harbor_mouth
        fresh = False
        if self.prev_tick is not None and view.tick > self.prev_tick:
            dt = (view.tick - self.prev_tick) / view.hz
            for u in ships:
                if u.id in self.prev_hp and (self.prev_hp[u.id] - u.hp) > self._explainable_dmg(u, hostiles, dt) + 1e-6:
                    if not self._in_danger(u.pos, types[u.kind], dock):
                        self.fire_hazards.append(u.pos)
                    fresh = True
        enemy_ships = [e for e in hostiles if _is_ship(types[e.kind])]
        any_danger = any(self._in_danger(u.pos, types[u.kind], dock) for u in ships)
        if (fresh or any_danger) and self.mode != "regroup":
            self.mode, self.shore_guard_events = "regroup", self.shore_guard_events + 1
        if self.mode == "regroup" and not any_danger and ships:
            at_rally = sum(dist(u.pos, rally) <= 4.5 for u in ships)
            if at_rally == len(ships) or at_rally >= 3:
                self.mode, self.regroup_cycles = "contest", self.regroup_cycles + 1
        harbor_foes = [e for e in enemy_ships if dist(e.pos, mouth) <= 9.0]
        for u in ships:
            uspec = types[u.kind]
            safe = [e for e in enemy_ships if not self._in_danger(e.pos, uspec, dock)]
            if self._in_danger(u.pos, uspec, dock):
                _emit(orders, u, "move", point=rally)
            elif harbor_foes:
                _emit(orders, u, "attack", target=_nearest(u, harbor_foes).id)
            elif self.mode == "regroup":
                near = [e for e in safe if dist(u.pos, e.pos) <= uspec.reach + 1.5]
                _emit(orders, u, "move", point=rally) if dist(u.pos, rally) > 2.2 else (_emit(orders, u, "attack", target=_nearest(u, near).id) if near else _emit(orders, u, "guard"))
            elif self.mode == "engage" and u.id in self.vanguard_ids:
                _emit(orders, u, "attack", target=_nearest(u, safe).id) if safe else (_emit(orders, u, "assault", point=ch) if dist(u.pos, ch) > 2.5 else _emit(orders, u, "guard"))
            elif sum(dist(u.pos, a.pos) <= 7.0 for a in ships) < min(2, len(ships)) and dist(u.pos, rally) > 3.5:
                _emit(orders, u, "move", point=rally)
            elif safe and any(dist(e.pos, ch) <= 12.0 or dist(u.pos, e.pos) <= 9.0 for e in safe):
                _emit(orders, u, "attack", target=_nearest(u, safe).id)
            else:
                _emit(orders, u, "assault", point=ch) if dist(u.pos, ch) > 2.5 else _emit(orders, u, "guard")
        self.prev_tick, self.prev_hostiles = view.tick, hostiles
        self.prev_hp, self.prev_pos = {u.id: u.hp for u in ships}, {u.id: u.pos for u in ships}
        return tuple(orders.values())

class PluggableAttackerPolicy:
    """Reuses unmodified AttackerPolicy for economy/tower/relief fire_ships; swaps combat galley fleet."""
    def __init__(self, base: AttackerPolicy, fleet: GuardedFleetController, rules: Rules):
        self.base, self.fleet, self.rules, self.relief_ids = base, fleet, rules, None

    def __call__(self, view: View) -> tuple[Order, ...]:
        if self.relief_ids is None:
            self.relief_ids = {u.id for u in view.own if u.kind == "fire_ship" and not u.inside}
        controlled = {u.id for u in view.own if not u.inside and _warship(self.rules.types[u.kind]) and u.id not in self.relief_ids}
        out = {o.actor: o for o in self.base(view) if o.actor not in controlled}
        for order in self.fleet(replace(view, own=tuple(u for u in view.own if u.id not in self.relief_ids))):
            out[order.actor] = order
        return tuple(out.values())

class _FleetDiagnostics:
    """Read-only per-tick metrics: attacker channel hold, isolated losses, port exits, fort exposure."""
    def __init__(self, cfg: ChainConfig, coast: CoastMap, world: World):
        self.cfg, self.coast, self.offset = cfg, coast, 0
        self.vanguard_ids = {u.id for u in world.units.values() if u.owner == cfg.attacker and u.kind == "galley" and not u.inside}
        self.dock_id = next(u.id for u in world.units.values() if u.owner == cfg.attacker and u.kind == "dock")
        self.dock_pos = world.units[self.dock_id].pos
        self.fort_id = next((u.id for u in world.units.values() if u.owner == cfg.defender and u.kind == "castle"), None)
        self.trained_ships, self.exited_ships, self.ships_in_fort_zone = set(), set(), set()
        self.isolated_losses = self.vanguard_losses = self.channel_att_ticks = self.post_open_att_ticks = self.fort_ticks = 0

    def sample(self, world: World) -> None:
        types = world.rules.types
        live_att = [u for u in world.units.values() if u.owner == self.cfg.attacker and not u.inside and _is_ship(types[u.kind])]
        for ev in world.events[self.offset :]:
            if ev["event"] == "trained" and ev["owner"] == self.cfg.attacker and ev["actor"] == self.dock_id:
                self.trained_ships.add(ev["target"])
            elif ev["event"] == "death" and ev["owner"] == self.cfg.attacker and _is_ship(types[ev["kind_name"]]):
                self.vanguard_losses += int(ev["actor"] in self.vanguard_ids)
                self.isolated_losses += int(not any(dist(u.pos, tuple(ev["pos"])) <= 6.0 for u in live_att))
        self.offset = len(world.events)
        self.exited_ships.update(s for s in self.trained_ships - self.exited_ships if s in world.units and dist(world.units[s].pos, self.dock_pos) >= self.cfg.exit_radius)
        ch, gr, def_in, att_in = self.coast.channel_center, types["galley"].radius, False, False
        for u in world.units.values():
            spec = None if u.inside else world.spec(u)
            if spec and _is_ship(spec) and spec.attack and spec.minimum <= max(0.0, dist(u.pos, ch) - spec.radius - gr) <= spec.reach + 2.0:
                def_in |= u.owner == self.cfg.defender
                att_in |= u.owner == self.cfg.attacker
        self.channel_att_ticks += int(att_in and not def_in)
        self.post_open_att_ticks += int(att_in and (world.tick / world.hz) >= 30.0)
        if self.fort_id in world.units:
            fort = world.units[self.fort_id]
            in_range = [u.id for u in live_att if separation(fort, u, world.spec(fort), world.spec(u)) <= world.spec(fort).reach + 1e-6]
            self.ships_in_fort_zone.update(in_range)
            self.fort_ticks += int(bool(in_range))

def build_attacker(policy: str, coast: CoastMap, rules: Rules):
    base = AttackerPolicy(coast, rules, "unblock")
    if policy == "blind_chase":
        return base
    if policy == "guarded_regroup":
        return PluggableAttackerPolicy(base, GuardedFleetController(PublicSeaBrief.from_coast(coast), rules), rules)
    raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")

def run_trial(cfg: ChainConfig, policy: str, *, world: World, coast: CoastMap, attacker_policy=None) -> dict:
    """Execute one forked trial using unmodified DefenderPolicy and ChainReferee."""
    w, attacker = world.fork(), build_attacker(policy, coast, world.rules) if attacker_policy is None else attacker_policy
    init_hash, policies = w.checksum(), {cfg.defender: DefenderPolicy(coast, w.rules, cfg.defender_doctrine), cfg.attacker: attacker}
    ref, diag, step = ChainReferee(cfg, coast, w), _FleetDiagnostics(cfg, coast, w), max(1, round(cfg.interval_s * w.hz))
    while w.outcome is None and w.tick < w.limit:
        if w.tick % step == 0:
            batch = {s: o for s in sorted(policies) if not w.players[s].defeated and (o := tuple(policies[s](w.observe(s))))}
            if batch:
                ref.record_commands(batch); w.issue(batch)
        w.step(); ref.sample_tick(w); diag.sample(w)
    base, post_open_s, fleet_src = ref.summarize(w, initial_checksum=init_hash), round(diag.post_open_att_ticks / w.hz, 4), getattr(attacker, "fleet", attacker)
    alive_att = sum(u.owner == cfg.attacker and not u.inside and _is_ship(w.spec(u)) for u in w.units.values())
    can_relaunch = bool(diag.exited_ships) and (not base["stages"]["port_blockade"]["triggered"] or base["release"]["post_release_exited"] > 0)
    reengaged = post_open_s >= 5.0
    return {
        "policy": policy, "variant": cfg.variant, "seed": cfg.seed, "reverse": cfg.reverse, "initial_checksum": init_hash, "final_checksum": base["final_checksum"],
        "fort": {"present": base["lure"]["fort_present"], "shots": base["lure"]["fort_shots"], "damage": base["lure"]["fort_damage"], "kills": base["lure"]["fort_kills"], "losses_in_range": base["lure"]["losses_in_fort_range"], "ships_entered_range": len(diag.ships_in_fort_zone), "exposure_s": round(diag.fort_ticks / w.hz, 4)},
        "fleet": {"vanguard_losses": diag.vanguard_losses, "isolated_losses": diag.isolated_losses, "attacker_losses_total": base["channel"]["attacker_warship_losses_total"], "defender_losses_total": base["channel"]["defender_warship_losses_total"], "attacker_alive_end": alive_att, "shore_guard_events": getattr(fleet_src, "shore_guard_events", 0), "regroup_cycles": getattr(fleet_src, "regroup_cycles", 0)},
        "channel": {"attacker_held_s": round(diag.channel_att_ticks / w.hz, 4), "defender_held_s": base["channel"]["channel_defender_held_s"], "contested_s": base["channel"]["channel_contested_s"], "post_opening_active_s": post_open_s, "reengaged_active": reengaged},
        "port": {"blockade_triggered": base["stages"]["port_blockade"]["triggered"], "blockade_sealed_s": base["blockade"]["blockade_sealed_s"], "sealed_stalled_s": base["blockade"]["sealed_stalled_s"], "trained_ships": len(diag.trained_ships), "exited_ships": len(diag.exited_ships), "post_release_exited": base["release"]["post_release_exited"], "can_relaunch": can_relaunch},
        "integrity": {"accounting_ok": base["economy"]["accounting_ok"], "rejected_orders": base["economy"]["rejected_orders"], "unfinished": base["outcome"]["unfinished"], "timed_out": base["outcome"]["timed_out"], "active_hold_ok": reengaged and can_relaunch and base["economy"]["accounting_ok"]},
    }

def _summarize_group(grp: list[dict]) -> dict:
    by_seed: dict[int, dict[bool, dict]] = {}
    for r in grp:
        by_seed.setdefault(r["seed"], {})[r["reverse"]] = r
    pairs, avg = [p for p in by_seed.values() if set(p) == {False, True}], lambda s, k: round(mean(r[s][k] for r in grp), 3)
    return {
        "runs": len(grp), "mirror_pairs": len(pairs), "mirror_diffs": sum(any(p[False][k] != p[True][k] for k in ("fort", "fleet", "channel", "port")) for p in pairs),
        "mean_fort_damage": avg("fort", "damage"), "mean_fort_losses": avg("fort", "losses_in_range"), "mean_vanguard_losses": avg("fleet", "vanguard_losses"),
        "mean_isolated_losses": avg("fleet", "isolated_losses"), "mean_attacker_losses": avg("fleet", "attacker_losses_total"), "mean_defender_losses": avg("fleet", "defender_losses_total"),
        "mean_channel_att_s": avg("channel", "attacker_held_s"), "mean_channel_def_s": avg("channel", "defender_held_s"), "mean_channel_contested_s": avg("channel", "contested_s"),
        "mean_post_opening_active_s": avg("channel", "post_opening_active_s"), "shore_guard_triggered_runs": sum(r["fleet"]["shore_guard_events"] > 0 for r in grp),
        "blockade_runs": sum(r["port"]["blockade_triggered"] for r in grp), "mean_exited_ships": avg("port", "exited_ships"), "can_relaunch_runs": sum(r["port"]["can_relaunch"] for r in grp),
        "active_hold_ok_runs": sum(r["integrity"]["active_hold_ok"] for r in grp), "accounting_ok_runs": sum(r["integrity"]["accounting_ok"] for r in grp),
        "rejected_orders_total": sum(r["integrity"]["rejected_orders"] for r in grp), "unfinished_runs": sum(r["integrity"]["unfinished"] for r in grp),
    }

def run_matrix(*, variants: tuple[str, ...] = DEFAULT_VARIANTS, seeds: tuple[int, ...] = DEFAULT_SEEDS, mirrors: tuple[bool, ...] = (False, True), policies: tuple[str, ...] = POLICIES, hz: int = DEFAULT_HZ, limit_s: float = DEFAULT_LIMIT_S, rules: Rules | None = None) -> dict:
    """Run paired comparisons from identical initial snapshots per (variant, seed, reverse)."""
    rules, runs = Rules.load() if rules is None else rules, []
    for variant in variants:
        for seed in seeds:
            for reverse in mirrors:
                cfg = ChainConfig(variant=variant, seed=seed, reverse=reverse, hz=hz, limit_s=limit_s)
                base_world, coast = setup_world(cfg, rules=rules)
                snap_hash = base_world.checksum()
                for pol in policies:
                    runs.append(run_trial(cfg, pol, world=base_world, coast=coast))
                    if base_world.checksum() != snap_hash:
                        raise AssertionError("base snapshot mutated during forked run")
    return {
        "schema": SCHEMA, "rules": rules.fingerprint, "seeds": list(seeds), "mirrors": list(mirrors), "variants": list(variants), "policies": list(policies),
        "total_runs": len(runs), "all_accounting_ok": all(r["integrity"]["accounting_ok"] for r in runs), "rejected_orders_total": sum(r["integrity"]["rejected_orders"] for r in runs),
        "runs_sha256": digest(runs), "summary": {f"{v}:{p}": _summarize_group([r for r in runs if r["variant"] == v and r["policy"] == p]) for v in variants for p in policies}, "runs": runs,
    }

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="41,53"); ap.add_argument("--variants", default="baseline,no_fort")
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--hz", type=int, default=DEFAULT_HZ); ap.add_argument("--limit-s", type=float, default=DEFAULT_LIMIT_S)
    ap.add_argument("--output", type=Path, default=None); ap.add_argument("--compact", action="store_true")
    args = ap.parse_args(argv)
    if args.output is not None and (args.output.exists() or args.output.is_symlink()):
        ap.error(f"refusing to overwrite existing output path: {args.output}")
    try:
        seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
        variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
        if not seeds or not variants:
            raise ValueError("seeds and variants cannot be empty")
        payload = run_matrix(variants=variants, seeds=seeds, mirrors=(False, True) if args.mirror else (False,), hz=args.hz, limit_s=args.limit_s)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_new_file(args.output, json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    print(json.dumps({k: v for k, v in payload.items() if k != "runs"} if args.compact else payload, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if payload["all_accounting_ok"] and payload["rejected_orders_total"] == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())
