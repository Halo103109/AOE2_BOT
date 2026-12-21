"""Pluggable View-only short-step town-fire guard for melee raiders in AOE2 Sim."""
from __future__ import annotations

import argparse
import json
from math import ceil, dist, hypot
from pathlib import Path
from random import Random

from sim import Grid, Order, Rules, Slot, View, World
from sim.combat import can_target, damage
from sim.economy import audit
from sim.rules import digest, integer
from sim.run import run
from tools.sim_output import write_new_file
from tools.sim_tactics import HEIGHT, WIDTH, Tactic, _lanes, setup as tactics_setup

SCHEMA = "sim.town_guard.v1"
SCENARIOS = ("outer_safe", "near_bait", "hidden_fire", "no_defense", "empty_tc", "re_harass")
ARMS = ("raw", "guard", "retreat")
STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def edge_gap(a, b, sa, sb):
    """Box/circle edge separation matching sim.combat.separation from public Specs."""
    w = (sa.footprint + sb.footprint) / 2
    r = (0 if sa.footprint else sa.radius) + (0 if sb.footprint else sb.radius)
    return max(0.0, hypot(max(0.0, abs(a[0] - b[0]) - w), max(0.0, abs(a[1] - b[1]) - w)) - r)


def _forts(view: View, types):
    allies = set(view.allies)
    return [c for c in (*view.visible, *view.memory)
            if c.owner not in allies and c.finished and types[c.kind].footprint and types[c.kind].attack]


def _unsafe(pos, spec, forts, hazards, types, margin):
    return (any(edge_gap(f.pos, pos, types[f.kind], spec) <= types[f.kind].reach + margin for f in forts)
            or any(dist(h, pos) <= 4.0 for h, _ in hazards))


def _path_unsafe(start, goal, spec, forts, hazards, types, margin):
    n = max(2, ceil(dist(start, goal) / 1.5))
    return any(_unsafe((start[0] + (goal[0] - start[0]) * i / n, start[1] + (goal[1] - start[1]) * i / n),
                       spec, forts, hazards, types, margin) for i in range(1, n + 1))


def _clamp(pos, bounds):
    return (min(bounds[0] - 0.5, max(0.5, pos[0])), min(bounds[1] - 0.5, max(0.5, pos[1])))


def _detour(start, goal, spec, forts, hazards, types, margin, bounds):
    threats = [(f.pos, types[f.kind].reach + margin + types[f.kind].footprint / 2 + spec.radius + 1.0) for f in forts]
    threats += [(h, 4.5) for h, _ in hazards]
    cands = []
    vx, vy = goal[0] - start[0], goal[1] - start[1]
    norm = hypot(vx, vy)
    if norm > 1e-6:
        px, py = -vy / norm, vx / norm
        for pos, rad in threats:
            rx, ry = start[0] - pos[0], start[1] - pos[1]
            rn = hypot(rx, ry) or 1.0
            for sign in (-1, 1):
                for ax, ay in ((sign * px, sign * py), (rx / rn + sign * px, ry / rn + sign * py)):
                    an = hypot(ax, ay) or 1.0
                    w = _clamp((pos[0] + ax / an * rad, pos[1] + ay / an * rad), bounds)
                    if not _unsafe(w, spec, forts, hazards, types, margin) and not _path_unsafe(start, w, spec, forts, hazards, types, 0.15):
                        cands.append(((round(dist(start, w) + dist(w, goal), 6), round(w[1], 6)), w))
    if not cands:
        for dx, dy in STEPS:
            s = 3.0 / hypot(dx, dy)
            p = _clamp((start[0] + dx * s, start[1] + dy * s), bounds)
            if not _unsafe(p, spec, forts, hazards, types, margin):
                clear = min((dist(p, t) for t, _ in threats), default=0.0)
                cands.append(((round(dist(p, goal), 6), -round(clear, 6), round(p[1], 6)), p))
    if cands:
        return min(cands)[1]
    if not threats:
        return _clamp(goal, bounds)
    near = min(threats, key=lambda item: (round(dist(start, item[0]), 6), round(item[0][1], 6)))[0]
    ux, uy = start[0] - near[0], start[1] - near[1]
    un = hypot(ux, uy) or 1.0
    return _clamp((start[0] + 4.0 * ux / un, start[1] + 4.0 * uy / un), bounds)


class Raider:
    """Shared baseline controller: knights charge the nearest visible worker or enemy."""

    def __init__(self, patrol, *, base=None, kinds=("knight",)):
        self.patrol, self.base, self.kinds = patrol, base, frozenset(kinds)

    def __call__(self, view: View):
        plan = {o.actor: o for o in (self.base(view) if self.base else ())}
        enemies = [c for c in view.visible if c.owner not in view.allies]
        for u in view.own:
            if u.inside or u.kind not in self.kinds:
                continue
            if enemies:
                tgt = min(enemies, key=lambda c: (c.kind != "villager", c.kind == "town_center",
                                                  round(dist(u.pos, c.pos), 6), c.id))
                order = Order(u.id, "attack", tgt.id)
            else:
                order = Order(u.id, "assault", point=self.patrol) if dist(u.pos, self.patrol) > 0.8 else Order(u.id, "guard")
            if order != u.order:
                plan[u.id] = order
        return tuple(plan.values())


class RetreatGuard:
    """Passive control on the same base: always withdraw melee units to rally."""

    def __init__(self, base, rally, *, kinds=("knight",)):
        self.base, self.rally, self.kinds = base, rally, frozenset(kinds)

    def __call__(self, view: View):
        plan = {o.actor: o for o in self.base(view)}
        for u in view.own:
            if u.inside or u.kind not in self.kinds:
                continue
            order = Order(u.id, "move", point=self.rally) if dist(u.pos, self.rally) > 1.2 else Order(u.id, "guard")
            plan.pop(u.id, None)
            if order != u.order:
                plan[u.id] = order
        return tuple(plan.values())


class TownGuard:
    """Pluggable short-step guard using only View facts and bounded per-unit memory."""

    def __init__(self, base, rules: Rules, *, rally=None, bounds=(WIDTH, HEIGHT),
                 kinds=("knight",), buffer=1.2, hazard_s=25.0, regroup_s=1.0, max_hazards=8):
        self.base, self.types = base, rules.types
        self.rally, self.bounds, self.kinds = rally, bounds, frozenset(kinds)
        self.buffer, self.hazard_s, self.regroup_s, self.max_hazards = buffer, hazard_s, regroup_s, max_hazards
        self.prev_hp, self.prev_tick, self.hazards = {}, None, []
        self.retreating, self.regroup_since, self.triggers = set(), None, []
        self.regrouped = self.re_engaged = False

    def _note(self, tick, label):
        self.triggers = (self.triggers + [(tick, label)])[-self.max_hazards:]

    def __call__(self, view: View):
        plan = {o.actor: o for o in self.base(view)}
        actors = [u for u in view.own if not u.inside and u.kind in self.kinds]
        if not actors:
            return tuple(plan.values())
        if self.rally is None:
            self.rally = _clamp((sum(u.pos[0] for u in actors) / len(actors),
                                 sum(u.pos[1] for u in actors) / len(actors)), self.bounds)
        dt = max(1, view.tick - self.prev_tick) / view.hz if self.prev_tick is not None else 1 / view.hz
        self.prev_tick = view.tick
        self.prev_hp = {u.id: self.prev_hp.get(u.id, u.hp) for u in actors}
        self.retreating &= {u.id for u in actors}
        self.hazards = [(p, exp) for p, exp in self.hazards if view.tick < exp][-self.max_hazards:]
        enemies = [c for c in view.visible if c.owner not in view.allies]
        by_id, forts, hit = {c.id: c for c in enemies}, _forts(view, self.types), False
        for u in actors:
            loss, self.prev_hp[u.id] = self.prev_hp[u.id] - u.hp, u.hp
            if loss <= 0:
                continue
            uspec = self.types[u.kind]
            vis = sum(damage(self.types[e.kind], uspec) * max(1, ceil(dt / self.types[e.kind].reload))
                      for e in enemies if not self.types[e.kind].footprint and self.types[e.kind].attack
                      and can_target(self.types[e.kind], uspec)
                      and edge_gap(e.pos, u.pos, self.types[e.kind], uspec)
                      <= self.types[e.kind].reach + self.types[e.kind].speed * dt + 0.5)
            if loss > vis:
                hit = True
                if not forts or not _unsafe(u.pos, uspec, forts, (), self.types, 0.2):
                    self.hazards = (self.hazards + [(u.pos, view.tick + ceil(self.hazard_s * view.hz))])[-self.max_hazards:]
                self._note(view.tick, "unseen_fire" if not forts else "fort_fire")
                self.retreating.update(a.id for a in actors)
                self.regroup_since = None

        safe_rally = self.rally
        if _unsafe(safe_rally, self.types[actors[0].kind], forts, self.hazards, self.types, self.buffer):
            safe_rally = _detour(safe_rally, safe_rally, self.types[actors[0].kind],
                                 forts, self.hazards, self.types, self.buffer, self.bounds)
        if self.retreating and not hit:
            ready = all(dist(u.pos, safe_rally) <= 1.8
                        and not _unsafe(u.pos, self.types[u.kind], forts, self.hazards, self.types, 0.2)
                        for u in actors if u.id in self.retreating)
            if ready:
                self.regroup_since = view.tick if self.regroup_since is None else self.regroup_since
                if view.tick - self.regroup_since >= ceil(self.regroup_s * view.hz):
                    self.retreating.clear()
                    self.regroup_since, self.regrouped = None, True
            else:
                self.regroup_since = None

        def assign(u, order):
            plan.pop(u.id, None)
            if order != u.order:
                plan[u.id] = order

        for u in actors:
            uspec = self.types[u.kind]
            safe_targets = [e for e in enemies if not self.types[e.kind].footprint
                            and can_target(uspec, self.types[e.kind])
                            and not _unsafe(e.pos, uspec, forts, self.hazards, self.types, self.buffer)]
            if u.id not in self.retreating and _unsafe(u.pos, uspec, forts, (), self.types, 0.15):
                self.retreating.add(u.id)
                self.regroup_since = None
                self._note(view.tick, "inside_fort")
            if u.id in self.retreating:
                if dist(u.pos, safe_rally) > 1.2:
                    dest = (_detour(u.pos, safe_rally, uspec, forts, (), self.types, self.buffer, self.bounds)
                            if _path_unsafe(u.pos, safe_rally, uspec, forts, (), self.types, 0.15) else safe_rally)
                    assign(u, Order(u.id, "move", point=dest))
                else:
                    assign(u, Order(u.id, "guard"))
                continue
            eff = plan.get(u.id, u.order)
            tgt = by_id.get(eff.target) if eff.verb == "attack" else None
            goal = tgt.pos if tgt else (eff.point if eff.verb in ("move", "assault") else None)
            unreachable = tgt is not None and not can_target(uspec, self.types[tgt.kind])
            if unreachable or (goal is not None and _unsafe(goal, uspec, forts, self.hazards, self.types, self.buffer)):
                if safe_targets:
                    pick = min(safe_targets, key=lambda c: (c.kind != "villager", round(dist(u.pos, c.pos), 6), c.id))
                    if _path_unsafe(u.pos, pick.pos, uspec, forts, self.hazards, self.types, self.buffer):
                        assign(u, Order(u.id, "move", point=_detour(u.pos, pick.pos, uspec, forts,
                                                                    self.hazards, self.types, self.buffer, self.bounds)))
                    else:
                        assign(u, Order(u.id, "attack", pick.id))
                        self.re_engaged |= self.regrouped
                elif dist(u.pos, safe_rally) > 1.2:
                    self.retreating.add(u.id)
                    self.regroup_since = None
                    self._note(view.tick, "unsafe_target")
                    assign(u, Order(u.id, "move", point=safe_rally))
                else:
                    assign(u, Order(u.id, "guard"))
            elif goal is not None and _path_unsafe(u.pos, goal, uspec, forts, self.hazards, self.types, self.buffer):
                assign(u, Order(u.id, "move", point=_detour(u.pos, goal, uspec, forts,
                                                            self.hazards, self.types, self.buffer, self.bounds)))
            elif tgt is not None and self.regrouped:
                self.re_engaged = True
        return tuple(plan.values())


def _defender_bot(moves):
    return lambda view: tuple(
        Order(u.id, "move", point=moves[u.id][1]) for u in view.own
        if u.id in moves and view.tick >= moves[u.id][0] * view.hz
        and dist(u.pos, moves[u.id][1]) > 0.2 and u.order != Order(u.id, "move", point=moves[u.id][1]))


def build_scene(scenario: str, *, seed: int = 0, reverse: bool = False, rules: Rules | None = None,
                hz: int = 4, limit_s: int = 35):
    """Small conflicting raid scenes on tools.sim_tactics.Lane and sim.World."""
    if scenario not in SCENARIOS or type(reverse) is not bool:
        raise ValueError(f"invalid scenario {scenario!r} or reverse flag")
    integer(seed)
    rules = rules or Rules.load()
    lane = _lanes(Tactic("forward_tc"), seed, reverse)[0]
    rng = Random(f"town_guard/{seed}")
    jx, jy = rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15)
    slots = [Slot(1, team=1, age=3, facing=lane.direction), Slot(2, team=2, age=3, facing=-lane.direction)]
    w = World(Grid.plain(WIDTH, HEIGHT), slots, seed=seed, rules=rules, hz=hz, limit_s=limit_s, trace=True)
    pt = lambda x, y: lane.point(x, y, far=True)
    rally, patrol, moves = pt(-13.5, 0.0), pt(-9.5, 0.0), {}
    for dy in (-0.7, 0.7):
        w.spawn(1, "knight", pt(-10.8 + jx, dy + jy))
    if scenario in ("outer_safe", "near_bait", "empty_tc", "re_harass"):
        w.spawn(1, "scout", pt(-8.6, 0.0))
    if scenario != "no_defense":
        w.spawn(2, "town_center", pt(0.0, 0.0), garrison=0 if scenario == "empty_tc" else 8)
    if scenario == "outer_safe":
        w.spawn(2, "villager", pt(-8.5 + jx, 8.2 + jy))
    elif scenario in ("near_bait", "empty_tc"):
        moves[w.spawn(2, "villager", pt(-6.0 + jx, jy))] = (1.0, pt(-3.5, jy))
    elif scenario in ("hidden_fire", "no_defense"):
        w.spawn(2, "villager", pt(-6.8 + jx, jy))
        moves[w.spawn(2, "villager", pt(-5.8 + jx, 0.5 + jy))] = (3.0, pt(-3.5, 0.5 + jy))
    elif scenario == "re_harass":
        moves[w.spawn(2, "villager", pt(-6.0 + jx, jy))] = (1.0, pt(-3.5, jy))
        moves[w.spawn(2, "villager", pt(-5.0 + jx, 4.5 + jy))] = (5.0, pt(-8.8, 8.4))
    return w, rally, patrol, _defender_bot(moves)


def _metrics(w: World, seat: int, foe: int, ctrl):
    spawns = {e["actor"]: (e["owner"], e["kind_name"]) for e in w.events if e["event"] == "spawn"}
    dmg = lambda owner, kind, weapon=None: sum(
        e["damage"] for e in w.events if e["event"] == "damage"
        and spawns[e["target"]] == (owner, kind) and (weapon is None or e["weapon"] == weapon))
    swings = sum(e["event"] == "fire" and spawns[e["actor"]] == (seat, "knight") for e in w.events)
    return dict(
        final=w.checksum(), rejected=sum(e["event"] == "rejected" and e["owner"] == seat for e in w.events),
        worker_kills=w.losses[foe, "villager"], knight_deaths=w.losses[seat, "knight"],
        worker_damage=dmg(foe, "villager"), knight_damage=dmg(seat, "knight"),
        tc_damage=dmg(seat, "knight", "town_center"), never_engaged=int(swings == 0),
        regrouped=bool(getattr(ctrl, "regrouped", False)), re_engaged=bool(getattr(ctrl, "re_engaged", False)),
        triggers=[t for _, t in getattr(ctrl, "triggers", ())[:4]],
    )


def evaluate(scenario: str, *, seed: int = 0, reverse: bool = False, rules: Rules | None = None, interval: float = 0.5):
    """Compare raw, guard and retreat arms from one identical World snapshot."""
    rules = rules or Rules.load()
    w0, rally, patrol, defender = build_scene(scenario, seed=seed, reverse=reverse, rules=rules)
    initial, rows = w0.checksum(), {}
    for arm in ARMS:
        w, base = w0.fork(), Raider(patrol)
        ctrl = (base if arm == "raw" else RetreatGuard(base, rally) if arm == "retreat"
                else TownGuard(base, rules, rally=rally))
        run(w, {1: ctrl, 2: defender}, interval=interval)
        audit(w)
        rows[arm] = _metrics(w, 1, 2, ctrl)
    raw, g = rows["raw"], rows["guard"]
    for row in rows.values():
        row["missed_kills"] = max(0, raw["worker_kills"] - row["worker_kills"])
        row["missed_damage"] = max(0, raw["worker_damage"] - row["worker_damage"])
    fail = (
        "rejected_order" if g["rejected"] else
        "missed_safe_worker_or_lost_knight" if scenario in ("outer_safe", "no_defense") and (g["worker_kills"] < 1 or g["knight_deaths"]) else
        "failed_near_bait_protection" if scenario == "near_bait" and (g["knight_deaths"] or g["tc_damage"] > 0 or not g["regrouped"]) else
        "failed_hidden_fire_retreat" if scenario == "hidden_fire" and (g["knight_deaths"] or g["tc_damage"] >= raw["tc_damage"] or not g["regrouped"]) else
        "failed_regroup_re_harass" if scenario == "re_harass" and (g["knight_deaths"] or not g["regrouped"] or not g["re_engaged"] or g["worker_kills"] < 1) else
        "false_caution_unobservable_empty_tc" if scenario == "empty_tc" and g["worker_kills"] < raw["worker_kills"] else None
    )
    return dict(scenario=scenario, seed=seed, reverse=reverse, initial=initial, arms=rows, guard_failure=fail)


def tactics_plug(*, active: bool = True, seed: int = 0, reverse: bool = False, rules: Rules | None = None):
    """Plug the same TownGuard directly onto tools.sim_tactics forward_tc after TC completion."""
    rules = rules or Rules.load()
    cfg = Tactic("forward_tc", "early", active=active, limit_s=95, hz=4)
    w, bots = tactics_setup(cfg, seed=seed, reverse=reverse, rules=rules)
    run(w, bots, until=54)
    lane = _lanes(cfg, seed, reverse)[0]
    rally, patrol = lane.point(4.0, -5.0, far=True), lane.point(-6.0, 0.0, far=True)
    for dy in (-5.5, -4.2):
        w.spawn(1, "knight", lane.point(2.5, dy, far=True))
    initial, out = w.checksum(), {}
    for arm in ("raw", "guard"):
        branch, base = w.fork(), Raider(patrol, base=bots[1])
        ctrl = base if arm == "raw" else TownGuard(base, rules, rally=rally)
        run(branch, {1: ctrl, 2: bots[2]}, interval=0.5)
        audit(branch)
        out[arm] = _metrics(branch, 1, 2, ctrl)
    return dict(tactic="forward_tc", active=active, seed=seed, reverse=reverse, initial=initial, arms=out)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scenario", choices=SCENARIOS, nargs="+", default=SCENARIOS)
    cli.add_argument("--seed", type=int, nargs="+", default=[0])
    cli.add_argument("--mirror", action="store_true")
    cli.add_argument("--tactics", action="store_true", help="also run tools.sim_tactics forward_tc plug-in")
    cli.add_argument("--rules", type=Path)
    cli.add_argument("--output", type=Path, help="new JSON path for full report")
    args = cli.parse_args(argv)
    try:
        rules = Rules.load(args.rules)
        rows = [evaluate(sc, seed=s, reverse=rev, rules=rules)
                for sc in args.scenario for s in args.seed
                for rev in ((False, True) if args.mirror else (False,))]
        plug = ([tactics_plug(active=flag, seed=args.seed[0], reverse=rev, rules=rules)
                 for flag in (True, False) for rev in ((False, True) if args.mirror else (False,))]
                if args.tactics else [])
        failures = [[r["scenario"], r["seed"], r["reverse"], r["guard_failure"]] for r in rows if r["guard_failure"]]
        report = dict(schema=SCHEMA, rules=rules.fingerprint, runs=len(rows),
                      failures=failures, digest=digest(rows), rows=rows, tactics=plug)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_new_file(args.output, json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=2))
    except (TypeError, KeyError, ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
