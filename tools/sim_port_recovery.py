"""Reversible port-recovery diagnostic on top of tools.sim_coast_chain.

Replays the upstream chain with its own World, controllers, referee and configs, adds a read-only
per-tick probe of one seat's docks, and separates three reasons a paid ship does not reach open
water: own congestion (only allied hulls on every berth), interception (launched ship takes hostile
damage before clearing exit_radius) and lost exit (only hostile hulls on every berth, or dock lost
with paid jobs). Docks, jobs and owners come from seat events, never from coordinates. Each replay
must reproduce the upstream run summary byte for byte. Standard library only; offline research proxy.
"""
from __future__ import annotations

import argparse
import json
import os
from math import floor, hypot
from pathlib import Path

from sim import Rules
from sim.dropoff import adjacent_berths
from sim.economy import upgraded
from sim.rules import digest
from tools.sim_coast_chain import ChainConfig, ChainReferee, build_policies, run_chain, setup_world
from tools.sim_output import write_new_file

SCHEMA, EVENT_VARIANTS, CONTROL = "port_recovery.v1", ("baseline", "port_switch"), "no_blockade"
CATS, ZERO4 = ("sealed", "self", "mixed", "pop", "unexplained"), (0, 0, 0, 0)


def _sum4(vecs) -> list[int]:
    return [sum(col) for col in zip(*vecs)] if vecs else [0, 0, 0, 0]


def _sub4(a, b) -> list[int]:
    return [x - y for x, y in zip(a, b)]


def _econ_snap(player) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    return (tuple(player.stock), tuple(player.totals.get("delivered", ZERO4)),
            tuple(player.totals.get("spent", ZERO4)))


class PortProbe:
    """Read-only seat-event probe. Paid jobs are rebuilt FIFO from queued/trained/cancelled/interrupted."""

    def __init__(self, world, seat: int, exit_radius: float):
        self.seat, self.exit_radius, self.offset = seat, exit_radius, 0
        self.allies = {s for s in world.players if world.allied(s, seat)}
        self.docks: dict[int, dict] = {}
        self.owners: dict[int, tuple[int, str]] = {}
        self.jobs: list[dict] = []
        self.wait: dict[str, list[int]] = {c: [] for c in CATS}
        self.launch: dict[int, dict] = {}
        self.hits: list[tuple[int, int, int, float]] = []
        self.deaths: dict[int, int] = {}
        self.fifo_mismatch = 0
        self.econ: dict[int, tuple] = {world.tick: _econ_snap(world.players[seat])}
        self._events(world, primary=True)

    def _events(self, w, primary: bool = False) -> None:
        for ev in w.events[self.offset:]:
            kind, actor, tick = ev["event"], ev["actor"], ev["tick"]
            dock = self.docks.get(actor)
            if kind == "spawn":
                self.owners[actor] = (ev["owner"], ev["kind_name"])
                if ev["owner"] == self.seat and ev["kind_name"] == "dock":
                    self.docks[actor] = {"primary": primary, "berths": None, "fifo": []}
            elif kind == "queued" and dock:
                job = {"dock": actor, "primary": dock["primary"], "item": ev["item"], "cost": list(ev["cost"]),
                       "queued": tick, "end": None, "outcome": "pending", "ship": None, "refund": [0] * 4,
                       "wait": dict.fromkeys(CATS, 0)}
                dock["fifo"].append(job)
                self.jobs.append(job)
            elif kind in ("trained", "cancelled", "interrupted") and dock:
                idx = ev.get("index", 0) if kind == "cancelled" else 0
                if 0 <= idx < len(dock["fifo"]):
                    job = dock["fifo"].pop(idx)
                    job["end"], job["outcome"] = tick, {"trained": "launched", "cancelled": "skipped"}.get(kind, "lost")
                    if kind == "trained":
                        job["ship"] = ev["target"]
                        self.launch[ev["target"]] = {"tick": tick, "dock": actor, "exit": None, "job": job}
                    elif kind == "cancelled":
                        job["refund"] = list(ev["refund"])
            elif kind == "damage" and ev["damage"] > 0:
                self.hits.append((tick, actor, ev["target"], float(ev["damage"])))
            elif kind == "death":
                self.deaths[actor] = tick
        self.offset = len(w.events)

    def sample(self, w) -> None:
        self._events(w)
        player = w.players[self.seat]
        self.econ[w.tick] = _econ_snap(player)
        for uid, dock in self.docks.items():
            unit = w.units.get(uid)
            if unit is None or unit.builders_needed:
                continue
            if dock["berths"] is None:
                dock["berths"], dock["pos"] = adjacent_berths(w.grid, unit, w.spec(unit), "water"), unit.pos
            self.fifo_mismatch += len(unit.queue) != len(dock["fifo"])
            head = unit.queue[0] if unit.queue else None
            if head is None or head.ticks or head.item in w.rules.techs:
                continue
            occ: dict[tuple, set] = {}
            for v in w.units.values():
                cell = (floor(v.x), floor(v.y))
                if not v.inside and cell in dock["berths"] and not w.spec(v).footprint:
                    occ.setdefault(cell, set()).add(w.allied(v.owner, self.seat))
            sides = frozenset().union(*occ.values()) if occ else frozenset()
            if player.pop + player.types[upgraded(w, player, head.item)].pop > player.limit:
                cat = "pop"
            elif len(occ) < len(dock["berths"]):
                cat = "unexplained"
            else:
                cat = {frozenset({False}): "sealed", frozenset({True}): "self"}.get(sides, "mixed")
            self.wait[cat].append(w.tick)
            if dock["fifo"]:
                dock["fifo"][0]["wait"][cat] += 1
        for sid, row in self.launch.items():
            ship, pos = w.units.get(sid), self.docks[row["dock"]].get("pos")
            if row["exit"] is None and ship is not None and not ship.inside and pos is not None:
                if hypot(ship.x - pos[0], ship.y - pos[1]) >= self.exit_radius:
                    row["exit"] = w.tick

    def hostile(self, uid: int) -> bool:
        return uid in self.owners and self.owners[uid][0] not in self.allies

    def _intercepted(self, sid: int, end: int) -> bool:
        limit = end + 1 if self.launch[sid]["exit"] is None else self.launch[sid]["exit"]
        return any(t < limit and g == sid and self.hostile(src) for t, src, g, _ in self.hits)

    def recovery(self) -> tuple[int | None, str]:
        if not self.wait["sealed"]:
            return None, "none"
        first = self.wait["sealed"][0]
        own = [(r["tick"], "unblock") for r in self.launch.values() if r["job"]["wait"]["sealed"]]
        alt = [(r["tick"], "port_switch") for r in self.launch.values() if not r["job"]["primary"] and r["tick"] > first]
        return min(own + alt) if (own or alt) else (None, "none")

    def window(self, a: int, b: int, hz: int, survival_ticks: int, end: int) -> dict:
        launched = [s for s, r in self.launch.items() if a <= r["tick"] < b]
        observed = [s for s in launched if self.launch[s]["tick"] + survival_ticks <= end]
        queued = [j for j in self.jobs if a <= j["queued"] < b]
        e0, e1 = self.econ[max(0, min(a, end))], self.econ[max(0, min(b, end))]
        return {
            "queued": len(queued), "queued_paid": _sum4([j["cost"] for j in queued]),
            "delivered": _sub4(e1[1], e0[1]), "spent": _sub4(e1[2], e0[2]),
            "launched": len(launched), "exited": sum(self.launch[s]["exit"] is not None for s in launched),
            "intercepted": sum(self._intercepted(s, end) for s in launched),
            "survived": sum(self.deaths.get(s, end + 1) > self.launch[s]["tick"] + survival_ticks for s in observed),
            "observed": len(observed), "censored": len(launched) - len(observed),
            "wait_s": {c: round(sum(a <= t < b for t in self.wait[c]) / hz, 4) for c in CATS},
            "damage_dealt": round(sum(d for t, src, g, d in self.hits
                                      if a <= t < b and src in self.launch and self.hostile(g)), 4),
        }

    def report(self, anchor: int | None, hz: int, window_ticks: int, survival_ticks: int, end: int) -> dict:
        rec, mode = self.recovery()
        s = lambda t: None if t is None else round(t / hz, 4)
        after = lambda ts: s(min((t for t in ts if anchor is not None and t >= anchor), default=None))
        end_snap = self.econ[end]
        out = {"recovery_s": s(rec), "recovery_mode": mode, "anchor_s": s(anchor),
               "first_sealed_wait_s": s(self.wait["sealed"][0] if self.wait["sealed"] else None),
               "last_sealed_wait_s": s(self.wait["sealed"][-1] if self.wait["sealed"] else None),
               "wait_total_s": {c: round(len(self.wait[c]) / hz, 4) for c in CATS},
               "intercepted_total": sum(self._intercepted(sid, end) for sid in self.launch),
               "final_economy": dict(zip(("stock", "delivered", "spent"), map(list, end_snap)))}
        out["after_anchor"] = {} if anchor is None else {
            "first_queued_s": after(j["queued"] for j in self.jobs),
            "first_launch_s": after(r["tick"] for r in self.launch.values()),
            "first_exit_s": after(r["exit"] for r in self.launch.values() if r["exit"] is not None),
            "first_effective_damage_s": after(t for t, src, g, _ in self.hits if src in self.launch
                                              and self.hostile(g) and self.launch[src]["tick"] >= anchor),
            "first_damage_taken_s": after(t for t, src, g, _ in self.hits if g in self.launch
                                          and self.hostile(src) and self.launch[g]["tick"] >= anchor),
        }
        if anchor is not None:
            out["pre"] = self.window(anchor - window_ticks, anchor, hz, survival_ticks, end)
            out["post"] = self.window(anchor, anchor + window_ticks, hz, survival_ticks, end)
            alive = [sd for sd, r in self.launch.items() if r["tick"] <= anchor < self.deaths.get(sd, end + 1)]
            snap = self.econ[max(0, min(anchor, end))]
            out["at_anchor"] = {"queued": sum(j["queued"] < anchor for j in self.jobs),
                                "launched": sum(r["tick"] <= anchor for r in self.launch.values()),
                                "launched_alive": len(alive),
                                **dict(zip(("stock", "delivered", "spent"), map(list, snap)))}
        by = {o: [j for j in self.jobs if j["outcome"] == o] for o in ("launched", "skipped", "lost", "pending")}
        carried = [j for j in self.jobs if anchor is not None and j["queued"] < anchor
                   and (j["end"] is None or j["end"] >= anchor)]
        paid = _sum4([j["cost"] for j in self.jobs])
        out["jobs"] = {o: len(js) for o, js in by.items()} | {
            "carried_over_anchor": len(carried),
            "carried_launched": sum(j["outcome"] == "launched" for j in carried),
            "carried_pending": sum(j["outcome"] == "pending" for j in carried),
            "paid": paid, "refunded": _sum4([j["refund"] for j in by["skipped"]]),
            "balanced": paid == _sum4([_sum4([j["cost"] for j in js]) for js in by.values()])
            and all(j["refund"] == j["cost"] for j in by["skipped"]),
        }
        out["unattributable"] = ([f"{c}_wait" for c in ("mixed", "unexplained") if self.wait[c]]
                                 + ["queue_fifo_mismatch"] * bool(self.fifo_mismatch)
                                 + ["survival_censored"] * bool(out.get("post", {}).get("censored"))
                                 + ["no_recovery_observed"] * bool(self.wait["sealed"] and rec is None))
        return out


def trace_run(cfg: ChainConfig, world, coast) -> tuple[dict, PortProbe, object]:
    """run_chain's loop on a fork of ``world`` with an extra read-only probe after every tick."""
    w = world.fork()
    initial, policies = w.checksum(), build_policies(cfg, coast, w.rules)
    referee, probe = ChainReferee(cfg, coast, w), PortProbe(w, cfg.attacker, cfg.exit_radius)
    step = max(1, round(cfg.interval_s * w.hz))
    while w.outcome is None and w.tick < w.limit:
        if w.tick % step == 0:
            batch = {s: o for s in sorted(policies) if not w.players[s].defeated
                     and (o := tuple(policies[s](w.observe(s))))}
            if batch:
                referee.record_commands(batch)
                w.issue(batch)
        w.step()
        referee.sample_tick(w)
        probe.sample(w)
    return referee.summarize(w, initial_checksum=initial), probe, w


def pair(seed: int, reverse: bool, *, rules: Rules, window_s: float, raw: list | None = None) -> dict:
    """Event variants and the zero-event control, all forked from one upstream snapshot."""
    base = ChainConfig(seed=seed, reverse=reverse)
    world, coast = setup_world(base, rules=rules)
    traced = {}
    for variant in (*EVENT_VARIANTS, CONTROL):
        cfg = ChainConfig(variant=variant, seed=seed, reverse=reverse)
        summary, probe, end_world = trace_run(cfg, world, coast)
        traced[variant] = (summary, probe, end_world,
                           digest(summary) == digest(run_chain(cfg, rules=rules, world=world, coast=coast)))
    hz, end = world.hz, traced[CONTROL][2].tick
    wt, st, rows = round(window_s * hz), round(base.survival_s * hz), {}
    for variant, (summary, probe, end_world, match) in traced.items():
        anchors = {variant: probe.recovery()[0]} if variant != CONTROL else {
            f"at_{v}": traced[v][1].recovery()[0] for v in EVENT_VARIANTS}
        rows[variant] = {
            "trace_sha256": summary["trace_sha256"], "final_checksum": summary["final_checksum"],
            "upstream_summary_match": match, "accounting_ok": summary["economy"]["accounting_ok"],
            "rejected": summary["commands"]["rejected"], "upstream_release": summary["release"]["mode"],
            "upstream_cross_check": round(len(probe.wait["sealed"]) / hz, 4) == summary["blockade"]["sealed_stalled_s"]
            and round(sum(len(probe.wait[c]) for c in CATS[1:]) / hz, 4) == summary["blockade"]["other_stalled_s"],
            "views": {k: probe.report(a, hz, wt, st, end_world.tick) for k, a in anchors.items()},
        }
        if raw is not None:
            raw.append({"seed": seed, "reverse": reverse, "variant": variant, "wait_ticks": probe.wait,
                        "jobs": probe.jobs, "launch": {str(k): {**v, "job": None} for k, v in probe.launch.items()}})
    ctrl_events = traced[CONTROL][2].events
    for v in EVENT_VARIANTS:
        ev = traced[v][2].events
        idx = next((i for i, (x, y) in enumerate(zip(ev, ctrl_events)) if x != y), min(len(ev), len(ctrl_events)))
        rows[v]["control_diverges_s"] = round(ev[idx]["tick"] / hz, 4) if idx < len(ev) else None
    return {"seed": seed, "reverse": reverse, "hz": hz, "end_tick": end, "window_s": window_s, "variants": rows}


def run(seeds=(41,), mirrors=(False, True), window_s: float = 30.0, rules: Rules | None = None,
        raw: list | None = None) -> dict:
    rules = Rules.load() if rules is None else rules
    pairs = [pair(s, m, rules=rules, window_s=window_s, raw=raw) for s in seeds for m in mirrors]
    rows = [r for p in pairs for r in p["variants"].values()]
    mirror = {f"{s}/{v}": side[False]["variants"][v]["views"] == side[True]["variants"][v]["views"]
              for s in seeds if set(side := {p["reverse"]: p for p in pairs if p["seed"] == s}) == {False, True}
              for v in side[False]["variants"]}
    return {"schema": SCHEMA, "rules": rules.fingerprint, "seeds": list(seeds), "mirrors": list(mirrors),
            "all_upstream_match": all(r["upstream_summary_match"] for r in rows),
            "all_accounting_ok": all(r["accounting_ok"] for r in rows),
            "all_cross_checked": all(r["upstream_cross_check"] for r in rows),
            "all_jobs_balanced": all(v["jobs"]["balanced"] for r in rows for v in r["views"].values()),
            "rejected_total": sum(r["rejected"] for r in rows), "mirror_views_equal": mirror,
            "pairs": pairs, "pairs_sha256": digest(pairs)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", default="41")
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--window-s", type=float, default=30.0)
    ap.add_argument("--raw", type=Path, help="new JSON file for per-tick samples (keep under build/)")
    args = ap.parse_args(argv)
    if args.raw is not None and os.path.lexists(args.raw):
        ap.error(f"refusing to overwrite existing path: {args.raw}")
    if args.window_s <= 0:
        ap.error("--window-s must be positive")
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    if not seeds:
        ap.error("--seeds cannot be empty")
    raw = [] if args.raw is not None else None
    out = run(seeds, (False, True) if args.mirror else (False,), args.window_s, raw=raw)
    if raw is not None:
        args.raw.parent.mkdir(parents=True, exist_ok=True)
        write_new_file(args.raw, json.dumps(raw, ensure_ascii=False) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    ok = all(out[k] for k in ("all_upstream_match", "all_accounting_ok", "all_cross_checked", "all_jobs_balanced"))
    return 0 if ok and out["rejected_total"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
