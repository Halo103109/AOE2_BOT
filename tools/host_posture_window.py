"""Run original scripts with real or legacy posture effects. No reward or sampling."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

from tools import host_development_check as dev

SCHEMA = "ab.host.posture-window.v1"
RULES = (1870, 1871, 2991, 2992, 3023, 3118)
MEASURE = ("stance", "patrol", "assault", "move", "attack", "idle", "cancel", "cancel_job",
           "cancel_build", "retire", "rally", "board", "unload", "return_work", "train",
           "research", "build")
CASES = dev.CASES
startup = dev.multi.startup


def note(host, seat, frame, before, stats, eligible, watched):
    tick, view = frame.step.tick, frame.view
    dev.measure(before, view, tick, stats)
    dev.measure_shelter(before, view, tick, stats, frame)
    data = stats.setdefault("posture", dict(accepted=Counter(), denied=Counter(), first={},
                                            stance_ticks=Counter(), rule_hits=Counter(),
                                            reductions=Counter(), action_ticks=Counter()))
    first = data["first"]
    old = {u.id: u for u in before.own}
    if watched and before.tick % 2 == 0:
        detail = host.scan_summary(seat, rules=RULES)
        if detail["tick"] != before.tick:
            raise ValueError("missed input scan")
        for rule, count in detail["hits"].items():
            if count:
                first.setdefault(f"rule/{rule}", before.tick)
                data["rule_hits"][rule] += count
    for o, r in zip(frame.orders, frame.receipts, strict=True):
        if o.verb not in MEASURE or o.actor < 0:
            continue
        key = o.verb
        if o.verb == "stance":
            key += "/" + str(o.target)
        elif o.verb in ("cancel", "cancel_job", "cancel_build", "retire"):
            actor = old[o.actor]
            key += "/" + actor.kind
            if actor.queue:
                key += "/" + actor.queue[0]
        if not r.accepted:
            data["denied"][key + "/" + r.reason] += 1
            continue
        data["accepted"][key] += 1
        first.setdefault(key, before.tick)
        if o.verb == "cancel" and old[o.actor].queue:
            now = next((u for u in view.own if u.id == o.actor), None)
            if now and len(now.queue) < len(old[o.actor].queue):
                data["reductions"][key] += 1
    for u in view.own:
        if not u.finished or u.inside or u.kind not in eligible:
            continue
        state = str(getattr(u, "stance", "legacy"))
        data["stance_ticks"][state] += 1
        data["action_ticks"][state+"/"+u.order.verb] += 1
        if u.id in old and u.ready > old[u.id].ready:
            data["action_ticks"][state+"/weapon_clock"] += 1


def run(key, home, releases, game, seconds, *, posture, seed=11, battle=False):
    from sim.posture import eligible

    if battle:
        from tools import host_battle_profile
        catalog, base = host_battle_profile.profile(home)
    else:
        catalog, base = dev.progress.profile(home)
    military = {name for name, spec in catalog.rules.types.items() if eligible(spec)}
    case = CASES[key]
    base["systems"]["construction"]["independent_rally"] = True
    base["systems"]["shelter"] = dev.multi.economy.shelter(home, catalog)
    if posture:
        base["systems"]["posture"] = {"defensive_radius": 4}
    prepared, control = dev.progress.split_herd(catalog, base, case, seconds+1)
    book = dict(prepared, systems=dict(prepared["systems"], incoming={}))
    host = dev.multi.for_layout(case, catalog, book, releases=releases, game=game,
                                limit_s=seconds+1, seed=seed)
    clock = perf_counter()

    def observed(seat, tick, view, row, previous):
        note(host, int(seat), host.frame(int(seat)), previous, row, military,
             row["sample"] in ("net075", "core060"))
        if tick % (view.hz*300) == 0:
            print(key, row["sample"], tick//view.hz, view.age, view.pop,
                  "stance", dict(row["posture"]["stance_ticks"]), "patrol",
                  row["posture"]["accepted"]["patrol"], "elapsed", round(perf_counter()-clock),
                  file=sys.stderr, flush=True)

    row = dev.progress.run(host, case, seconds, observer=observed)
    row["control"] = control
    row["end"] = asdict(host.turn)
    if battle:
        data = host.referee_battle()
        if not data["trajectories"]["enabled"] or data["tick"] != row["tick"]:
            raise ValueError("missing projectile profile or mismatched end tick")
        row["battle"] = {k: data[k] for k in ("players", "events", "trajectories")}
        row["battle"]["catalog"] = catalog.digest
        row["battle"]["rules"] = catalog.rules.fingerprint
    for seat, stats in row["seats"].items():
        counts = host.operation_counts(int(seat))
        stats["operations"] = {op: counts.get(op, 0) for op in dev.TRACK + (
            "up-gather-inside", "up-ungarrison", "up-set-attack-stance", "up-reset-unit")}
        stats["end"] = dev.progress.frame_stats(host.observe(int(seat)))
    return row


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    p.add_argument("--releases", type=Path, required=True)
    p.add_argument("--game", type=Path, required=True)
    p.add_argument("--case", choices=CASES, required=True)
    p.add_argument("--seconds", type=int, default=4200)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--battle", action="store_true", help="combine work and projectile profiles")
    args = p.parse_args()
    if not 1 <= args.seconds <= 7200:
        p.error("expected 1..7200 seconds")
    startup.use_sim(args.sim)
    row = run(args.case, args.profiles, args.releases, args.game, args.seconds,
              posture=not args.legacy, seed=args.seed, battle=args.battle)
    data = dict(schema=SCHEMA, key=args.case, posture=not args.legacy, result=row)
    if args.battle:
        data["schema"] = "ab.host.battle-window.v1"
        # Canonicalize numeric keys before calculating the JSON receipt digest.
        data = json.loads(json.dumps(data, allow_nan=False))
    print(json.dumps(dict(data, sha256=startup.digest(data)), allow_nan=False,
                     indent=2, sort_keys=True))
    if row["failure"]:
        print(row["failure"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
