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


def supply_control(catalog, case, prepared, seed, limit, factor):
    """Change the stock of aggregate wood depots, not physical 100-wood trees."""
    from sim.match import Match, setup

    if type(factor) is not int or factor not in (1, 2):
        raise ValueError("expected a baseline or doubled aggregate wood")
    cfg = Match(teams=case.teams, cap=100, limit_s=limit, civs=("britons",)*len(case.teams))
    candidate = dict(prepared, sites=[list(row) for row in prepared["sites"]])
    for row in candidate["sites"]:
        if row[0] == "wood":
            row[3] *= factor

    def reference(book):
        world, _ = setup(cfg, seed=seed, rules=catalog.rules, book=book)
        budget = Counter()
        nodes = []
        for k, site in world.nodes.items():
            budget[site.kind] += site.amount
            nodes.append([k, site.kind, site.pos, None if site.kind == "wood" else site.amount,
                          site.medium, world.harvest.source(k)])
        starts = [(u.id, u.owner, u.kind, u.pos) for u in world.units.values()]
        shape = dev.multi.startup.digest([world.grid.rows, world.grid.heights, nodes, starts])
        return shape, dict(budget)

    first, budget = reference(prepared)
    second, changed = reference(candidate)
    if (first != second or any(changed[k] != v for k, v in budget.items() if k != "wood")
            or (factor == 2 and changed["wood"] <= budget["wood"])):
        raise ValueError("unpaired resource intervention")
    return candidate, dict(factor=factor, geometry=first, baseline=budget, stock=changed)


def run(key, home, releases, game, seconds, *, posture, seed=11, battle=False, wood_factor=None):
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
    if wood_factor is not None:
        prepared, control["supply"] = supply_control(catalog, case, prepared, seed, seconds+1, wood_factor)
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
    p.add_argument("--wood-factor", type=int, choices=(1, 2), help="diagnose limited aggregate wood stock")
    args = p.parse_args()
    if not 1 <= args.seconds <= 7200:
        p.error("expected 1..7200 seconds")
    startup.use_sim(args.sim)
    row = run(args.case, args.profiles, args.releases, args.game, args.seconds,
              posture=not args.legacy, seed=args.seed, battle=args.battle, wood_factor=args.wood_factor)
    data = dict(schema=SCHEMA, key=args.case, posture=not args.legacy, result=row)
    if args.wood_factor is not None:
        data["schema"] = "ab.host.supply-window.v1"
        data["battle"] = args.battle
        data["wood_factor"] = args.wood_factor
    if args.battle:
        if args.wood_factor is None:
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
