"""Paired construction diagnostics. Only the referee can inspect the true footprint."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
from math import floor, hypot
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from sim import Rules
from sim.economy import audit
from sim.map import SYMBOL
from sim.match import Match, openings, setup
from sim.rules import digest
from sim.run import report
from sim.settlement import Governor
from tools.sim_matches import compare, fixtures

ROOT = Path(__file__).resolve().parents[1]
BUILDINGS = ("lumber_camp", "mining_camp", "workshop")
MEMORY = {"remember_structures": True}
RETRY = dict(MEMORY, retry_s=45)
MOBILE = dict(RETRY, mobile_memory_s=30)
FIRE = dict(MOBILE, avoid_fire=True)
GUARD = dict(RETRY, avoid_fire=True, avoid_harvest_fire=True)
ARMS = {"baseline": {}, "memory": MEMORY, "retry": RETRY, "mobile": MOBILE, "fire": FIRE,
        "harvest": dict(FIRE, avoid_harvest_fire=True), "guard": GUARD}
CAUSES = ("terrain", "own", "visible", "known_resource", "structure_memory",
          "mobile_memory", "unseen", "same_batch")


def _tiles(grid, pos, width):
    return grid.footprint(pos, width) if width else ((floor(pos[0]), floor(pos[1])),)


def inspect(w, view, order):
    """Referee-only evidence frozen before ANY seat issues its command."""
    spec = w.rules.types[order.item]
    cells = set(w.grid.footprint(order.point, spec.footprint))
    blockers = []
    if not all(0 <= x < w.grid.width and 0 <= y < w.grid.height and
               w.grid.rows[y][x] == SYMBOL[spec.medium] for x, y in cells):
        blockers.append(dict(cause="terrain"))
    seen = {c.id for c in view.visible}
    memories = {c.id: c for c in view.memory}
    handles = w.players[view.owner].handles
    for unit in w.units.values():
        width = w.spec(unit).footprint
        if unit.inside or cells.isdisjoint(_tiles(w.grid, unit.pos, width)):
            continue
        handle = handles.get(unit.id)
        info = memories.get(handle)
        if unit.owner == view.owner:
            cause = "own"
        elif handle in seen:
            cause = "visible"
        elif info and not cells.isdisjoint(_tiles(w.grid, info.pos, width)):
            cause = "structure_memory" if width else "mobile_memory"
        else:
            cause = "unseen"
        blockers.append(dict(kind=unit.kind, owner=unit.owner, pos=unit.pos, cause=cause,
                             memory_s=None if not info else (view.tick-info.tick)/view.hz))
    known = {n[0] for n in view.resources if n[3]}
    for n in w.nodes.values():
        if n.amount and not cells.isdisjoint(_tiles(w.grid, n.pos, 0)):
            blockers.append(dict(kind=n.kind, pos=n.pos,
                                 cause="known_resource" if n.id in known else "unseen"))
    threats = []
    for contact in (*view.visible, *view.memory):
        gun = w.rules.types[contact.kind]
        if contact.owner in view.allies or not gun.footprint or not gun.attack or gun.reach < 1:
            continue
        pad = (spec.footprint+gun.footprint)/2
        dx, dy = (max(0, abs(a-b)-pad) for a, b in zip(contact.pos, order.point))
        if hypot(dx, dy) <= gun.reach:
            threats.append(dict(kind=contact.kind, pos=contact.pos,
                                memory_s=(view.tick-contact.tick)/view.hz))
    return dict(tick=view.tick, owner=view.owner, builder=order.actor, kind=order.item, point=order.point,
                blockers=blockers, fire=threats)


def dispatch(w, controllers, capture=None):
    """Observe every seat first. The diagnostic is never passed to a controller."""
    views = {k: w.observe(k) for k in sorted(controllers) if not w.players[k].defeated}
    intents = {k: tuple(controllers[k](v)) for k, v in views.items()}
    attempts = {(k, o.actor): inspect(w, views[k], o)
                for k, orders in intents.items() for o in orders if o.verb == "build"}
    if capture:
        for row in attempts.values():
            if row["blockers"]:
                capture(w, controllers, row)
    for owner, uid, reason in w.issue(intents):
        row = attempts.get((owner, uid))
        if row is None:
            continue
        row["reason"] = reason
        if reason == "occupied":
            row["cause"] = min((b["cause"] for b in row["blockers"]), key=CAUSES.index,
                               default="same_batch")
        if not reason and row["blockers"]:
            raise AssertionError("invalid footprint accepted")
    return list(attempts.values())


def change(bot, arm):
    if arm != "baseline" and not hasattr(bot, "placements"):
        raise ValueError("this kernel supports only the baseline")
    proposal = dict(bot.book, siting=ARMS[arm])
    return Governor(bot.grid.rows, bot.rules, proposal, bot.name, bot.home,
                    bot.opponents, bot.cap, bot.facing)


def branch(w, controllers, row, arm, interval, window):
    """Restart only the requesting seat's policy at the last pre-command state."""
    owner = row["owner"]
    name = row["kind"]
    old = w.players[owner]
    end = min(w.limit, w.tick + w.ticks(window))
    clone = w.fork()
    clone.events.clear()
    bots = {key: change(bot, arm if key == owner else "baseline")
            for key, bot in controllers.items()}
    attempts = []
    while not clone.outcome and clone.tick < end:
        attempts.extend(dispatch(clone, bots))
        clone.advance(until=min(end, clone.tick+clone.ticks(interval))/clone.hz)
    audit(clone)
    local = [r for r in attempts if r["owner"] == owner]
    site = [r for r in local if r["kind"] == name]
    first = next((r for r in site if r["tick"] == w.tick), None)
    fresh = {e["actor"] for e in clone.events if e["event"] == "foundation"}
    ready = {e["actor"] for e in clone.events
             if e["event"] == "constructed" and e["owner"] == owner
             and e["kind_name"] == name and e["actor"] in fresh}
    delivered = [a-b for a, b in zip(clone.players[owner].totals.get("delivered", [0]*4),
                                      old.totals.get("delivered", [0]*4))]
    stats = dict(initial=(first["reason"] or "started") if first else "deferred",
                 blocked=sum(r["reason"] == "occupied" for r in site),
                 paid_wood=sum(w.rules.types[r["kind"]].cost[1] for r in site if not r["reason"]),
                 finished=len(ready), delivered=delivered, elapsed=(clone.tick-w.tick)/w.hz,
                 received=sum(e["amount"] for e in clone.events
                              if e["event"] == "delivery" and e["target"] in ready),
                 losses=clone.losses[owner, "villager"]-w.losses[owner, "villager"],
                 builder_lost=row["builder"] not in clone.units, trace_count=len(clone.events),
                 trace_sha256=digest(clone.events))
    return stats, dict(trace=clone.events, sites=attempts)


def simulate(cfg, seed, rules, reverse, arm, seat=0, capture=None):
    if seat not in range(len(cfg.teams)+1):
        raise ValueError("unknown treatment seat")
    book = dict(openings())
    book.pop("siting", None)
    w, bots = setup(cfg, seed=seed, rules=rules, book=book, reverse=reverse, trace=True)
    for k, bot in tuple(bots.items()):
        if seat in (0, k) and arm != "baseline":
            bots[k] = change(bot, arm)
    entries = []
    while not w.outcome:
        entries.extend(dispatch(w, bots, capture))
        w.advance(until=min(w.limit, w.tick+w.ticks(cfg.interval))/w.hz)
    audit(w)
    result = report(w)
    for k, bot in bots.items():
        result["players"][str(k)]["strategy"] = bot.name
    config = book if arm == "baseline" else dict(book, siting=ARMS[arm], treatment_seat=seat)
    result.update(mode="match", config=asdict(cfg), openings=digest(config), reverse=reverse,
                  trace=w.events)
    if sum("cause" in row for row in entries) != sum(e.get("reason") == "occupied" for e in w.events):
        raise AssertionError("rejection count differs")
    return result, entries, w.grid.width


def _summary(result, entries, rules):
    rejections = [r for r in entries if "cause" in r]
    players = {}
    for key, p in result["players"].items():
        attempts = [r for r in entries if r["owner"] == int(key)]
        accepted = [r for r in attempts if not r["reason"]]
        tagged = [r for r in accepted if r["kind"] in BUILDINGS]
        players[key] = dict(
            delivered=p["totals"].get("delivered", [0]*4), spent=p["totals"].get("spent", [0]*4),
            stock=p["stock"], worker_deaths=p["lost"].get("villager", 0),
            workers=p["alive"].get("villager", 0), peak=p["peak_pop"], age=p["age"],
            placed=[sum(r["kind"] == name for r in tagged) for name in BUILDINGS],
            completed=[p["built"].get(name, 0) for name in BUILDINGS],
            paid_wood=sum(rules.types[r["kind"]].cost[1] for r in tagged),
            completed_all=sum(p["built"].values()), produced=sum(p["produced"].values()),
            paid_exposed=sum(bool(r["fire"]) for r in accepted),
            blocked=sum(r.get("reason") == "occupied" for r in attempts))
    return dict(status=result["status"], winners=result["winners"], time=result["time"],
                seed=result["seed"], reverse=result["reverse"], players=players,
                builds=len(entries), occupied=len(rejections),
                repeats=len(rejections)-len({(r["owner"], r["kind"], r["point"]) for r in rejections}),
                causes=dict(Counter(r["cause"] for r in rejections)), run_sha256=digest(result),
                inspection_sha256=digest(entries))


def _pair(args):
    terrain, seed, cfg, arm, seat, profile, folder, control, variants, window = args
    rules = Rules.load(profile)
    tag = f"{terrain}-{seed}-{seat}-{arm}"
    rows = []
    with ZipFile(folder/(tag+".zip"), "x", compression=ZIP_DEFLATED) as out:
        for reverse in (False, True):
            label = "mirrored" if reverse else "normal"
            sites = {}

            def capture(w, controllers, order):
                key = (order["owner"], order["kind"], order["point"])
                if key in sites:
                    return
                site = dict(order=order, before=w.checksum(), event_start=len(w.events), variants={})
                sites[key] = site
                for variant in variants:
                    stats, logs = branch(w, controllers, order, variant, cfg.interval, window)
                    site["variants"][variant] = stats
                    out.writestr(f"{label}/{len(sites)}-{variant}.json", json.dumps(logs, allow_nan=False))
                if site["before"] != w.checksum():
                    raise AssertionError("branch changed the shared state")

            result, entries, width = simulate(cfg, seed, rules, reverse, arm, seat,
                                               capture if arm == "baseline" and window else None)
            row = _summary(result, entries, rules)
            if sites:
                for site in sites.values():
                    # A combat event from the preceding step can share the issue tick.
                    start = site["event_start"]
                    end = start+site["variants"]["baseline"]["trace_count"]
                    original = result["trace"][start:end]
                    if digest(original) != site["variants"]["baseline"]["trace_sha256"]:
                        raise AssertionError("counterfactual baseline diverged from original trace")
                row["sites"] = list(sites.values())
            if control and arm == "baseline":
                target = terrain+("-mirrored" if reverse else "")
                if row["run_sha256"] != control["games"][target]["run_sha256"]:
                    raise ValueError("baseline differs from pinned match: "+target)
            rows.append(row)
            out.writestr(label+".json", json.dumps(dict(game=result, inspections=entries), allow_nan=False))
            if not reverse:
                initial = result
    comparison = compare(initial, result, width)
    return tag, dict(rows=rows, same_events=comparison["same_events"],
                     same_players=comparison["same_players"], same_outcome=comparison["same_outcome"])


def panel(folder, *, profile=None, control=None, arms=("baseline",), seats=(0,), seed=9,
          terrains=("open", "coast"), workers=1, window=0, switches=()):
    if workers not in (1, 2) or not arms or not terrains or not seats:
        raise ValueError("empty study or invalid worker count")
    if not set(terrains) <= {"open", "coast"} or not set(arms) <= ARMS.keys():
        raise ValueError("unknown terrain or arm")
    if (type(window) is not int or window < 0 or bool(window) != bool(switches)
            or window and ("baseline" not in arms or "baseline" not in switches)
            or len(switches) != len(set(switches)) or not set(switches) <= ARMS.keys()):
        raise ValueError("window requires a baseline and paired switch arms")
    if not set(seats) <= {0, 1, 2} or any(len(set(s)) != len(s) for s in (arms, seats, terrains)):
        raise ValueError("unknown seat or duplicate request")
    rules = Rules.load(profile)
    old = json.loads(control.read_bytes()) if control else None
    jobs = [(tag, seed, cfg, arm, seat, profile, folder, old, switches, window)
            for tag, _, cfg in fixtures() if tag in terrains for arm in arms
            for seat in ((0,) if arm == "baseline" else seats)]
    if old and ("baseline" not in arms or any(old["games"][n]["seed"] != seed for n in terrains)):
        raise ValueError("control needs a matching baseline")
    sources = [Path(__file__), ROOT/"tools/sim_matches.py", ROOT/"sim/openings.json"]
    sources += [ROOT/f"sim/{n}.py" for n in
                ("settlement", "match", "combat", "economy", "map", "model", "rules", "run", "world")]
    summary = dict(schema="siting.v1", source={p.relative_to(ROOT).as_posix():
                   sha256(p.read_text(encoding="utf8").encode()).hexdigest() for p in sources},
                   rules=rules.fingerprint, arms={k: ARMS[k] for k in arms}, buildings=BUILDINGS,
                   window=window, switches={k: ARMS[k] for k in switches},
                   control_sha256=digest(old) if old else None, pairs={})
    folder.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
        for tag, pair in (pool.map if pool else map)(_pair, jobs):
            summary["pairs"][tag] = pair
            print(tag, "occupied", [r["occupied"] for r in pair["rows"]],
                  "mirror", pair["same_events"], flush=True)
    (folder/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                       encoding="utf8", newline="\n")
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--profile", type=Path)
    cli.add_argument("--control", type=Path, help="pinned matches summary, for seed 9 baseline")
    cli.add_argument("--arms", choices=tuple(ARMS), nargs="+", default=["baseline"])
    cli.add_argument("--terrains", choices=("open", "coast"), nargs="+", default=["open", "coast"])
    cli.add_argument("--seats", type=int, choices=(0, 1, 2), nargs="+", default=[0])
    cli.add_argument("--workers", type=int, choices=(1, 2), default=1)
    cli.add_argument("--seed", type=int, default=9)
    cli.add_argument("--window", type=int, default=0, help="seconds to branch from a first blocked site")
    cli.add_argument("--switches", nargs="+", choices=tuple(ARMS), default=[])
    args = cli.parse_args()
    try:
        panel(**vars(args))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
