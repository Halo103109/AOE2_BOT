"""Verify ordinary island matches with per-seat observations and a separate post-game audit."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from hashlib import sha256
import itertools
import json
from math import floor
from pathlib import Path

from sim import Order, Rules
from sim.economy import audit
from sim.islands import component
from sim.match import Match, setup, openings
from sim.rules import digest
from sim.run import run, report
from tools.sim_campaign_report import canonical, persist
from tools.sim_matches import normalized

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/islands/protocol-v1.json"
FILES = [
    ROOT / "sim" / (p + ".py")
    for p in (
        "__init__",
        "rules",
        "map",
        "world",
        "model",
        "combat",
        "economy",
        "run",
        "scenario",
        "match",
        "islands",
        "settlement",
    )
] + [
    ROOT / "sim/reference.json",
    ROOT / "sim/openings.json",
    PROTOCOL,
    Path(__file__).resolve(),
    ROOT / "tools/sim_campaign_report.py",
    ROOT / "tools/sim_campaign.py",
    ROOT / "tools/sim_campaign_referee.py",
    ROOT / "tools/sim_matches.py",
]


def sources():
    return {
        p.relative_to(ROOT).as_posix(): sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        for p in FILES
    }


def protocol():
    return json.loads(PROTOCOL.read_bytes())


def prepare(case, clock, rules, mirror):
    cfg = Match(
        teams=case["teams"],
        strategies=case["strategies"],
        terrain="islands",
        rotation=case.get("rotation", 0),
        spacing=case.get("spacing", Match.spacing),
        **clock,
    )
    book = openings()
    if "islands" in case:
        book["islands"] = case["islands"]
    book["crossing"] = dict(case.get("crossing", {}), enabled=case.get("ferry", True))
    w, bots = setup(cfg, seed=case["seed"], book=book, rules=rules, trace=True, reverse=mirror)
    if any(p.age != 1 for p in w.players.values()) or any(w.spec(u).transport for u in w.units.values()):
        raise ValueError("not a standard opening")
    homes = {k: component(w.grid, bot.home) for k, bot in bots.items()}
    if any(not a.isdisjoint(b) for a, b in itertools.combinations(homes.values(), 2)):
        raise ValueError("different seats share a land component")
    return w, bots, cfg, homes


def cell(xy):
    return tuple(map(floor, xy))


def observation(bot, actions, seen):
    """Record information available to this policy only. Never pass raw observations to the referee mid-game."""
    types = bot.rules.types
    producers = {s.producer for s in types.values() if s.producer}

    def record(v):
        orders = tuple(bot(v))
        enemies = [e for e in (*v.visible, *v.memory) if e.owner not in v.allies]
        land = [e for e in enemies if e.kind in producers and types[e.kind].medium == "land"]
        if land:
            seen["known_industry"] += 1
            seen.setdefault("first_industry_s", v.tick / v.hz)
        if any(e.kind == bot.book["port"] for e in enemies):
            seen["known_ports"] += 1
        seen["decisions"] += 1
        actions.append((v.tick, v.owner, [astuple(o) for o in orders]))
        return orders

    return record


def judge(w, homes, player, events, seat, book, observed):
    """Reconcile the resource, passenger and casualty ledgers without revealing them to policies."""
    spawned = {e["actor"]: e for e in events if e["event"] == "spawn"}
    carriers = {uid for uid, e in spawned.items() if w.rules.types[e["kind_name"]].transport}
    ours = {k for k, e in spawned.items() if e["owner"] == seat}
    boat_ids = carriers & ours
    birth = {e["target"]: e for e in events if e["event"] == "trained" and e["owner"] == seat}
    dead = {e["actor"]: e for e in events if e["event"] == "death" and e["owner"] == seat}
    if not boat_ids <= birth.keys() or len(dead) != sum(player["lost"].values()):
        raise ValueError("untrained carrier or casualty mismatch")
    for uid in ours:
        spawn = spawned[uid]
        spec = w.rules.types[spawn["kind_name"]]
        if spec.medium == "land" and cell(spawn["pos"]) not in homes[seat]:
            raise ValueError("land unit placed overseas")
        if spawn["tick"] and not spec.footprint and uid not in birth:
            raise ValueError("free mobilization")
    aboard = {}
    arrivals = {}
    drowned = {}
    debits = [0] * 4
    tickets = 0
    landed_shots = []
    first_hit = None
    for e in events:
        event = e["event"]
        uid = e["actor"]
        if uid not in ours:
            continue
        if event in ("foundation", "reseeding", "queued"):
            item = e.get("item", spawned[uid]["kind_name"])
            spec = w.rules.types.get(item) or w.rules.techs[item]
            if tuple(e["cost"]) != spec.cost:
                raise ValueError("catalog price mismatch")
            for k, n in enumerate(e["cost"]):
                debits[k] += n
            if event == "queued" and item in w.rules.types and w.rules.types[item].transport:
                tickets += 1
        if event == "boarded" and e["carrier"] in carriers:
            if uid in aboard or uid in arrivals or e["carrier"] not in boat_ids:
                raise ValueError("inconsistent manifest")
            aboard[uid] = e["carrier"]
        if event == "unloaded" and e["carrier"] in carriers:
            if aboard.pop(uid, None) != e["carrier"]:
                raise ValueError("unrecorded passenger")
            target = next((k for k, cells in homes.items() if cell(e["pos"]) in cells), None)
            if not target or w.allied(seat, target):
                raise ValueError("unexpected destination")
            arrivals[uid] = e["tick"]
        if event == "death" and uid in aboard:
            carrier = aboard.pop(uid)
            if (
                e["reason"] != "carrier_lost"
                or carrier not in dead
                or dead[carrier]["tick"] != e["tick"]
            ):
                raise ValueError("passenger lost without a sinking")
            drowned[uid] = carrier
        if event == "damage" and e["damage"] > 0:
            if w.allied(seat, spawned[e["target"]]["owner"]):
                raise ValueError("friendly fire")
            if first_hit is None:
                first_hit = e["tick"] / w.hz
            if uid in arrivals:
                landed_shots.append(e)
    if debits != list(player["totals"].get("spent", (0,) * 4)) or tickets < len(boat_ids):
        raise ValueError("unbalanced production costs")
    if aboard != {u.id: u.inside for u in w.units.values() if u.owner == seat and u.inside in carriers}:
        raise ValueError("passenger ledger mismatch")
    for u in w.units.values():
        if u.owner == seat and not u.inside and w.spec(u).medium == "land":
            if (cell(u.pos) not in homes[seat]) != (u.id in arrivals):
                raise ValueError("overseas arrival without disembarkation")
    producers = {spec.producer for spec in w.rules.types.values() if spec.producer}
    left = [
        u
        for u in w.units.values()
        if u.owner == seat
        and (not w.spec(u).footprint or (u.kind in producers and not u.builders_needed))
    ]
    return dict(
        team=player["team"],
        age=player["age"],
        workers=player["alive"].get(book["worker"], 0),
        delivered=player["totals"].get("delivered", (0,) * 4),
        spent=debits,
        cash=player["stock"],
        docks=player["built"].get(book["port"], 0),
        ordered=tickets,
        trained=len(boat_ids),
        sunk=len(boat_ids & dead.keys()),
        deaths=len(dead),
        aboard=len(aboard),
        drowned=len(drowned),
        landed=len(arrivals),
        surviving_landed=len(arrivals.keys() - dead.keys()),
        boardings=len(arrivals) + len(aboard) + len(drowned),
        first_hit_s=first_hit,
        first_landing_s=min(arrivals.values()) / w.hz if arrivals else None,
        first_landed_hit_s=landed_shots[0]["tick"] / w.hz if landed_shots else None,
        landed_damage=sum(e["damage"] for e in landed_shots),
        only_docks_left=bool(left) and all(u.kind == book["port"] for u in left),
        observation=dict(observed),
    )


def trial(case, clock, rules, mirror):
    w, bots, cfg, homes = prepare(case, clock, rules, mirror)
    start = w.checksum()
    actions = []
    observed = {k: {"decisions": 0, "known_industry": 0, "known_ports": 0} for k in bots}
    controllers = {k: observation(bot, actions, observed[k]) for k, bot in bots.items()}
    result = run(w, controllers, interval=cfg.interval)
    if result["status"] == "timeout" and result["winners"]:
        raise ValueError("a timeout is not a victory")
    seats = {
        str(k): judge(w, homes, result["players"][str(k)], w.events, k, bots[k].book, observed[k])
        for k in bots
    }
    if not case.get("ferry", True) and any(s["ordered"] or s["landed"] for s in seats.values()):
        raise ValueError("unexpected transport in the control condition")
    metric = dict(
        case=case["case"],
        mirror=mirror,
        seed=case["seed"],
        status=result["status"],
        end_s=w.time,
        winners=result["winners"],
        seats=seats,
        events=len(w.events),
        blocked=w.counts["blocked"],
        rejected=dict(Counter(e["reason"] for e in w.events if e["event"] == "rejected")),
        normalized_events=digest(normalized(w.events, w.grid.width, mirror)),
        players=digest(result["players"]),
    )
    raw = dict(
        schema="islands.trial.v1",
        case=case,
        clock=clock,
        mirror=mirror,
        initial=start,
        actions=actions,
        events=w.events,
        final=w.checksum(),
        outcome=result,
        metric=metric,
    )
    return raw


def replay(raw, rules):
    """Fresh simulator. Do not call either policy."""
    w, _, cfg, _ = prepare(raw["case"], raw["clock"], rules, raw["mirror"])
    if w.checksum() != raw["initial"]:
        raise ValueError("different initial world")
    actions = iter(raw["actions"])
    every = w.ticks(cfg.interval)
    while w.outcome is None:
        batch = {}
        for k in sorted(w.players):
            if w.players[k].defeated:
                continue
            tick, owner, orders = next(actions, (None, None, None))
            if (tick, owner) != (w.tick, k):
                raise ValueError("out-of-order decision")
            batch[k] = [
                Order(actor, verb, target, tuple(pos) if pos is not None else None, item)
                for actor, verb, target, pos, item in orders
            ]
        w.advance(batch, until=min(w.limit, w.tick + every) / w.hz)
    audit(w)
    if (
        next(actions, None) is not None
        or w.checksum() != raw["final"]
        or canonical(w.events) != canonical(raw["events"])
        or canonical(report(w)) != canonical(raw["outcome"])
    ):
        raise ValueError("decision replay mismatch")


def summarize(rows, cases):
    table = {(r["case"], r["mirror"]): r for r in rows}
    names = [c["case"] for c in cases]
    if (
        len(rows) != 2 * len(names)
        or len(set(names)) != len(names)
        or set(table) != set(itertools.product(names, (False, True)))
    ):
        raise ValueError("duplicate or missing fixture")
    summary = {}
    for cfg in cases:
        name = cfg["case"]
        a, b = table[name, False], table[name, True]
        if any(len(r["seats"]) != len(cfg["teams"]) or r["seed"] != cfg["seed"] for r in (a, b)):
            raise ValueError("seat or seed discrepancy")
        for row in (a, b):
            if (row["status"] == "win") != bool(row["winners"]):
                raise ValueError("invalid outcome")
            for member in row["seats"].values():
                if member["boardings"] != member["landed"] + member["aboard"] + member["drowned"]:
                    raise ValueError("unaccounted passengers")
                if member["ordered"] < member["trained"] or member["trained"] < member["sunk"]:
                    raise ValueError("invalid production")
                if not cfg.get("ferry", True) and (member["ordered"] or member["boardings"]):
                    raise ValueError("unexpected carrier")
        summary[name] = dict(
            same_result=(a["status"], a["winners"], a["end_s"])
            == (b["status"], b["winners"], b["end_s"]),
            same_players=a["players"] == b["players"],
            same_events=a["normalized_events"] == b["normalized_events"],
            same_measurements=a["seats"] == b["seats"],
        )
    return summary


def process(args):
    case, mirror, clock, output, profile, fingerprint, verify, replay_orders = args
    rules = Rules.load(profile)
    if rules.fingerprint != fingerprint:
        raise ValueError("profile drift")
    raw = trial(case, clock, rules, mirror)
    data = canonical(raw)
    path = output / f"{case['case']}-m{int(mirror)}.json.gz"
    receipt = persist(path, data, verify, True)
    if replay_orders:
        replay(json.loads(data), rules)
    return dict(raw["metric"], trial_sha256=receipt)


def panel(output, profile=None, *, workers=1, verify=False, replay_orders=False):
    plan = protocol()
    locked = sources()
    fingerprint = Rules.load(profile).fingerprint
    if workers < 1 or any(row["seed"] in plan["pilot"] for row in plan["cases"]):
        raise ValueError("invalid workers or pilot overlap")
    jobs = [
        (case, m, plan["clock"], output, profile, fingerprint, verify, replay_orders)
        for case in plan["cases"]
        for m in (False, True)
    ]
    if not verify:
        output.mkdir(exist_ok=False, parents=True)
    rows = []

    def collect(sequence):
        for row in sequence:
            rows.append(row)
            print(
                len(rows),
                row["case"],
                row["mirror"],
                row["status"],
                row["end_s"],
                row["rejected"],
                flush=True,
            )

    if workers == 1:
        collect(map(process, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(len(jobs), workers)) as pool:
            collect(pool.map(process, jobs))
    result = dict(
        schema="islands.panel.v1",
        source=locked,
        rules=fingerprint,
        rows=rows,
        summary=summarize(rows, plan["cases"]),
        training_eligible=False,
        native_trials=0,
    )
    if locked != sources():
        raise ValueError("source changed during run")
    persist(output / "summary.json", canonical(result, pretty=True), verify)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--rules", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args(argv)
    if not args.output.resolve().is_relative_to((ROOT / "build").resolve()):
        ap.error("store local traces under build/")
    data = panel(
        args.output, args.rules, workers=args.workers, verify=args.verify, replay_orders=args.replay
    )
    print(sum(all(row.values()) for row in data["summary"].values()), "identical pairs")


if __name__ == "__main__":
    main()
