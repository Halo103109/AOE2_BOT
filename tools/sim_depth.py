"""Separate geometric reach, observations and actual losses in matched island games."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from sim import Order, Rules
from sim.combat import can_fire, separation
from sim.model import Unit
from sim.rules import digest
from tools import sim_islands as lab, sim_study as study
from tools.sim_campaign_report import canonical, persist

ROOT = lab.ROOT
PROTOCOL = lab.PROTOCOL.with_name("depth-protocol-v1.json")
FILES = [*lab.FILES, PROTOCOL, Path(__file__).resolve(), Path(study.__file__).resolve()]


def protocol():
    return json.loads(PROTOCOL.read_bytes())


def cases(plan):
    for seed, (name, geo), ferry in product(plan["seeds"], plan["geometry"].items(), plan["ferry"]):
        yield dict(
            case=f"{seed}-{name}-f{int(ferry)}",
            seed=seed,
            layout=name,
            islands=geo,
            strategies=plan["strategies"],
            teams=plan["teams"],
            spacing=plan["spacing"],
            ferry=ferry,
        )


def reach(w, home, name):
    """A geometrical test at tile centers, with no line of sight requirement or new units in w."""
    target = next(u for u in w.units.values() if u.pos == home and u.kind == name)
    defending = w.spec(target)
    sea = [
        (x + 0.5, y + 0.5)
        for y, line in enumerate(w.grid.rows)
        for x, symbol in enumerate(line)
        if symbol == "~"
    ]
    result = {}
    for kind, spec in w.rules.types.items():
        if not (spec.medium == "water" and spec.speed and spec.attack):
            continue
        gun = Unit(0, 0, kind, 0, 0, spec.hp, Order(0, "guard"))
        gun.capacity_used = int(bool(spec.needs_crew))
        distance = float("inf")
        valid = 0
        for gun.x, gun.y in sea:
            distance = min(distance, separation(gun, target, spec, defending))
            valid += int(bool(can_fire(gun, target, spec, defending)))
        result[kind] = dict(
            nearest=round(distance, 6),
            firing_tiles=valid,
            reach=spec.reach,
            minimum=spec.minimum,
            # From any point in a tile to the center is at most sqrt(0.5).
            unreachable_even_between_centers=distance > spec.reach + 0.5**0.5 + 1e-8,
        )
    return dict(water_tiles=len(sea), guns=result)


def geography(plan, rules):
    """Reject different resource draws, worker positions or naval coordinates across treatments."""
    resources, homes, geometry = {}, {}, {}
    for case in cases(plan):
        if case["layout"] in homes.get(case["seed"], set()):
            continue
        w, bots, cfg, _ = lab.prepare(case, plan["clock"], rules, False)
        starts = [c.home for c in bots.values()]
        if any(x2 - x1 != cfg.spacing for (x1, _), (x2, _) in zip(starts, starts[1:])):
            raise ValueError("wrong spacing")

        def rel(point, medium):
            bot = min(bots.values(), key=lambda c: abs(point[0] - c.home[0]))
            return (point[0] - bot.home[0]) * bot.facing, point[1] - (
                bot.shore if medium == "water" else bot.home[1]
            )

        key = digest(
            dict(
                sites=[(s.kind, s.amount, s.medium, rel(s.pos, s.medium)) for s in w.nodes.values()],
                units=[(u.owner, u.kind, rel(u.pos, w.spec(u).medium)) for u in w.units.values()],
                stock=[p.stock for p in w.players.values()],
            )
        )
        if resources.setdefault(case["seed"], key) != key:
            raise ValueError("unpaired starting resources")
        homes.setdefault(case["seed"], set()).add(case["layout"])
        for agent in bots.values():
            if agent.shore - agent.home[1] != case["islands"]["shore_distance"]:
                raise ValueError("different shore distance")
        if case["layout"] not in geometry:
            probes = [reach(w, bot.home, bot.book["base"]) for bot in bots.values()]
            if any(p != probes[0] for p in probes):
                raise ValueError("initial bases do not have the same exposure")
            geometry[case["layout"]] = probes[0]
    if set(geometry) != set(plan["geometry"]) or any(
        homes.get(seed) != set(geometry) for seed in plan["seeds"]
    ):
        raise ValueError("missing geography or resource checks")
    return dict(geometry=geometry, paired_starts={str(k): v for k, v in resources.items()})


def losses(raw, rules, book):
    """Outcomes by the victim seat. Separate passengers lost at sea from direct weapon kills."""
    spawns = {e["actor"]: e for e in raw["events"] if e["event"] == "spawn"}
    hz = raw["clock"]["hz"]
    first = {}
    hits, deaths = {}, {}
    for seat in raw["metric"]["seats"]:
        hits[seat], deaths[seat] = Counter(), Counter()
    for e in raw["events"]:
        event = e["event"]
        if event == "constructed" and e["kind_name"] == book["port"]:
            first.setdefault((str(e["owner"]), "dock"), e["tick"] / hz)
        if event == "defeated":
            first.setdefault((str(e["owner"]), "defeated"), e["tick"] / hz)
        if event == "damage" and e["damage"] > 0:
            target = spawns[e["target"]]
            seat = str(target["owner"])
            name = target["kind_name"]
            source = e["weapon"]
            if name in (book["base"], book["worker"]):
                hits[seat][name, source] += e["damage"]
                if rules.types[source].medium == "water" and rules.types[source].speed:
                    first.setdefault((seat, "hit_from_ship"), e["tick"] / hz)
        if event == "death":
            seat = str(e["owner"])
            name = e["kind_name"]
            cause = spawns[e["source"]]["kind_name"] if e["reason"] == "combat" else e["reason"]
            deaths[seat][cause] += 1
            if name == book["base"] and spawns[e["actor"]]["tick"] == 0:
                first[seat, "base_loss"] = dict(time_s=e["tick"] / hz, cause=cause)
    result = {}
    for seat, s in raw["metric"]["seats"].items():
        p = raw["outcome"]["players"][seat]
        fleet = {k: n for k, n in p["produced"].items() if rules.types[k].medium == "water"}
        if sum(deaths[seat].values()) != s["deaths"] or bool(s["docks"]) != ((seat, "dock") in first):
            raise ValueError("death or dock mismatch")
        result[seat] = dict(
            docks=s["docks"],
            first_dock_s=first.get((seat, "dock")),
            produced=fleet,
            first_hit_from_ship_s=first.get((seat, "hit_from_ship")),
            original_base_lost=first.get((seat, "base_loss")),
            defeated_s=first.get((seat, "defeated")),
            deaths_by_cause=dict(deaths[seat]),
            damage_received={
                name: {k: v for (n, k), v in hits[seat].items() if n == name}
                for name in (book["base"], book["worker"])
            },
            known_industry=s["observation"]["known_industry"],
            known_ports=s["observation"]["known_ports"],
            landed=s["landed"],
            landed_damage=s["landed_damage"],
            drowned=s["drowned"],
            first_landing_s=s["first_landing_s"],
            workers=s["workers"],
        )
    return result


def process(job):
    case, mirror, clock, output, profile, pin, verify, replay = job
    rules = Rules.load(profile)
    if rules.fingerprint != pin:
        raise ValueError("rules changed")
    raw = lab.trial(case, clock, rules, mirror)
    body = canonical(raw)
    key = persist(output / f"{case['case']}-m{int(mirror)}.json.gz", body, verify, True)
    if replay:
        lab.replay(json.loads(body), rules)
    metrics = raw["metric"]
    return dict(
        case=case["case"],
        seed=case["seed"],
        layout=case["layout"],
        ferry=case["ferry"],
        mirror=mirror,
        trial_sha256=key,
        events=metrics["normalized_events"],
        players=metrics["players"],
        status=metrics["status"],
        end_s=metrics["end_s"],
        winners=metrics["winners"],
        rejected=metrics["rejected"],
        blocked=metrics["blocked"],
        seats=losses(raw, rules, lab.openings()),
    )


def pairs(rows, plan):
    keys = [(r["case"], r["mirror"]) for r in rows]
    by_key = dict(zip(keys, rows))
    designs = list(cases(plan))
    if len(set(keys)) != len(keys) or set(keys) != set(
        product((c["case"] for c in designs), (False, True))
    ):
        raise ValueError("duplicate or missing observation")
    for c in designs:
        for m in (False, True):
            row = by_key[c["case"], m]
            if any(c[k] != row[k] for k in ("seed", "ferry", "layout")):
                raise ValueError("case differs from plan")
            if bool(row["winners"]) != (row["status"] == "win") or len(row["seats"]) != len(c["teams"]):
                raise ValueError("invalid outcome")
            if not c["ferry"] and any(s["landed"] or s["drowned"] for s in row["seats"].values()):
                raise ValueError("unplanned landings")
    return {
        c["case"]: [
            key
            for key in by_key[c["case"], False]
            if key not in ("mirror", "trial_sha256")
            and by_key[c["case"], False][key] != by_key[c["case"], True][key]
        ]
        for c in designs
    }


def panel(output, profile=None, *, workers=1, verify=False, replay=False):
    plan = protocol()
    rules = Rules.load(profile)
    checks = geography(plan, rules)
    lock = study.begin(ROOT, FILES, output, verify)
    jobs = [
        (case, m, plan["clock"], output, profile, rules.fingerprint, verify, replay)
        for case in cases(plan)
        for m in (False, True)
    ]
    rows = []
    for row in study.ordered(process, jobs, workers):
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
    result = dict(
        schema="islands.depth.v1",
        rules=rules.fingerprint,
        checks=checks,
        rows=rows,
        mirror_differences=pairs(rows, plan),
        native_trials=0,
        training_eligible=False,
    )
    return study.finish(ROOT, FILES, lock, output, result, verify)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1 or not args.output.resolve().is_relative_to((ROOT / "build").resolve()):
        parser.error("need positive workers and an output under build/")
    data = panel(args.output, args.rules, workers=args.workers, verify=args.verify, replay=args.replay)
    print("different pairs", sum(bool(items) for items in data["mirror_differences"].values()))


if __name__ == "__main__":
    main()
