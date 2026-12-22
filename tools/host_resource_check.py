"""Matched resource budgets with different visible object counts. Diagnostics only."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import json
from math import floor
from pathlib import Path
import sys

from tools import host_development_check as dev


SCHEMA = "ab.host.sites.v1"
CONDITIONS = {"coarse": (), "trees": ("forest",), "berries": ("berry",),
              "both": ("forest", "berry"), "blocking": ("forest", "berry")}
SEEDS = (11, 17, 63)
TEAMS = ((None, None), (1, 1, 2), (1, 1, 2, 2))
CASE = dev.CASES["k-official"]
digest = dev.multi.startup.digest


def rectangle(x1, x2, y1, y2):
    return sorted(([x, y] for x in range(x1, x2+1) for y in range(y1, y2+1)),
                  key=lambda p: (p[0]**2+p[1]**2, p))


# Layout choices are specific to this work-v1 test, never engine defaults.
OFFSETS = {
    ("berry", 920): rectangle(-1, 1, -1, 0),
    ("forest", 350): [[0, 0], [1, 0], [0, 1]],
    ("forest", 3400): rectangle(0, 5, -3, 2)[:34],
    ("forest", 2800): rectangle(-3, 3, -3, 0),
}


def scenario(base, kind):
    active = CONDITIONS[kind]
    groups, reservations, blocking = [], [], []
    found = set()
    for row, source in zip(base["sites"], base["site_sources"], strict=True):
        key = (source, row[3])
        points = OFFSETS.get(key)
        if points is not None:
            if key in found:
                raise ValueError("duplicate source group")
            found.add(key)
        selected = points if source in active else None
        if source == "herd":
            selected = points = dev.progress.OFFSETS
        groups.append(selected)
        reservations.append(points)
        blocking.append(kind == "blocking" and source == "forest")
    if found != OFFSETS.keys() or base["site_sources"].count("herd") != 1:
        raise ValueError("unexpected source profile")
    return dict(base, site_groups=groups, site_reservations=reservations, site_blocking=blocking,
                systems=dict(base["systems"], incoming={}))


def layout(world, book):
    """Check terrain, starting units, each source row, and generated extra sites."""
    cells = Counter((floor(u.pos[0]), floor(u.pos[1])) for u in world.nodes.values())
    if max(cells.values()) != 1:
        raise ValueError("overlapping resource tiles")
    border = 0
    budgets = {}
    for p in sorted(world.players):
        totals = []
        for site, points, source in zip(book["sites"], book["site_groups"], book["site_sources"], strict=True):
            if len(site) > 4 and site[4] == "water":
                continue
            total = 0
            for _ in points or [[0, 0]]:
                border += 1
                node = world.nodes[-border]
                if node.kind != site[0] or world.harvest.source(node.id) != source:
                    raise ValueError("unexpected starting resource")
                total += node.amount
            totals.append(total)
        budgets[str(p)] = totals
    extras = sorted((n.kind, n.pos, n.amount, n.medium, n.id in world.passage.trees)
                    for n in world.nodes.values() if n.id < -border)
    base = [world.grid.rows, world.grid.heights, extras,
            sorted((u.kind, u.owner, u.pos) for u in world.units.values())]
    return dict(terrain_and_extras=digest(base), resource_totals=budgets,
                nodes=len(world.nodes), obstacles=len(world.grid.forest))


def paired(catalog, base, teams, seed):
    from sim.match import Match, setup

    cfg = Match(teams=teams, civs=("britons",)*len(teams), cap=100, limit_s=1201)
    rows = {}
    for kind in CONDITIONS:
        book = scenario(base, kind)
        world, _ = setup(cfg, seed=seed, book=book, rules=catalog.rules)
        rows[kind] = layout(world, book)
    ref = rows["coarse"]
    for name, row in rows.items():
        expected = sum(len(group)-1 for (source, _), group in OFFSETS.items()
                       if source in CONDITIONS[name])
        trees = sum(len(group) for (source, _), group in OFFSETS.items()
                    if name == "blocking" and source == "forest")
        if (row["terrain_and_extras"] != ref["terrain_and_extras"]
                or row["resource_totals"] != ref["resource_totals"]
                or row["nodes"] != ref["nodes"] + len(teams)*expected
                or row["obstacles"] != ref["obstacles"] + len(teams)*trees):
            raise ValueError("unmatched terrain, nodes or initial stock")
    return dict(teams=list(teams), seed=seed, terrain_and_extras=ref["terrain_and_extras"],
                resource_totals=ref["resource_totals"]["1"],
                nodes={k: v["nodes"] for k, v in rows.items()},
                obstacles={k: v["obstacles"] for k, v in rows.items()})


def cut(program, catalog, book, n, *, source="forest", far=False):
    from sim import Grid, Slot, World
    from sim.per import Seat
    from sim.per.controller import Scan
    from sim.per.host_controller import HostController
    from sim.per.host_services import Services

    grid = Grid.plain(48, 36)
    starts = {1: (10, 10), 2: (39, 27)}
    w = World(grid, [Slot(1), Slot(2)], hz=2, seed=11, rules=catalog.rules,
              systems={"harvest": book["systems"]["harvest"]})
    w.spawn(2, "town_center", starts[2])
    w.spawn(1, "town_center" if source == "forest" else "mill", starts[1])
    kind = "wood" if source == "forest" else "food"
    if n <= 0 or 840 % n:
        raise ValueError("unmatched resource amounts")
    for j in range(n):
        x = (34 if far and j == n-1 else 13)+j%3
        w.resource(kind, (x+.5, 9.5+j//3), 840//n, source=source)
    seen = w.observe(1)
    seat = Seat(1, grid.rows, starts, civ="britons")
    ai = HostController(program, seat, catalog=catalog, book=book, allow_approximate=True)
    service = Services(Scan(ai, seen), ai)
    frame = ai.machine.scan(0, service, pc=3861, until=3879)
    return dict(count=n, far=far, supply=840, visible=len(seen.resources),
                wood=frame.fired.count(3869), food=frame.fired.count(3877),
                tags=sorted(ai.state.approximations), last_food_count=frame.goals.get(47))


def programs():
    from tools import host_window_check as history

    window = json.loads(history.RECEIPT.read_bytes())
    return {k: s["script"] for k, s in window["samples"]["k-official"]["seats"].items()}


def thresholds(catalog, book, releases, game):
    from sim.match import Match

    cfg = Match(teams=CASE.teams, cap=100, limit_s=1201, civs=("britons", "britons"))
    p = dev.multi.startup.expand("net075", cfg, releases=releases, game=game, civ="britons")
    if p.digest != programs()["1"]:
        raise ValueError("unexpected K program for the search boundary")
    rows = {s: [cut(p, catalog, book, n, source=s) for n in counts] for s, counts in
            (("forest", (1, 6, 7, 8)), ("berry", (1, 2, 6)), ("herd", (1, 2, 6)))}
    rows["forest"].append(cut(p, catalog, book, 7, far=True))
    return dict(script=p.digest, isolated=True, rows=rows)


def window(catalog, base, kind, releases, game, seconds):
    host = dev.multi.for_layout(CASE, catalog, scenario(base, kind), releases=releases,
                                 game=game, limit_s=seconds+1)
    scripts = host.report()["inputs"]["scripts"]
    if {k: v["script"] for k, v in scripts.items()} != programs():
        raise ValueError("wrong programs for the K rule counters")
    hits, peaks = Counter(), Counter()

    def observe(seat, tick, view, row, prior):
        dev.measure(prior, view, tick, row)
        dev.measure_shelter(prior, view, tick, row, host.frame(int(seat)))
        if seat != "1":
            return
        if tick % 600 == 0:
            print(kind, tick//view.hz, view.pop, view.age, file=sys.stderr, flush=True)
        if prior.tick % 2:
            return
        # These addresses apply only to this frozen K build, slot and civilization.
        stats = host.scan_summary(1, strategic=(85, 90, 91), rules=(3869, 3877, 6150, 756, 888))
        if stats["tick"] != prior.tick:
            raise ValueError("missing K observation")
        hits.update(stats["hits"])
        for i, v in stats["strategic"].items():
            peaks[i] = max(peaks[i], v)

    run = dev.progress.run(host, CASE, seconds, observer=observe)
    return dict(kind=kind, hits=dict(hits), peaks=dict(peaks), run=run)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", required=True, type=Path)
    p.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    p.add_argument("--releases", type=Path)
    p.add_argument("--game", type=Path)
    what = p.add_mutually_exclusive_group()
    what.add_argument("--condition", choices=CONDITIONS)
    what.add_argument("--thresholds", action="store_true")
    p.add_argument("--seconds", type=int, default=1200)
    args = p.parse_args()
    if not 1 <= args.seconds <= 3600:
        p.error("expected 1..3600 seconds")
    dev.multi.startup.use_sim(args.sim)
    catalog, book = dev.progress.profile(args.profiles)
    book["systems"]["shelter"] = dev.multi.economy.shelter(args.profiles, catalog)
    data = dict(schema=SCHEMA, training_eligible=False)
    if args.thresholds:
        data["thresholds"] = thresholds(catalog, book, args.releases, args.game)
    elif args.condition:
        data["control"] = paired(catalog, book, TEAMS[0], SEEDS[0])
        data["observation"] = window(catalog, book, args.condition, args.releases, args.game, args.seconds)
    else:
        data["layouts"] = [paired(catalog, book, t, s) for t in TEAMS for s in SEEDS]
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
    if args.condition:
        result = data["observation"]["run"]
        return int(bool(result["failure"] or not result["finished_window"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
