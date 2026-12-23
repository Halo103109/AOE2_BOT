"""Follow real package orders through the simulation. Diagnostics only, no training."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

from tools import host_match_check as multi

SCHEMA = "ab.host.progress.v1"
RECEIPT = multi.RECEIPT.with_name("host-progress.json")
SPLIT = RECEIPT.with_name("host-split-herd.json")
OFFSETS = [[0, 0], [-1, 0], [0, -1], [-1, -1], [0, 1], [-1, 1], [-2, 0]]
CASES = {
    "k-official": multi.CASES["k-official"],
    "core-immortal": multi.CASES["core-immortal"],
    "rehoboam-empty": multi.Case((None, None), ("rehoboam180k", None)),
}
SECONDS = 300
ARRIVAL = {"building_edge": True, "crowding_radii": 3}


def profile(home, *, civilizations=None, labels=(), inventory=False):
    catalog, base = multi.economy.profile(home, classes=True, civilizations=civilizations, labels=labels,
                                          inventory=inventory)
    book, _ = multi.labor.scenario(base, "both")
    book["systems"]["arrival"] = dict(ARRIVAL)
    if not all(catalog.ids[k] in catalog.classes for k in catalog.rules.types):
        raise ValueError("incomplete class binding")
    return catalog, book


def split_herd(catalog, book, case, limit_s):
    """Compare terrain and budget before any seat acts. Only the referee sees both maps."""
    from sim.match import Match, setup
    cfg = Match(teams=case.teams, cap=100, limit_s=limit_s, civs=("britons",)*len(case.teams))
    groups = [None]*len(book["sites"])
    groups[book["site_sources"].index("herd")] = OFFSETS
    changed = dict(book, site_groups=groups)
    maps, supplies = [], []
    for scenario, expected in ((book, 1), (changed, len(OFFSETS))):
        w, _ = setup(cfg, book=scenario, rules=catalog.rules, seed=11)
        other = sorted((v.kind, v.pos, v.amount, v.medium, w.harvest.source(k))
                       for k, v in w.nodes.items() if k not in w.livestock.animals)
        maps.append(multi.startup.digest([w.grid.rows, w.grid.heights, other]))
        stock = []
        for owner in sorted(w.players):
            animals = [w.nodes[k].amount for k, a in w.livestock.animals.items() if a.keeper == owner]
            if len(animals) != expected:
                raise ValueError("unexpected initial herd size")
            stock.append(sum(animals))
        supplies.append(stock)
    if maps[0] != maps[1] or supplies[0] != supplies[1]:
        raise ValueError("comparing different maps, non-herd sites or initial food")
    return changed, dict(base_map_sha256=maps[0], herd_food=supplies[0], offsets=OFFSETS)


def frame_stats(view):
    sites = {x[0]: x[1] for x in view.resources}
    workers = Counter((sites.get(u.order.target, "unknown") if u.order.verb == "gather"
                       else u.order.verb) for u in view.own if u.kind == "villager" and u.finished)
    return dict(age=view.age, stock=list(view.stock), used=view.pop, limit=view.limit,
                workers=dict(workers), finished=dict(Counter(u.kind for u in view.own if u.finished)),
                foundations=dict(Counter(u.kind for u in view.own if not u.finished)),
                visible_enemies=len([u for u in view.visible if u.owner not in view.allies]))


def run(match, case, seconds, *, observer=None):
    """Tick boundaries are post-step. A tick N receipt corresponds to tick N-1 input."""
    from sim.per.language import ScriptError
    hz = match.observe(1).hz
    deadline = hz*seconds
    rows = {str(k): dict(sample=sample, initial=frame_stats(match.observe(k)),
                         events={}, removed={}, snapshots={})
            for k, sample in enumerate(case.scripts, 1) if sample}
    failure = None
    try:
        while not match.done and match.turn.tick < deadline:
            before = {k: match.observe(int(k)) for k in rows}
            match.step({k: [] for k in match.required}, ticks=1)
            tick = match.turn.tick
            for key, row in rows.items():
                frame = match.frame(int(key))
                if not frame.active and frame.step.tick != tick:
                    continue
                events, view = row["events"], frame.view
                if observer is not None:
                    observer(key, tick, view, row, before[key])
                for o, receipt in zip(frame.orders, frame.receipts, strict=True):
                    if not receipt.accepted:
                        continue
                    if o.verb in ("train", "research", "build", "attack", "rally", "board", "unload"):
                        events.setdefault(o.verb + ("/"+o.item if o.item else ""), tick)
                    if o.verb in ("retire", "cancel_build"):
                        kind = next(u.kind for u in before[key].own if u.id == o.actor)
                        name = o.verb+"/"+kind
                        row["removed"][name] = row["removed"].get(name, 0)+1
                if view.age > before[key].age:
                    events.setdefault("reached_age/"+str(view.age), tick)
                if any(u.owner not in view.allies for u in view.visible):
                    events.setdefault("contact", tick)
                if tick % hz == 0 or tick == deadline:
                    for u in view.own:
                        if u.finished:
                            events.setdefault("observed/"+u.kind, tick)
                if tick == deadline or tick in (45*hz, 120*hz) or not tick % (300*hz):
                    row["snapshots"][str(tick)] = frame_stats(view)
    except ScriptError as exc:
        failure = str(exc)
    full = match.report()
    for key, row in rows.items():
        identity = full["inputs"]["scripts"][key]
        data = full["scripts"][key]
        row["host"] = multi.compact(data, identity)
        row["denied"] = data["denied_requests"]
        row["ledger"] = {k: list(v) for k, v in data["accounts"].items()}
    return dict(training_eligible=False, hz=hz, seconds=seconds, tick=match.turn.tick,
                finished_window=match.turn.tick == deadline, status=match.turn.status, failure=failure,
                seed=full["inputs"]["seed"], manual_empty=list(full["inputs"]["humans"]), seats=rows,
                input_digest=full["input_digest"], session_digest=full["session_digest"],
                arrival=full["arrival"], report_sha256=multi.startup.digest(full))


def packet(samples):
    return dict(schema=SCHEMA, samples=samples, samples_sha256=multi.startup.digest(samples))


def verify(receipt, actual):
    rows = receipt.get("samples", {})
    if not actual or set(rows) != set(CASES) or receipt != packet(rows):
        raise ValueError("invalid progress receipt")
    for key, result in actual.items():
        if (result != rows.get(key) or result.get("seconds") != SECONDS
                or result.get("training_eligible") is not False
                or result.get("failure") is not None or not result.get("finished_window")
                or result.get("tick") != result["hz"]*SECONDS):
            raise ValueError(f"changed or incomplete progress sample: {key}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    parser.add_argument("--releases", type=Path)
    parser.add_argument("--game", type=Path)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--seconds", type=int, default=SECONDS)
    parser.add_argument("--split-herd", action="store_true", help="Split the same food into seven objects")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 7200 or args.check and args.seconds != SECONDS:
        parser.error("expected 1..7200 seconds; --check uses the fixed window")
    multi.startup.use_sim(args.sim)
    catalog, book = profile(args.profiles)
    samples = {}
    for key in dict.fromkeys(args.case or CASES):
        limit_s = max(120, args.seconds+1)
        selected, control = split_herd(catalog, book, CASES[key], limit_s) if args.split_herd else (book, None)
        game = multi.for_layout(CASES[key], catalog, selected, releases=args.releases, game=args.game,
                                limit_s=limit_s)
        row = samples[key] = run(game, CASES[key], args.seconds)
        if control:
            row["control"] = control
        print(key, row["tick"], row["failure"] or row["status"], file=sys.stderr, flush=True)
    if args.check:
        verify(json.loads((SPLIT if args.split_herd else RECEIPT).read_bytes()), samples)
        print("Verified", len(samples), "progress samples", multi.startup.digest(samples))
    else:
        print(json.dumps(packet(samples), sort_keys=True, indent=2, allow_nan=False))
    return int(any(row["failure"] or not row["finished_window"] for row in samples.values()))


if __name__ == "__main__":
    raise SystemExit(main())
