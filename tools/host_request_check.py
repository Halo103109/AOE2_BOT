"""Isolated observations on complete K scans. Only the unmodified loop issues real orders."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

from tools import host_order_check as source


SCHEMA = "ab.host.request-sensitivity.v1"
RECEIPT = source.dev.RECEIPT.with_name("host-request-sensitivity.json")
digest = source.sites.digest
CASES = dict(control=(0, "skirmisher", 0), two=(2, "skirmisher", 0),
             three=(3, "skirmisher", 0), six=(6, "skirmisher", 0),
             elite=(3, "elite_skirmisher", 0), remembered=(3, "skirmisher", 1),
             spears=(3, "spearman", 0))


def additions(view, kind, count, age, rules):
    """A synthetic observation only, with disjoint handles. No entity spawns."""
    from sim.model import Contact

    tc = next(u for u in view.own if u.kind == "town_center" and u.finished)
    first = max((c.id for c in (*view.memory, *view.visible)), default=0)+1_000_000
    # Same notional positions across troop kinds at the edge of the home area.
    # This does not test pathfinding, sight lines, collision or approach time.
    return tuple(Contact(first+n, 2, kind,
                         (tc.pos[0]+4+n%2, tc.pos[1]-1+n//2),
                         rules.types[kind].hp, view.tick-age*view.hz, True) for n in range(count))


def readout(response):
    scan = response["scan"]
    hits, g = scan["hits"], scan["goals"]
    checks, calls = hits[9240], hits[9249]
    result = None
    if checks == calls == 1:
        result = dict(skirm=g[source.shadow.bridge.RAW[3]], ack=g[source.shadow.xs.ACK],
                      bow=g[source.shadow.xs.SCORES[2]], counter=g[source.shadow.xs.SCORES[3]],
                      advice=g[source.shadow.bridge.ADVICE], valid=g[source.shadow.bridge.VALID])
    orders = Counter(o.item for o in response["orders"] if o.verb == "train" and o.item != "villager")
    return dict(checks=checks, calls=calls, reply=result, proposals=dict(orders),
                seen_input=g[source.early.ROSTER[3]] if checks == 1 else None)


def inspect(view, read, frame, summary, rules):
    cases = {}
    seen = source.seen_skirmishers(view)
    for name, (n, kind, ago) in CASES.items():
        result = read(extra_contacts=additions(view, kind, n, ago, rules),
                      goals=source.GOALS, rules=source.RULES)
        if (result["committed"] is not False or result["isolated"] is not True
                or result["extra_visible"] != (0 if ago else n)
                or result["extra_memory"] != (n if ago else 0)):
            raise ValueError("invalid sensitivity check")
        if name == "control" and (result["scan"] != summary or result["orders"] != frame.orders):
            raise ValueError("untouched preview differed from the committed scan")
        cases[name] = readout(result)
    return dict(tick=view.tick, age=view.age, seen=seen, cases=cases)


def run(home, releases, game, civ, seconds):
    catalog, book = source.dev.progress.profile(
        home, civilizations=json.loads((game/"resources/_common/dat/civilizations.json").read_bytes()),
        labels=tuple(source.PINS))
    rows = []

    def inspector(view, read, frame, summary):
        rows.append(inspect(view, read, frame, summary, catalog.rules))
        if len(rows) == 1:
            print(civ, "first natural check", view.tick, file=sys.stderr, flush=True)

    window = source.run(catalog, book, seconds, releases, game, civ, "both", inspector=inspector)
    if (window["tick"] != 2*seconds or window["failure"] or window["status"] != "running"
            or sum(row["cases"]["control"]["checks"] for row in rows) != window["hits"][9240]):
        raise ValueError("incomplete K session")
    return dict(schema=SCHEMA, training_eligible=False, hypothetical=True, civ=civ,
                seconds=seconds, tick=window["tick"], hz=2, input_digest=window["input_digest"],
                session_digest=window["session_digest"], raw_window_digest=digest(window),
                scripts=window["scripts"], first=window["first"], cases=rows)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    p.add_argument("--releases", type=Path, required=True)
    p.add_argument("--game", type=Path, required=True)
    p.add_argument("--civ", choices=source.PINS, required=True)
    p.add_argument("--seconds", type=int, default=1500)
    args = p.parse_args()
    if not 1 <= args.seconds <= 3600:
        p.error("expected 1..3600 seconds")
    source.dev.multi.startup.use_sim(args.sim)
    row = run(args.profiles, args.releases, args.game, args.civ, args.seconds)
    print(json.dumps(row, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
