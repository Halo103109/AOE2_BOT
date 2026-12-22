"""Observe a pinned K seat against a local official script. No play labels or fitting."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

from tools import host_development_check as dev, host_k_check as shadow
from tools import host_resource_check as sites, net_early_per as early


SCHEMA = "ab.host.orders.v2"
CASE = dev.CASES["k-official"]
GOALS = (*shadow.bridge.RAW, *shadow.xs.SCORES, shadow.xs.ACK,
         shadow.bridge.VALID, shadow.bridge.ADVICE, early.CIV, early.HOSTILE, early.ROSTER[3], shadow.CHOSEN)
RULES = (711, 9203, 9240, 9241, 9249, 9250, 9251)
BOWS = {"archer", "crossbowman", "arbalester"}
SKIRM = {"skirmisher", "elite_skirmisher"}


PINS = {
    "britons": {"1": "ba6131cd21fad9ceae1876c48e55e7eec634322ef254321ef952a7a4d275ddd6",
                "2": "6f6ff5e0cf5ca279d065aa17c517e938d03c46a359e38adefaa82152471c587d"},
    "byzantines": {"1": "c70a1c7f54b8cc52418e7273bed40aa031ac5860f42650e75e88f4f9eb6efa65",
                   "2": "ad66018f45dbf21b514f321a25e8b426d7d68d8c25e4cb12b5ed06cb95ebb7a9"},
}


def validate_programs(inputs, civ):
    ids = {k: item["script"] for k, item in inputs["scripts"].items()}
    if (ids != PINS[civ] or inputs["scripts"]["1"]["rules"] != 9254 or inputs["humans"]
            or tuple(inputs["scenario"]["civs"]) != (civ, "britons")
            or inputs["reverse"] or inputs["seed"] != 11):
        raise ValueError("cannot read these rule addresses on different programs or seats")
    return ids


def seen_skirmishers(view):
    return sum(u.kind in SKIRM and u.owner not in view.allies for u in view.visible)


def capture(view, frame, summary):
    if summary["tick"] != view.tick or frame.step.tick != view.tick+1:
        raise ValueError("expected a newly committed scan with the matching prior view")
    seen = seen_skirmishers(view)
    military = []
    for order, receipt in zip(frame.orders, frame.receipts, strict=True):
        if order.verb == "train" and order.item != "villager":
            queue = next(u.queue for u in view.own if u.id == order.actor)
            military.append(dict(item=order.item, queued=len(queue), accepted=receipt.accepted,
                                 reason=receipt.reason))
    hits = summary["hits"]
    raw = decision = None
    if hits[9240] == 1:
        g = summary["goals"]
        decision = dict(civ=g[early.CIV], hostile=g[early.HOSTILE], skirm=g[early.ROSTER[3]])
    # Final registers cannot identify two different callbacks within a scan.
    if hits[9249] == hits[9240] == 1:
        g = summary["goals"]
        raw = dict(skirm=g[shadow.bridge.RAW[3]], ack=g[shadow.xs.ACK],
                   valid=g[shadow.bridge.VALID], advice=g[shadow.bridge.ADVICE],
                   bow=g[shadow.xs.SCORES[2]], counter=g[shadow.xs.SCORES[3]])
    return dict(tick=view.tick, age=view.age, seen=seen, orders=military, hook=hits[711],
                checks=hits[9240], evaluations=hits[9249], valid=hits[9250], advice=hits[9251],
                detail=raw, decision=decision, passed=hits[9241])


def run(catalog, base, seconds, releases, game, civ, layout, *, inspector=None):
    from sim.match import Match, setup
    from sim.per.language import ScriptError

    civs = (civ, "britons")
    book = sites.scenario(base, layout)
    cfg = Match(teams=CASE.teams, cap=100, civs=civs, limit_s=seconds+1)
    w, _ = setup(cfg, rules=catalog.rules, book=book, seed=11)
    control = sites.layout(w, book)
    host = dev.multi.for_layout(CASE, catalog, book, releases=releases, game=game, limit_s=seconds+1,
                                 civs=civs)
    inputs = host.report()["inputs"]
    scripts = validate_programs(inputs, civ)
    if "shelter" in host.observe(1).modules:
        raise ValueError("this control predates the optional shelter system")
    rows, calls, visible = [], Counter(), Counter()
    born, first = {}, {}
    failure = None
    tracking = set()
    hz = host.observe(1).hz
    last = None
    try:
        while not host.done and host.turn.tick < seconds*hz:
            before = host.observe(1)
            read = host.scan_probe(1) if inspector is not None and not before.tick % 2 else None
            host.step(ticks=1)
            turn = host.turn.tick
            if not turn % (hz*300):
                print(turn//hz, host.observe(1).pop, host.observe(2).pop,
                      "seen peak", max(visible, default=0), file=sys.stderr, flush=True)
            if not before.tick % 2:
                detail = host.scan_summary(1, goals=GOALS, rules=RULES)
                one = capture(before, host.frame(1), detail)
                if read is not None and one["checks"]:
                    inspector(before, read, host.frame(1), detail)
                calls.update(detail["hits"])
                visible[one["seen"]] += 1
                state = one["age"], one["seen"]
                if one["hook"] or one["orders"] or one["checks"] or state != last:
                    rows.append(one)
                last = state
                if one["seen"] and "seen" not in first:
                    first["seen"] = before.tick
                if one["seen"] >= 3 and "three_seen" not in first:
                    first["three_seen"] = before.tick
            for seat in (1, 2):
                for u in host.observe(seat).own:
                    if not u.finished or u.kind not in SKIRM | BOWS:
                        continue
                    if (seat, u.id) not in tracking:
                        tracking.add((seat, u.id))
                        born.setdefault(str(seat)+"/"+u.kind, []).append(turn)
    except ScriptError as exc:
        failure = str(exc)
    result = host.report()
    return dict(schema=SCHEMA, training_eligible=False, status=host.turn.status,
                seconds=seconds, tick=host.turn.tick, hz=hz, seed=11, control=control, failure=failure,
                input_digest=result["input_digest"], session_digest=result["session_digest"],
                scripts=scripts, catalog=inputs["catalog"], civ=civ, layout=layout,
                build=inputs["opening"], blocked=result["scripts"]["1"]["blocked"],
                tags=result["scripts"]["1"]["approximation_tags"],
                produced={k: {item[8:]: n for item, n in v["completed"].items()
                              if item.startswith("trained/")} for k, v in result["scripts"].items()},
                first=first, first_appearance=born, hits=dict(calls), observations=dict(visible),
                all_xs=result["scripts"]["1"]["xs_calls"], rows=rows)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", required=True, type=Path)
    p.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    p.add_argument("--releases", type=Path)
    p.add_argument("--game", required=True, type=Path)
    p.add_argument("--civ", choices=PINS, required=True)
    p.add_argument("--layout", choices=sites.CONDITIONS, default="both")
    p.add_argument("--seconds", type=int, default=2400)
    args = p.parse_args()
    if not 1 <= args.seconds <= 7200:
        p.error("expected 1..7200 seconds")
    dev.multi.startup.use_sim(args.sim)
    table = args.game / "resources/_common/dat/civilizations.json"
    inputs = dev.progress.profile(args.profiles, civilizations=json.loads(table.read_bytes()),
                                  labels=tuple(PINS))
    data = run(*inputs, args.seconds, args.releases, args.game, args.civ, args.layout)
    print(json.dumps(data, sort_keys=True, allow_nan=False, indent=2))
    return int(bool(data["failure"] or data["tick"] != data["hz"]*data["seconds"]))


if __name__ == "__main__":
    raise SystemExit(main())
