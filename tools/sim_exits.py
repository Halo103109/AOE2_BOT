"""Fork only the seat encountering a frozen failure. Measurements never enter a View."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import astuple
import gzip
from hashlib import sha256
import json
from pathlib import Path

from sim import Rules
from sim.economy import audit
from sim.rules import digest
from sim.run import report, run
from tools import sim_islands as lab, sim_study as study
from tools.sim_campaign_report import canonical, persist

ROOT = lab.ROOT
PROTOCOL = lab.PROTOCOL.with_name("exits-protocol-v1.json")
PANELS = {name: PROTOCOL.with_name(name + "-v1.json") for name in ("reference", "castle")}
FILES = [
    *lab.FILES,
    PROTOCOL,
    *PANELS.values(),
    Path(__file__).resolve(),
    Path(study.__file__).resolve(),
]


def protocol():
    return json.loads(PROTOCOL.read_bytes())


def parent(source, spec, mirror, rules):
    profile, name = spec["profile"], spec["case"]
    data = json.loads(PANELS[profile].read_bytes())
    (metric,) = [r for r in data["rows"] if r["case"] == name and r["mirror"] == mirror]
    with gzip.open(source / profile / f"{name}-m{int(mirror)}.json.gz", "rb") as fp:
        body = fp.read()
    if data["rules"] != rules.fingerprint or sha256(body).hexdigest() != metric["trial_sha256"]:
        raise ValueError("wrong v1 input")
    raw = json.loads(body)
    trigger = next(e for e in raw["events"] if e["event"] == "rejected")
    if (trigger["reason"], trigger["tick"], trigger["owner"]) != (
        spec["reason"],
        spec["tick"],
        spec["seat"],
    ):
        raise ValueError("different branch point")
    return raw, trigger, metric["trial_sha256"]


def intention(bots, actions):
    def record(bot):
        def decide(view):
            orders = tuple(bot(view))
            actions.append((view.tick, view.owner, [astuple(o) for o in orders]))
            return orders

        return decide

    return {seat: record(bot) for seat, bot in bots.items()}


def pair_start(raw, tick, rules):
    w, bots, cfg, _ = lab.prepare(raw["case"], raw["clock"], rules, raw["mirror"])
    actions = []
    if w.checksum() != raw["initial"] or tick % w.ticks(cfg.interval):
        raise ValueError("different opening or misaligned boundary")
    run(w, intention(bots, actions), interval=cfg.interval, until=tick / w.hz)
    if w.outcome or canonical(actions) != canonical([r for r in raw["actions"] if r[0] < tick]):
        raise ValueError("different decision prefix")
    if canonical(w.events) != canonical(raw["events"][: len(w.events)]):
        raise ValueError("different dynamics prefix")
    return w, bots, actions


def workforce(w, worker, seat):
    """Occupancy immediately after issue and before each physical tick."""
    return Counter(
        "inside" if u.inside else u.order.verb
        for u in w.units.values()
        if u.owner == seat and u.kind == worker
    )


def balance(p, key):
    return tuple(p.totals.get(key, (0, 0, 0, 0)))


def readout(w, trigger, book, inside, base, start_events, bins):
    seat = trigger["owner"]
    start = trigger["tick"]
    events = w.events[start_events:]
    kinds = {
        e["actor"]: e["kind_name"] for e in w.events if e["event"] == "spawn" and e["owner"] == seat
    }
    rejects = Counter(e["reason"] for e in events if e["event"] == "rejected" and e["owner"] == seat)
    deaths = [e for e in events if e["event"] == "death" and e["owner"] == seat]
    farms = {
        e["actor"]: e
        for e in events
        if e["event"] == "foundation" and kinds.get(e["actor"]) == book["field"]
    }
    completed = [e for e in events if e["event"] == "constructed" and e["actor"] in farms]
    left = {}
    for e in events:
        if e["event"] == "unloaded" and e["actor"] in inside and e["carrier"] == trigger["actor"]:
            left.setdefault(e["actor"], (e["tick"] - start) / w.hz)
    delivered = Counter()
    for e in events:
        if e["event"] == "delivery" and e["actor"] in inside:
            delivered[e["resource"]] += e["amount"]

    def first(rows):
        return (min(e["tick"] for e in rows) - start) / w.hz if rows else None

    p = w.players[seat]
    return dict(
        elapsed_s=(w.tick - start) / w.hz,
        status=w.result()["status"],
        winners=w.result()["winners"],
        rejected=dict(rejects),
        originally_inside=len(inside),
        released=len(left),
        first_released_s=min(left.values(), default=None),
        all_released_s=max(left.values()) if inside and len(left) == len(inside) else None,
        inside_deaths=sum(e["actor"] in inside and e["reason"] == "carrier_lost" for e in deaths),
        initial_occupant_deliveries=dict(delivered),
        worker_seconds={k: v / w.hz for k, v in bins.items()},
        deaths=len(deaths),
        workers_lost=sum(e["kind_name"] == book["worker"] for e in deaths),
        first_field_s=first(farms.values()),
        first_field_ready_s=first(completed),
        fields_paid=len(farms),
        fields_ready=len(completed),
        stock=tuple(p.stock),
        **{k: [a - b for a, b in zip(balance(p, k), start_total)] for k, start_total in base.items()},
    )


def intervene(bots, seat, option):
    # Only change a policy option. The actor, position, reason and referee receipts remain private.
    if option not in ("clear_exits", "survey_building") or getattr(bots[seat], option) is not False:
        raise ValueError("unexpected intervention")
    setattr(bots[seat], option, True)


def branch(pair, raw, trigger, option, window):
    w, bots, actions = deepcopy(pair)
    s = trigger["owner"]
    book = bots[s].book
    initial = w.checksum()
    if option:
        intervene(bots, s, option)
    inside = {u.id for u in w.units.values() if u.inside == trigger["actor"] and u.owner == s}
    base = {key: balance(w.players[s], key) for key in ("delivered", "spent", "lost")}
    start_events = len(w.events)
    index = len(actions)
    bins = Counter()
    states = {}
    controllers = intention(bots, actions)
    every = w.ticks(raw["clock"]["interval"])
    cutoff = w.tick + w.ticks(window)

    def measure():
        return readout(w, trigger, book, inside, base, start_events, bins)

    while not w.outcome:
        views = {k: w.observe(k) for k in sorted(bots) if not w.players[k].defeated}
        orders = {k: controllers[k](v) for k, v in views.items()}
        w.issue(orders)
        for _ in range(every):
            bins.update(workforce(w, book["worker"], s))
            w.step()
            if w.tick == cutoff:
                states["window"] = measure()
            if w.outcome:
                break
    audit(w)
    states["final"] = measure()
    states.setdefault("window", states["final"])
    result = report(w)
    data = {k: raw[k] for k in ("case", "clock", "mirror", "initial")}
    data.update(
        schema="islands.branch.trial.v1",
        actions=actions,
        events=w.events,
        outcome=result,
        final=w.checksum(),
        branch=dict(
            tick=trigger["tick"],
            world=initial,
            policy=option,
            seat=s,
            prefix_actions=index,
            prefix_events=start_events,
            measurements=states,
        ),
    )
    if not option:
        for field in ("actions", "events", "final", "outcome"):
            if canonical(data[field]) != canonical(raw[field]):
                raise ValueError(f"unchanged branch diverged in {field}")
    return data, dict(
        **states,
        normalized_events=digest(lab.normalized(w.events, w.grid.width, raw["mirror"])),
        players=digest(result["players"]),
    )


def process(job):
    spec, mirror, source, output, profile, window, verify, replay = job
    rules = Rules.load(profile)
    raw, trigger, parent_hash = parent(source, spec, mirror, rules)
    snapshot = pair_start(raw, trigger["tick"], rules)
    key = f"{spec['profile']}-{spec['case']}-m{int(mirror)}"
    metrics = {}
    files = {}
    root = snapshot[0].checksum()
    for arm, option in (("base", None), ("change", spec["option"])):
        data, values = branch(snapshot, raw, trigger, option, window)
        if data["branch"]["world"] != root or snapshot[0].checksum() != root:
            raise ValueError("snapshot drift")
        body = canonical(data)
        files[arm] = persist(output / f"{key}-{arm}.json.gz", body, verify, True)
        if replay:
            lab.replay(json.loads(body), rules)
        metrics[arm] = values
    return dict(spec=spec, mirror=mirror, world=root, parent=parent_hash, files=files, readings=metrics)


def comparisons(records, plan):
    table = {(row["spec"]["profile"], row["spec"]["case"], row["mirror"]): row for row in records}
    if len(records) != len(table) or len(table) != 2 * len(plan["cases"]):
        raise ValueError("duplicate or missing case")
    result = {}
    for spec in plan["cases"]:
        key = spec["profile"], spec["case"]
        pair = [table.get((*key, flag)) for flag in (False, True)]
        if any(not row or row["spec"] != spec for row in pair):
            raise ValueError("unexpected case")
        for r in pair:
            if not r["readings"]["base"]["window"]["rejected"].get(spec["reason"]):
                raise ValueError("did not reproduce the failure")
            for arm in r["readings"].values():
                a, b = arm["window"], arm["final"]
                if min(plan["window_s"], b["elapsed_s"]) != a["elapsed_s"]:
                    raise ValueError("wrong assessment window")
                if not 0 <= a["released"] <= b["released"] <= b["originally_inside"]:
                    raise ValueError("passenger mismatch")
        result["-".join(key)] = {
            name: pair[0]["readings"][name] == pair[1]["readings"][name] for name in ("base", "change")
        }
    return result


def panel(output, source, overlay, *, workers=1, verify=False, replay=False):
    plan = protocol()
    paths = {"reference": None, "castle": overlay}
    for p, path in paths.items():
        if Rules.load(path).fingerprint != json.loads(PANELS[p].read_bytes())["rules"]:
            raise ValueError("wrong profile")
    jobs = [
        (spec, m, source, output, paths[spec["profile"]], plan["window_s"], verify, replay)
        for spec in plan["cases"]
        for m in (False, True)
    ]
    lock = study.begin(ROOT, FILES, output, verify)
    rows = []
    for row in study.ordered(process, jobs, workers):
        rows.append(row)
        print(
            len(rows),
            row["spec"]["case"],
            row["mirror"],
            [values["final"]["rejected"] for values in row["readings"].values()],
            flush=True,
        )
    result = dict(
        schema="islands.exits.v1",
        rows=rows,
        mirror_checks=comparisons(rows, plan),
        training_eligible=False,
        native_trials=0,
    )
    return study.finish(ROOT, FILES, lock, output, result, verify)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT / "build/study-inputs/islands-v1")
    parser.add_argument("--overlay", type=Path, default=ROOT / "build/sim-data/castle.rules.json")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1 or not args.output.resolve().is_relative_to((ROOT / "build").resolve()):
        parser.error("expected new local study under build/ and a positive worker count")
    data = panel(
        args.output,
        args.source,
        args.overlay,
        workers=args.workers,
        verify=args.verify,
        replay=args.replay,
    )
    print(data["mirror_checks"])


if __name__ == "__main__":
    main()
