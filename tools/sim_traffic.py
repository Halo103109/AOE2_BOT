"""Compare the same worker intents under original and stall-aware contact response."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import gzip
from hashlib import sha256
import json
from math import dist
from pathlib import Path
from unittest.mock import patch

from sim import Rules, Order, combat
from sim.economy import audit
from tools import sim_study as study, teacher_schedule as source
from tools.sim_campaign_report import canonical, persist
from training.worker_clone.evaluation import State, GOODS, desired, expand

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/traffic/plan-v1.json"
FILES = [
    PROTOCOL,
    Path(__file__).resolve(),
    *(ROOT / "sim" / k for k in source.CORE_FILES),
    *(
        ROOT / "tools" / f"{m}.py"
        for m in (
            "sim_study",
            "sim_campaign_report",
            "sim_campaign",
            "sim_campaign_referee",
            "teacher_schedule",
            "teacher_audit",
            "audit_ai",
        )
    ),
    *(ROOT / "training/worker_clone" / k for k in ("__init__.py", "evaluation.py", "model.py")),
]


def protocol():
    return json.loads(PROTOCOL.read_bytes())


def inputs(folder, plan):
    manifest = (folder / "manifest.json").read_bytes()
    if sha256(manifest).hexdigest() != plan["parent_manifest_sha256"]:
        raise ValueError("mismatched working data")
    files = json.loads(manifest)["files"]
    report = (folder / "report.json").read_bytes()
    if (
        sha256(report).hexdigest() != files["report.json"]
        or json.loads(report)["source_sha256"] != plan["parent_source_sha256"]
    ):
        raise ValueError("unrecognized training run")
    rows = [(k, h) for k, h in files.items() if k.startswith("traces/") and k.endswith(".json.gz")]
    if len(rows) != plan["records"]:
        raise ValueError("incomplete parent traces")
    return sorted(rows)


def monitor(world, side, orders, plan, *, enabled):
    """One job per process. The disabled mode bypasses only the new contact correction."""
    before = world.checksum()
    receipts = world.issue({side: orders})
    if len(orders) != len(receipts) or any(r[2] for r in receipts):
        raise ValueError("worker assignment rejected")
    active = {o.actor: world.units[o.actor] for o in orders}
    original = {i: u.order for i, u in active.items()}
    roles = {i: world.nodes[u.order.target].kind for i, u in active.items()}
    epsilon = plan["epsilon"]
    stalled = Counter()
    worst = Counter()
    limit = world.ticks(plan["stalled_s"])
    last = {i: (u.pos, u.cargo, u.work) for i, u in active.items()}
    # A reversible switch at the collision integrator leaves world state and all commands unchanged.
    with patch.object(combat, "move", partial(combat.move, sidestep=enabled)):
        while world.tick < world.ticks(plan["seconds"]):
            world.step()
            for i, u in active.items():
                prev, cargo, work = last[i]
                dx = dist(u.pos, prev)
                spec = world.spec(u)
                if (
                    dx > spec.speed / world.hz + 1e-7
                    or not world.grid.allows(u.pos, spec.medium)
                    or not world.grid.straight(prev, u.pos, spec.medium)
                    or u.order != original[i]
                ):
                    raise ValueError("motion limit or order violated")
                if dx <= epsilon and cargo == u.cargo and work == u.work:
                    stalled[i] += 1
                    worst[i] = max(worst[i], stalled[i])
                else:
                    stalled[i] = 0
                last[i] = (u.pos, u.cargo, u.work)
    audit(world)
    paid = Counter()
    earners = set()
    first = None
    for e in world.events:
        if e["event"] == "delivery":
            first = e["tick"] if first is None else first
            paid[e["resource"]] += e["amount"]
            earners.add(e["actor"])
    p = world.players[side]
    carrier = Counter()
    for u in active.values():
        if u.cargo:
            carrier[u.cargo_kind] += u.cargo
    if (
        tuple(p.stock) != expand(paid)
        or tuple(p.totals["delivered"]) != expand(paid)
        or tuple(p.totals["collected"]) != expand(paid + carrier)
    ):
        raise ValueError("resource conservation failed")
    metrics = dict(
        stalled_now=sum(stalled[k] >= limit for k in active),
        stalled_ever=sum(worst[k] >= limit for k in active),
        max_stall_ticks=max(worst.values(), default=0),
        no_return=len(active) - len(earners),
        workers=len(active),
        no_delivery=len(set(roles.values()) - set(paid)),
        received=sum(paid.values()),
        sidesteps=world.counts["sidestep"],
    )
    return dict(
        metrics=metrics,
        before=before,
        final=world.checksum(),
        roles=roles,
        orders=[dict(actor=o.actor, target=o.target, verb=o.verb) for o in orders],
        stalled=stalled,
        worst=worst,
        delivered=dict(paid),
        carried=dict(carrier),
        first=first,
        events=world.events,
    )


def check_base(saved, ref):
    if (
        ref["before"] != saved["initial"]
        or ref["final"] != saved["final"]
        or ref["delivered"] != saved["delivered"]
        or ref["carried"] != saved["carried"]
        or ref["first"] != saved["first_delivery_tick"]
        or canonical(ref["events"]) != canonical(saved["events"])
    ):
        raise ValueError("archived controls changed")


def experiment(record, plan, rules, book):
    state = State(*record["context"], "anonymous")
    point = desired(state, tuple(record["counts"]))
    trials = []
    for flipped, saved in zip((False, True), record["orientations"], strict=True):
        world, seat, _ = source._scene(point, flipped, rules, book)
        if world.hz != plan["hz"] or seat != saved["seat"]:
            raise ValueError("unpaired fixture")
        opening = world.checksum()
        orders = [Order(**row) for row in saved["orders"]]
        if (
            len(set(o.actor for o in orders)) != len(orders)
            or len(orders) != state.villagers
            or not all(o.verb == "gather" for o in orders)
        ):
            raise ValueError("invalid original assignment")
        ref = monitor(world.fork(), seat, orders, plan, enabled=False)
        check_base(saved, ref)
        candidate = monitor(world.fork(), seat, orders, plan, enabled=True)
        if (
            world.checksum() != opening
            or candidate["roles"] != ref["roles"]
            or candidate["before"] != opening
        ):
            raise ValueError("different workers or snapshot drift")
        trials.append(dict(base=ref, change=candidate))
    for arm in ("base", "change"):
        for key in ("metrics", "delivered", "carried", "first"):
            if trials[0][arm][key] != trials[1][arm][key]:
                raise ValueError("mirrored " + key + " differs")
    return trials


def process(args):
    name, pin, source_dir, output, plan, verify = args
    body = gzip.decompress((source_dir / name).read_bytes())
    if sha256(body).hexdigest() != pin:
        raise ValueError("assignment changed")
    record = json.loads(body)
    results = experiment(
        record, plan, Rules.load(), json.loads((ROOT / "sim/openings.json").read_bytes())
    )
    receipt = persist(
        output / Path(name).name, canonical(dict(parent=pin, trials=results)), verify, True
    )
    return dict(sha256=receipt, **{arm: results[0][arm]["metrics"] for arm in ("base", "change")})


def summarize(rows, total):
    if len(rows) != total or len(set(r["sha256"] for r in rows)) != total:
        raise ValueError("missing or duplicate trajectory")
    receipt = dict(
        groups=total,
        worker_pairs=sum(r["base"]["workers"] for r in rows),
        mirrored_branches=4 * total,
        native_trials=0,
        training_updates=0,
    )
    for arm in ("base", "change"):
        if any(r[arm]["workers"] != r["base"]["workers"] for r in rows):
            raise ValueError("worker count mismatch")
        cols = Counter()
        for r in rows:
            cols.update(r[arm])
        cols["max_stall_ticks"] = max(row[arm]["max_stall_ticks"] for row in rows)
        receipt[arm] = dict(cols)
    receipt["shifts"] = {}
    for key in ("stalled_now", "no_return", "no_delivery", "received"):
        diffs = [r["change"][key] - r["base"][key] for r in rows]
        receipt["shifts"][key] = dict(
            lower=sum(v < 0 for v in diffs),
            higher=sum(v > 0 for v in diffs),
            same=diffs.count(0),
            max=max(diffs),
            min=min(diffs),
        )
    receipt["cases_with_sidestep"] = sum(bool(r["change"]["sidesteps"]) for r in rows)
    receipt["rows_sha256"] = sha256(canonical(rows)).hexdigest()
    return receipt


def panel(folder, output, workers=1, verify=False):
    plan = protocol()
    files = inputs(folder, plan)
    lock = study.begin(ROOT, FILES, output, verify)
    jobs = [(name, pin, folder, output, plan, verify) for name, pin in files]
    rows = []
    for row in study.ordered(process, jobs, workers):
        rows.append(row)
        if len(rows) % 40 == 0:
            print(len(rows), "mirrored comparisons", flush=True)
    persist(output / "details.json", canonical(rows), verify)
    summary = dict(schema="traffic.study.v1", **summarize(rows, plan["records"]))
    return study.finish(ROOT, FILES, lock, output, summary, verify)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--source", type=Path, default=ROOT / "build/study-inputs/worker-clone-01")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    if args.workers < 1 or not args.output.resolve().is_relative_to((ROOT / "build").resolve()):
        ap.error("use positive workers and an output under build/")
    report = panel(args.source, args.output, args.workers, args.verify)
    print(json.dumps({k: v for k, v in report.items() if k != "source"}))


if __name__ == "__main__":
    main()
