"""Test two fixed, non-deployed interventions for the two nominated weak skills."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import dist
from pathlib import Path

from tools.project_data import next_folder
from . import (batch_data as bd, battle, battle_set, doctrine, execution as ex, focus, grace,
               lane, local_view, paired, results)
from .batch_data import require

PLAN = ex.load("apprentice-followup-v1")
CREW = frozenset(("knight", "spearman", "militia"))
TOPICS = {"L04": "cavalry", "B02": "siege"}


def layouts():
    """A match is one geometry, never a count of its variants or mirrors."""
    spec = PLAN["groups"]
    used = {key for i in range(512) for key in battle_set.geometry(i)[:2]}
    for stage in ("pilot", "study"):
        used.update(key for g in battle_set.design(stage) for key in g["shapes"][:2])
    panel = []
    for i in range(spec["start"], spec["start"] + spec["count"]):
        keys = battle_set.geometry(i)[:2]
        require(used.isdisjoint(keys) and len(set(keys)) == 2, "reused geometry")
        used.update(keys)
        panel.append(dict(group=f"probe:{i}", index=i, land=keys))
    return panel


def check():
    ex.check_source()
    public = json.loads(results.PUBLIC.read_bytes())
    require(bd.digest(public) == PLAN["source_results"] and public["controls"] == PLAN["controls"] and
            public["simulator"] == PLAN["simulator"] and not PLAN["deployment"] and not PLAN["retraining"] and
            public["decision"]["research_only"] == sorted(TOPICS), "protocol changed")
    require(PLAN["comparisons"]["L04"]["duration_s"] == PLAN["comparisons"]["B02"]["fork_s"]
            == battle.DURATION_S, "wrong fork time")


def _init(controls):
    global STUDENTS
    STUDENTS = {t: ex.bind(ex.read_controls(controls, t, PLAN["controls"]))["student"]
                for t in TOPICS.values()}
    doctrine.advise = ex.disabled


def _siege_state(record):
    """Replay only recorded actions. Check exact 30s equality before extending the cutoff."""
    w, seat, actor, home = battle.prepare("siege", record["index"], record["variant"], record["mirror"])
    kinds = {k: u.kind for k, u in w.units.items()}
    initial = w.units[actor].hp
    guards = {u.id: u.hp for u in w.observe(seat).own if u.kind in CREW}
    w.limit = PLAN["comparisons"]["B02"]["duration_s"] * w.hz
    prev, distance = None, 0.0
    for row, (tick, action, issued) in zip(record["trace"], record["report"]["decisions"], strict=True):
        require(w.tick == tick and actor in w.units, "unexpected start")
        view = w.observe(seat)
        unit = next(u for u in view.own if u.id == actor)
        x, menu = doctrine.observe(view, actor, w.rules, home, (w.grid.width, w.grid.height), previous=prev)
        require(x == row["x"] and list(menu) == row["legal"], "observations drifted")
        prev, order = x["self_hp"], menu[action]
        require(issued is (order is not None and order != unit.order), "different order")
        if issued:
            ack = w.issue({seat: [order]})
            require(len(ack) == 1 and not ack[0][2], "rejected order")
        while w.tick < tick + battle.PERIOD_S*w.hz and w.outcome is None and actor in w.units:
            pos = w.units[actor].pos
            w.step()
            if actor in w.units:
                distance += dist(pos, w.units[actor].pos)
    w.advance(until=battle.DURATION_S)
    require(w.tick == record["report"]["tick"] and
            battle.assess(w, actor, kinds, initial) == record["report"]["outcome"], "30s settlement drift")

    def settle(branch):
        branch.advance(until=branch.limit / branch.hz)
        out = battle.assess(branch, actor, kinds, initial)
        out["escort_dead"] = sum(uid not in branch.units for uid in guards)
        out["escort_lost_hp"] = sum(hp-(branch.units[uid].hp if uid in branch.units else 0)
                                   for uid, hp in guards.items())
        return out

    actor_now = w.units.get(actor)
    verb, gap = "dead", None
    if actor_now:
        verb = actor_now.order.verb
        if verb == "attack" and (target := w.units.get(actor_now.order.target)):
            types = w.rules.types
            gap = max(0, local_view._sep(actor_now.pos, target.pos, types[actor_now.kind], types[target.kind])
                      - types[actor_now.kind].reach)
    clearing = w.fork()
    orders = [] if w.outcome is not None else lane.orders(w.observe(seat), actor, w.rules, home)
    if orders:
        ack = clearing.issue({seat: orders})
        require(len(ack) == len(orders) and not any(a[2] for a in ack), "escort order rejected")
    base, intervention = settle(w), settle(clearing)
    require(orders or base == intervention, "untouched branches diverged")
    return dict(active_order=verb, gap=None if gap is None else round(gap, 3), moved=round(distance, 3),
                escorts=[o.actor for o in orders], baseline=base, candidate=intervention,
                changed=bool(orders), first30=record["report"]["outcome"])


def _trial(skill, index, variant, mirror):
    topic = TOPICS[skill]
    net = STUDENTS[topic]
    if skill == "B02":
        trace = []
        _, report = battle.play(topic, index, variant, net, mirror=mirror, trace=trace)
        pair = _siege_state(dict(index=index, variant=variant, mirror=mirror, trace=trace, report=report))
        pair["common_commands"] = report["decisions"]
        return pair
    _, a = battle.play(topic, index, variant, net, mirror=mirror)
    _, b = battle.play(topic, index, variant, grace.wrap(net), mirror=mirror)
    changed = a["decisions"] != b["decisions"]
    if changed:
        first = next(i for i, (u, v) in enumerate(zip(a["decisions"], b["decisions"])) if u != v)
        require(a["decisions"][first][1] == "withdraw" and b["decisions"][first][1] == "keep",
                "unplanned intervention")
    else:
        require(a["outcome"] == b["outcome"], "unmodified trajectories diverged")
    return dict(baseline=a["outcome"], candidate=b["outcome"], changed=changed,
                original_commands=a["decisions"], intervention_commands=b["decisions"])


def _job(job):
    skill, item, v = job
    left, right = (_trial(skill, item["index"], v, m) for m in (False, True))
    require(bd.digest(left) == bd.digest(right), f"mirror discrepancy {skill} {item['index']} {v}")
    return dict(skill=skill, group=item["group"], index=item["index"], variant=v, result=left)


def screen(skill, metrics):
    spec = PLAN["comparisons"][skill]
    primary = metrics[spec["metric"]]
    if "min_gain" in spec:
        effect = primary["delta"] >= spec["min_gain"] and primary["lo"] > 0
    else:
        effect = primary["delta"] <= -spec["min_reduction"] and primary["hi"] < 0
    harms = [k for k in spec["nonincreasing"] if metrics[k]["delta"] > 0]
    harms += [k for k in spec.get("nondecreasing", []) if metrics[k]["delta"] < 0]
    return dict(benefit=effect, regressions=harms, screen_passed=effect and not harms)


def summarize(skill, records):
    stats = PLAN["statistics"]
    pairs = [row["result"] for row in records]
    groups = [row["group"] for row in records]
    compare = paired.compare(groups, [p["candidate"] for p in pairs], [p["baseline"] for p in pairs],
                             seed=stats["seed"], draws=stats["draws"])
    fields = set(ex.PLAN["guards"][TOPICS[skill]])
    fields.update(PLAN["comparisons"][skill]["nonincreasing"])
    metrics = {k: compare["metrics"][k] for k in sorted(fields)}
    out = dict(layouts=compare["groups"], pairs=len(pairs), changed=sum(p["changed"] for p in pairs),
               metrics=metrics, **screen(skill, metrics))
    if skill == "B02":
        subset = [r for r in records if r["result"]["first30"]["never_fired"]]
        rescued, lost = [], []
        for r in subset:
            p = r["result"]
            a, b = p["baseline"]["never_fired"], p["candidate"]["never_fired"]
            if a != b:
                (rescued if a else lost).append([r["index"], r["variant"]])
        out["no_fire_at_30s"] = dict(pairs=len(subset), rescued=rescued, lost=lost,
                                    still_no_fire=sum(r["result"]["baseline"]["never_fired"] for r in subset))
    return out


def validation_review(root, controls):
    counts = Counter()
    rescued = []
    for r in focus.ledger(root, controls).values():
        if r["topic"] != "siege" or r["policy"] != "student" or r["mirror"]:
            continue
        if focus.classify(r)["bucket"] != "assault_no_fire":
            continue
        p = _siege_state(r)
        if p["baseline"]["fired"]:
            counts["late"] += 1
        elif p["candidate"]["fired"]:
            counts["only_with_clearance"] += 1
            rescued.append([r["index"], r["variant"]])
        else:
            counts["still_silent"] += 1
    return dict(untouched_then_intervention=counts, rescued=rescued)


def verify(root):
    """Check all stored pairs and reproduce aggregate statistics against the published receipt."""
    check()
    official = ex.load("apprentice-probes-v1")
    receipt = json.loads((root / "report.json").read_bytes())
    panel = layouts()
    require(bd.digest(official) == bd.digest(receipt) and receipt["protocol"] == bd.digest(PLAN)
            and receipt["panel"] == bd.digest(panel) and not receipt["deployment"]
            and receipt["mismatches"] == 0, "unrecognized probe report")
    expected = {(skill, g["group"], g["index"], v) for skill in TOPICS for g in panel
                for v in range(PLAN["groups"]["variants"])}
    require(len(expected) == receipt["mirror_pairs"], "unexpected number of pairs")
    h = sha256()
    by_skill = {k: [] for k in TOPICS}
    with (root / "pairs.jsonl").open("rb") as f:
        for line in f:
            h.update(line)
            row = json.loads(line)
            key = row["skill"], row["group"], row["index"], row["variant"]
            require(key in expected, "duplicate or extraneous pair")
            expected.remove(key)
            by_skill[row["skill"]].append(row)
    require(not expected and h.hexdigest() == receipt["ledger"], "incomplete or altered ledger")
    actual = {k: summarize(k, v) for k, v in by_skill.items()}
    require(bd.digest(actual) == bd.digest(receipt["skills"]), "summary mismatch")
    return bd.digest(receipt)


def run(controls, out, workers):
    check()
    panel = layouts()
    jobs = [(skill, item, v) for skill in TOPICS for item in panel for v in range(PLAN["groups"]["variants"])]
    root = next_folder("training", "apprentice-followup", directory=out)
    root.mkdir()
    print(root, flush=True)
    digest = sha256()
    record = {k: [] for k in TOPICS}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(controls,)) as pool:
        with (root / "pairs.jsonl").open("xb") as f:
            for n, row in enumerate(pool.map(_job, jobs, chunksize=3), 1):
                raw = bd.raw(row)+b"\n"
                digest.update(raw)
                f.write(raw)
                record[row["skill"]].append(row)
                if n % 120 == 0:
                    print(n, "/", len(jobs), flush=True)
    report = dict(schema="apprentice.probes.v1", protocol=bd.digest(PLAN), panel=bd.digest(panel),
                  ledger=digest.hexdigest(), mirror_pairs=len(jobs), mismatches=0,
                  deployment=False, skills={k: summarize(k, v) for k, v in record.items()})
    ex.write(root / "report.json", report)
    print(bd.digest(report), flush=True)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controls", type=Path)
    parser.add_argument("--data-dir", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--verify", type=Path, help="Verify a saved run against the published report")
    options.add_argument("--validation", type=Path, help="Only revisit original no-fire cases, no new panel")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    if args.verify:
        for topic in TOPICS.values():
            ex.read_controls(args.controls, topic, PLAN["controls"])
        print(verify(args.verify))
    elif args.validation:
        check()
        print(json.dumps(validation_review(args.validation, args.controls), sort_keys=True))
    else:
        run(args.controls, args.data_dir, args.workers)
