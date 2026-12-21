"""Run the validation decision, or compare the precommitted winner once on the final set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.tactical_clone import frozen_policy as fp, paired_metrics
from . import corpus, protocol as pr, selection as sel, shards
from .protocol import require

LOCK = pr.PLAN.with_name("selection-v1.json")


def public_record(receipt):
    fields = ("plan", "fit", "validation", "roots", "candidates", "selected", "policy", "ranking")
    return dict(schema="aoes.knight-search.lock.v1", selection=sel.digest(receipt),
                **{k: receipt[k] for k in fields})


def unlock(receipt, winners, pin):
    """Freeze a single complete candidate. No caller-specified prior, seed or model."""
    require(sel.digest(public_record(receipt)) == sel.digest(pin)
            and pin["plan"] == pr.PLAN_HASH and pin["fit"] == sel.device()["train"]["result"],
            "selection not committed")
    require(pin["candidates"] == sel.digest(winners), "training pool differs")
    name = receipt["selected"]
    ranked = receipt["ranking"]
    scores = {r["id"]: r["score"] for r in ranked}
    require(len(ranked) == len(winners) and sel.rank(winners, scores) == [r["id"] for r in ranked]
            and ranked[0]["id"] == name and pin["policy"] == sel.digest(sel.configure(winners[name])),
            "winner or ranking differs")
    for r in ranked:
        item = winners[r["id"]]
        require(r["candidate"] == sel.digest(item) and r["l1"] == sum(map(abs, item["genes"])),
                "candidate differs")
    return {name: winners[name]}


def check_outcome(reports, stage):
    """Test the six-decimal paired estimates, including all failed criteria."""
    p = pr.plan()
    require(stage in ("validation", "final", "stress"), "unexpected comparison")
    stress = stage == "stress"
    required = p["stress_controls"] if stress else p["frozen"]
    require(set(reports) == set(required), "incomplete controls")
    limits = p["guardrails"]
    phase = "final" if stress else stage
    variants = p["rows_per_family"] * len(p["guards"]) * len(p["forts"])
    cases = p["groups"][phase] * variants * len(p["riders"])
    tests = {}
    for name in required:
        report = reports[name]
        counts = report["counts"]
        require(counts["layouts"] == p["groups"][phase] and counts["cases"] == cases
                and counts["variants"] == variants
                and set(counts["mirror_mismatches"]) == {"candidate", "baseline"},
                "incomplete panel")
        for side, count in counts["mirror_mismatches"].items():
            tests[f"{name}.{side}.mirror"] = count <= limits["max_mirror_mismatches"]
        utility = report["overall"]["metrics"]["utility"]
        if stress:
            tests[name + ".utility"] = utility["delta"] >= p["stress_min_utility_delta"]
        elif name in p["required_comparisons"]:
            bound = p["min_utility_difference_exclusive"]
            tests[name + ".utility"] = utility["delta"] > bound
            if stage == "final":
                tests[name + ".ci95_low"] = utility["ci95"][0] > bound
    if not stress:
        base = reports[limits["reference"]]["overall"]["metrics"]
        tests["worker_kills"] = base["worker_kills"]["delta"] >= limits["min_worker_kill_delta"]
        for k in ("never_fired", "tc_received", "spear_damage"):
            tests[k] = base[k]["delta"] <= limits["max_" + k + "_delta"]
    return dict(tests=tests, failed=[k for k, ok in tests.items() if not ok], passed=all(tests.values()))


def compare(rows, selected, stage):
    p = pr.plan()
    baseline = p["stress_controls"] if stage == "stress" else p["frozen"]
    require({r["policy"] for r in rows} == {selected, *baseline}, "unexpected policy")
    match = {name: paired_metrics.compare(rows, selected, name, seed=p["bootstrap"]["seed"],
                                          draws=p["bootstrap"]["draws"]) for name in baseline}
    return dict(comparisons=match, gate=check_outcome(match, stage))


def phase(root, out, warm, results, split, workers=1):
    require(split in ("validation", "final"), "invalid phase")
    pr.verify_engine()
    winners = sel.contenders(results)
    bundle = fp.load(warm)
    if split == "validation":
        inventory = corpus.prepare(root, split, workers)
        receipt, rows = sel.select(root, out, bundle, winners)
        refs = receipt["groups"]
    else:
        receipt = shards.load(out, "validation", "selection", study=pr.PLAN_HASH)
        chosen = unlock(receipt, winners, json.loads(LOCK.read_bytes()))
        validation = shards.load(out, "validation", "comparison", study=sel.digest(receipt))
        require(validation["selected"] == receipt["selected"]
                and validation["inventory"] == receipt["validation"]
                and validation["groups"] == receipt["groups"], "validation comparison missing")
        lock = pr.plan()["layouts_sha256"]
        inventory = corpus.prepare(root, split, workers, final_lock=lock)
        refs, rows = sel.score_split(root, out, bundle, chosen, split, sel.digest(receipt), lock=lock)
    key, name = sel.digest(receipt), receipt["selected"]
    report = dict(schema="knight.comparison.v1", split=split, selection=key, selected=name,
                  inventory=sel.digest(inventory), groups=refs, roots=inventory["count"],
                  direct=inventory["direct"], **compare(rows, name, split))
    shards.save(out, split, "comparison", report, study=key)
    return report


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="offline case storage")
    parser.add_argument("--out", type=Path, required=True, help="assessment storage")
    parser.add_argument("--warm", type=Path, required=True, help="frozen tactical clone")
    parser.add_argument("--results", type=Path, required=True, help="replayed training results")
    parser.add_argument("--workers", type=int, default=1)
    return parser


def main():
    parser = arguments()
    parser.add_argument("--split", choices=("validation", "final"), required=True)
    args = parser.parse_args()
    report = phase(**vars(args))
    print(report["split"], report["selected"], report["selection"], sel.digest(report))
    for name, pair in report["comparisons"].items():
        print(name, pair["overall"]["metrics"]["utility"])
    print("failed", report["gate"]["failed"])


if __name__ == "__main__":
    main()
