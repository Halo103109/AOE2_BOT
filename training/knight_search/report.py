"""Verify complete per-family archives and emit only aggregate diagnostic metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import assess, protocol as pr, selection as sel, shards
from .protocol import require

PUBLIC = pr.PLAN.with_name("report-v1.json")


def summarize(report, stage):
    """Reapply all registered tests. Passing a diagnostic never authorizes deployment."""
    outcome = assess.check_outcome(report["comparisons"], stage)
    require(outcome == report["gate"], "decision differs")
    controls = {}
    for name, record in report["comparisons"].items():
        require(record["candidate"] == report["selected"] and record["baseline"] == name,
                "wrong paired comparison")
        metrics = record["overall"]["metrics"]
        controls[name] = dict(
            utility=metrics["utility"],
            baseline={k: v["baseline"] for k, v in metrics.items() if k != "utility"},
            delta={k: v["delta"] for k, v in metrics.items() if k != "utility"},
            mirrors=record["counts"]["mirror_mismatches"],
        )
    reference = report["comparisons"][pr.plan()["guardrails"]["reference"]]
    return dict(sha256=sel.digest(report), groups=len(report["groups"]),
                candidate={k: v["candidate"] for k, v in reference["overall"]["metrics"].items()},
                controls=controls, failed=outcome["failed"], passed=outcome["passed"])


def aggregate(out, results):
    """Read sealed results only, never rerank on the final set or generate new runs."""
    cfg = pr.plan()
    receipt = shards.load(out, "validation", "selection", study=pr.PLAN_HASH)
    key = sel.digest(receipt)
    winners = sel.contenders(results)
    chosen = assess.unlock(receipt, winners, json.loads(assess.LOCK.read_bytes()))
    name, = chosen
    summary = dict(schema="aoes.knight-search.report.v1", plan=pr.PLAN_HASH, selection=key,
                   selected=name, training=receipt["fit"], release=False, calibrated=False,
                   real_game_trials=0, phases={})
    for label, split, idx in [("validation", "validation", None), ("final", "final", None),
                              *((f"stress-{i}", "final", i) for i in range(len(cfg["stress"])))]:
        part = "comparison" if idx is None else label
        report = shards.load(out, split, part, study=key)
        require(report["selection"] == key and report["selected"] == name, "selection drift")
        if split == "validation":
            require(report["groups"] == receipt["groups"], "wrong validation archive")
            study = sel.digest({k: receipt[k] for k in
                                ("schema", "plan", "fit", "validation", "candidates")})
        elif idx is None:
            study = key
        else:
            require(report["config"] == cfg["stress"][idx], "stress config differs")
            study = sel.digest(dict(selection=key, stress=report["config"]))
        stage = split if idx is None else "stress"
        counts = checks = 0
        groups = pr.groups(split, final_lock=cfg["layouts_sha256"])
        require(len(groups) == len(report["groups"]), "missing groups")
        names = list(winners if split == "validation" else chosen)
        names.extend(cfg["frozen"] if idx is None else cfg["stress_controls"])
        for group in groups:
            family = group["family"]
            source = "scores-" + family if idx is None else f"{label}-{family}"
            ref = family if idx is None else source
            shard = shards.load(out, split, source, study=study)
            require(sel.digest(shard) == report["groups"][ref], "changed family")
            sel.verify_rows(shard, group, names)
            counts += len(shard["rows"])
            checks += len(shard.get("checks", ()))
        record = summarize(report, stage)
        if idx is None:
            require(counts == report["roots"] * len(names), "wrong panel size")
            record.update(roots=report["roots"], paths=counts, direct_replays=checks,
                          inventory=report["inventory"], branch_checks=report["direct"])
        else:
            require(counts == report["episodes"], "wrong episode count")
            record.update(config=report["config"], episodes=counts)
        summary["phases"][label] = record
    summary["failed"] = [f"{k}.{failure}" for k, v in summary["phases"].items()
                         for failure in v["failed"]]
    summary["eligible_for_calibration"] = not summary["failed"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = aggregate(args.out, args.results)
    if args.check:
        require(sel.digest(json.loads(PUBLIC.read_bytes())) == sel.digest(payload),
                "different public report")
    else:
        with PUBLIC.open("x", encoding="utf8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    print(payload["selected"], sel.digest(payload), payload["failed"])


if __name__ == "__main__":
    main()
