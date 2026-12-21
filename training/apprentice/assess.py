"""Assess paired military execution, gating research from validation only."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from tools.project_data import next_folder
from . import (batch_data as bd, battle, battle_set, evidence, execution as ex, failures,
               order_stats, paired, reexecute, reflection, shift, weakness)

PLAN = ex.PLAN


def load_ledger(folder, controls, locked):
    receipt = json.loads((folder / "receipt.json").read_bytes())
    split = receipt["split"]
    expected = [g for g in battle_set.design("study") if g["split"] == split]
    ids = {t: ex.policies_hashes(ex.read_controls(controls, t, locked)) for t in battle.TOPICS}
    bd.require(split in PLAN["split_order"] and receipt["plan"] == bd.digest(PLAN)
               and receipt["groups"] == expected and receipt["controls"] == locked
               and receipt["digests"] == ids, "incompatible study or models")
    ledger = folder / "military.jsonl"
    by_key = {}
    check = sha256()
    with ledger.open("rb") as f:
        for line in f:
            check.update(line)
            r = json.loads(line)
            key = (r["topic"], r["group"], r["index"], r["variant"], r["policy"], r["mirror"])
            expected_fields = evidence.RECORD_KEYS | ({"trace"} if r["policy"] == "student" else set())
            bd.require(set(r) == expected_fields and r["topic"] in ids and r["policy"] in PLAN["comparison"]
                       and type(r["index"]) is int and type(r["variant"]) is int
                       and key not in by_key and r["split"] == split and type(r["mirror"]) is bool and
                       r["model_sha256"] == ids[r["topic"]][r["policy"]] and
                       r["teacher_disconnected"] is (r["policy"] != "demonstrator"), "wrong run")
            by_key[key] = r
    expected_keys = {(t, g["group"], g["index"], v, p, m) for t in battle.TOPICS for g in expected
                     for v in range(4) for p in PLAN["comparison"] for m in (False, True)}
    bd.require(by_key.keys() == expected_keys and len(by_key) == receipt["count"]
               and check.hexdigest() == receipt["ledger"], "incomplete ledger")
    return receipt, by_key


def _configure(controls, locked):
    global PREDICT
    PREDICT = {t: ex.bind(ex.read_controls(controls, t, locked))["student"] for t in battle.TOPICS}
    ex.doctrine.advise = ex.disabled


def _replay(record):
    topic = record["topic"]
    bd.require(record["policy"] == "student", "only check students against frozen models")
    for row, (_, action, _) in zip(record["trace"], record["report"]["decisions"], strict=True):
        bd.require(PREDICT[topic](topic, row["x"], row["legal"]) == action, "student decision mismatch")
    return reexecute.verify(record["topic"], record["index"], record["variant"], record["report"],
                            mirror=record["mirror"], group=record["group"], trace=record["trace"])


def _scope(topic, skill, index):
    return topic != "naval" or skill == ("N02", "N03", "N04")[index % 3]


def _weakness(skill, receipt, data):
    bd.require(receipt["split"] == "validation", "only validation can nominate weaknesses")
    topic, primary, direction, gap = PLAN["skills"][skill]
    guards = PLAN["guards"][topic]
    bd.require(guards[primary] == direction, "metric direction changed")
    ids = receipt["digests"][topic]
    known = {k: ids[k] for k in ("rule", "student")}
    group_list = [g for g in receipt["groups"] if _scope(topic, skill, g["index"])]
    layouts = {g["group"]: dict(index=g["index"], sha256=g["shapes"][battle.TOPICS.index(topic)])
               for g in group_list}
    records = [{k: v for k, v in rec.items() if k != "trace"} for rec in data.values()
               if rec["topic"] == topic and rec["group"] in layouts and rec["policy"] in known]
    rows = evidence.rows(records, topic=topic, metrics=guards, executor_sha=known, layouts=layouts)
    players = {k: dict(id=topic+"-"+k, digest=ids[k]) for k in known}
    players["teacher"] = dict(id=topic+"-demonstrator", digest=ids["demonstrator"])
    declaration = dict(
        skill=skill, target=primary, subject="student", executors=players,
        controls=dict(rule=dict(players["rule"], kind="baseline")),
        scope=dict(environment=PLAN["environment"], split="validation", primary_metric=primary,
                   metrics=guards, reference_controls=["rule"], expected_layouts=sorted(layouts),
                   panel_digest=bd.digest(layouts)),
        thresholds=dict(PLAN["thresholds"], min_weakness_gap=gap, min_improvement=gap,
                        max_safety_degradation={m: 0 for m in guards if m != primary}))
    return weakness.assess_skill(declaration, rows)


def _outcome(record):
    rep = record["report"]
    stats = order_stats.summarize(rep["decisions"])
    bd.require(stats["issued_orders"] == rep["issued"] and
               ex.dataset.digest(rep["decisions"]) == rep["commands_sha256"], "inconsistent commands")
    return {**rep["outcome"], **stats}


def _paired(topic, data, groups):
    entries = {k: [] for k in PLAN["comparison"]}
    ids = []
    for g in groups:
        for variant in range(4):
            for mirror in (False, True):
                ids.append(g["group"])
                for policy in entries:
                    rec = data[topic, g["group"], g["index"], variant, policy, mirror]
                    entries[policy].append(_outcome(rec))
    return {k: paired.compare(ids, entries["student"], alt, seed=PLAN["seed"], draws=PLAN["draws"])
            for k, alt in entries.items() if k != "student"}


def _student(topic, receipt, data, training):
    traces, cases = [], []
    reflected = Counter()
    first = None
    for group in receipt["groups"]:
        for variant in range(4):
            key = topic, group["group"], group["index"], variant, "student"
            a, b = (data[(*key, m)] for m in (False, True))
            comp = reflection.compare(a["trace"], b["trace"], a["report"], b["report"])
            if not comp["equal"]:
                reflected[comp["kind"]] += 1
                if first is None:
                    first = dict(index=group["index"], variant=variant, **comp)
            traces.extend(a["trace"])
            case = dict(group=group["group"], index=group["index"], variant=variant,
                        outcome=a["report"]["outcome"], commands_sha256=a["report"]["commands_sha256"])
            cases.append(case)
    distribution = shift.compare(ex.get_rows(training, topic, "train"), traces)
    return dict(episodes=2*len(cases), mirrors=len(cases), mismatches=dict(reflected), first=first,
                failures=failures.select(topic, cases), distribution=distribution)


def evaluate(folder, controls, locked, training, out, workers):
    ex.check_source()
    receipt, data = load_ledger(folder, controls, locked)
    split = receipt["split"]
    dest = next_folder("training", "apprentice-audit-" + split, directory=out)
    dest.mkdir()
    print(dest, flush=True)
    students = [r for r in data.values() if r["policy"] == "student"]
    with ProcessPoolExecutor(max_workers=workers, initializer=_configure,
                             initargs=(controls, locked)) as pool:
        jobs = pool.map(_replay, students, chunksize=6)
        for n, ok in enumerate(jobs, 1):
            bd.require(ok is True, "failed to execute recorded actions")
            if n % 360 == 0:
                print("checked", n, flush=True)
    report = dict(split=split, ledger=receipt["ledger"], commands_replayed=len(students),
                  controls=locked, topics={}, plan=receipt["plan"])
    for t in battle.TOPICS:
        st = _student(t, receipt, data, training)
        st["paired"] = _paired(t, data, receipt["groups"])
        if t == "naval":
            st["families"] = {s: _paired(t, data, [g for g in receipt["groups"]
                                                  if _scope(t, s, g["index"])])["rule"]
                              for s in ("N02", "N03", "N04")}
        report["topics"][t] = st
        print(t, st["mismatches"], flush=True)
    if any(t["mismatches"] for t in report["topics"].values()):
        ex.write(dest / "mirror-errors.json", report)
        raise ValueError("mirror disagreement, no valid report")
    if split == "validation":
        assessed = [_weakness(skill, receipt, data) for skill in PLAN["skills"]]
        report["gate"] = {r["skill"]: r for r in assessed}
        print("weaknesses", {r["skill"]: r["verdict"] for r in assessed}, flush=True)
        ex.write(dest / "freeze.json", weakness.build_freeze_plan(assessed))
    ex.write(dest / "report.json", report)
    print(bd.digest(report), flush=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("locked")
    parser.add_argument("training", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    evaluate(args.folder, args.controls, args.locked, args.training, args.data_dir, args.workers)
