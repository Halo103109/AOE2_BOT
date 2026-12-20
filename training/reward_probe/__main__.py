"""Append-only offline reward diagnostic and independent replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim import Rules
from training.sim_lab.__main__ import digest, encoded, environment, local_path, publish, read
from . import study

ROOT = Path(__file__).resolve().parents[2]
SOURCES = tuple("sim/"+name for name in (
    "__init__.py", "arena.py", "world.py", "scenario.py", "run.py", "map.py",
    "model.py", "rules.py", "combat.py", "economy.py", "reference.json")
) + tuple("training/sim_lab/"+name for name in (
    "__init__.py", "__main__.py", "learning.py", "environment.py")
) + tuple("training/reward_probe/"+name for name in (
    "__init__.py", "__main__.py", "study.py", "plan.json", "reward_probe.ipynb"))


def settings():
    plan = json.loads((ROOT/"training/reward_probe/plan.json").read_bytes())
    study.validate(plan)
    return plan


def manifest(folder, create):
    sources = {name: (ROOT/name).read_text(encoding="utf8").encode() for name in SOURCES}
    if create:
        folder.mkdir(parents=True, exist_ok=False)
        publish(folder/"environment.json", encoded(environment()))
        for name, raw in sources.items():
            publish(folder/"source"/name, raw)
    for name, raw in sources.items():
        if read(folder/"source"/name) != raw:
            raise ValueError("source differs from snapshot: "+name)
    hashes = {name: digest(raw) for name, raw in sources.items()}
    body = encoded(dict(files=hashes, environment=digest(read(folder/"environment.json"))))
    if create:
        publish(folder/"manifest.json", body)
    if read(folder/"manifest.json") != body:
        raise ValueError("manifest mismatch")
    return digest(encoded(hashes))


def checkpoint(plan, context, data, past):
    stage = len(past)
    if stage:
        population, details = study.advance(plan, data, past[-1]["population"], stage)
    else:
        population, details = study.start(plan)
    body = dict(round=stage, context=context, previous=past[-1]["sha256"] if stage else None,
                population=population, details=details)
    return dict(**body, sha256=digest(encoded(body)))


def history(folder, context, rounds):
    records = []
    for path in sorted(folder.glob("checkpoint-*.json")):
        index = len(records)
        if index > rounds or path.name != f"checkpoint-{index:03}.json":
            raise ValueError("incomplete checkpoint chain")
        raw = read(path)
        entry = json.loads(raw)
        checksum = entry.pop("sha256")
        if (entry["round"] != index or entry["context"] != context
                or entry["previous"] != (records[-1]["sha256"] if index else None)
                or digest(encoded(entry)) != checksum):
            raise ValueError("checkpoint mismatch")
        entry["sha256"] = checksum
        if raw != encoded(entry):
            raise ValueError("noncanonical checkpoint")
        records.append(entry)
    return records


def finish(folder, plan, context, data, records, write):
    frozen = study.selected(records[-1]["population"])
    policies = encoded(dict(selected=frozen, controls=study.CONTROLS))
    if write:
        publish(folder/"policies.json", policies)
    if read(folder/"policies.json") != policies:
        raise ValueError("champions differ from the final checkpoint")
    search = study.audit_search(plan, data, frozen)
    evaluation = study.evaluate(plan, frozen)
    metrics, seeds = study.summarize(plan, evaluation)
    artifacts = {"blind.json": encoded(evaluation), "seed_metrics.json": encoded(seeds)}
    receipt = dict(schema="reward-probe.result.v1", purpose=plan["purpose"], context=context,
                   plan=digest(encoded(plan)), rounds=plan["evolution"]["rounds"],
                   seeds=plan["seeds"], weights=plan["gold_weights"], search=search, metrics=metrics,
                   policies=digest(policies), exports={k: digest(v) for k, v in artifacts.items()},
                   train_cases=len(study.layouts(plan, "train")), train_traces=len(data),
                   candidate_queries_per_seed=plan["evolution"]["rounds"]*plan["evolution"]["population"],
                   blind_cases=len(study.layouts(plan, "blind")), blind_traces=len(evaluation["data"]),
                   checkpoints=[r["sha256"] for r in records], native_trials=0,
                   calibrated=False, publishable_policy=False)
    artifacts["receipt.json"] = encoded(receipt)
    for name, body in artifacts.items():
        if write:
            publish(folder/name, body)
        if read(folder/name) != body:
            raise ValueError("diagnostic export differs from replay: "+name)


def operate(action, name, until=None):
    folder = local_path(name)
    writing = action in ("start", "resume")
    if not writing and (action not in ("status", "verify") or until is not None):
        raise ValueError("expected start, resume, status or verify")
    if action == "status" and not folder.exists():
        return dict(phase="new")
    plan = settings()
    last = plan["evolution"]["rounds"]
    if until is None:
        until = 1 if action == "start" else last
    if type(until) is not int or not 0 <= until <= last:
        raise ValueError("invalid round")
    source = manifest(folder, action == "start")
    data_path = folder/"train.json"
    if action == "start" or (action == "resume" and not data_path.exists()):
        publish(data_path, encoded(study.training_data(plan)))
    raw = read(data_path)
    data = json.loads(raw)
    context = dict(source=source, train=digest(raw), rules=Rules.load().fingerprint)
    records = history(folder, context, last)
    if not records and not writing:
        raise ValueError("no complete checkpoint")
    if len(records) <= last and any((folder/n).exists() for n in
                                    ("policies.json", "blind.json", "receipt.json", "seed_metrics.json")):
        raise ValueError("evaluation present before the final checkpoint")
    if action == "verify":
        if encoded(study.training_data(plan)) != raw:
            raise ValueError("training rollout mismatch")
        rebuilt = []
        for saved in records:
            entry = checkpoint(plan, context, data, rebuilt)
            if encoded(entry) != encoded(saved):
                raise ValueError("uninterrupted replay differed at round "+str(entry["round"]))
            rebuilt.append(entry)
    if writing:
        if until < len(records)-1:
            raise ValueError("refusing to rewind an experiment")
        while len(records) <= until:
            entry = checkpoint(plan, context, data, records)
            publish(folder/f"checkpoint-{len(records):03}.json", encoded(entry))
            records.append(entry)
    stage = len(records)-1
    result = dict(round=stage, total=last, phase="checkpoint", sha256=records[-1]["sha256"],
                  replay_equal=True if action == "verify" else None, training=context["train"])
    receipt = folder/"receipt.json"
    if stage == last:
        if action == "verify" or (writing and not receipt.exists()):
            finish(folder, plan, context, data, records, writing)
        if receipt.exists():
            report = json.loads(read(receipt))
            exports = {f: digest(read(folder/f)) for f in ("blind.json", "seed_metrics.json")}
            if (report["context"] != context or report["checkpoints"] != [r["sha256"] for r in records]
                    or report["policies"] != digest(read(folder/"policies.json")) or report["exports"] != exports):
                raise ValueError("result fingerprint mismatch")
            result.update(phase="diagnostic_complete", receipt=digest(read(receipt)),
                          policies=report["policies"], blind=exports["blind.json"])
    if manifest(folder, False) != source:
        raise ValueError("source changed during the run")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("start", "resume", "status", "verify"))
    cli.add_argument("name")
    cli.add_argument("--until", type=int)
    args = cli.parse_args()
    try:
        print(json.dumps(operate(args.action, args.name, args.until), indent=2))
    except (TypeError, ValueError, OSError, KeyError, IndexError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
