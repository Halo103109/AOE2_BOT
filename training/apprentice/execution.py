"""Freeze controls on training data and run blinded military policies on matched layouts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from tools.project_data import next_folder
from . import (baselines, batch_data as bd, battle, battle_set, compact, compiled,
               dataset, doctrine, tree)


def load(name):
    return json.loads((bd.HERE / "experiments" / (name + ".json")).read_bytes())


PLAN = load("apprentice-execution-v1")
GPU = load("apprentice-gpu-v1")
BATTLE = load("apprentice-battle-v2")
CAMP = load("apprentice-economy-v1")["camp"]
RULE_SOURCE = ("battle", "doctrine", "intents", "local_view", "cavalry", "siege", "naval")


def check_source():
    bd.require(bd.digest(GPU) == PLAN["receipt"], "verification record changed")
    bd.require(dataset.check(bd.HERE)["package_commit"] == PLAN["simulator"], "simulator changed")
    bd.require(dataset.fingerprint(battle_set.SOURCES) == BATTLE["sources"], "battle generator changed")
    bd.require(dataset.fingerprint(CAMP["source_sha256"]) == CAMP["source_sha256"], "camp generator changed")


def write(p, obj):
    with p.open("xb") as f:
        f.write(bd.raw(obj))


def get_rows(root, topic, split):
    """Open only the requested immutable panel."""
    bd.require(split in ("train", "validation", "final") and topic in GPU["selected"], "bad panel")
    spec = BATTLE if topic in battle.TOPICS else CAMP
    f = root / (split + ".json")
    dataset._plain(f)
    raw = f.read_bytes()
    bd.require(sha256(raw).hexdigest() == spec["splits"][split]["sha256"], "panel digest mismatch")
    return [r for r in json.loads(raw) if r["topic"] == topic]


def fit_one(args):
    camp, military, freeze, topic = args
    key = GPU["selected"][topic]
    net = json.loads((freeze / "models" / (key + ".json")).read_bytes())
    bd.require(bd.digest(net) == GPU["verified"][key]["model"] and net["topic"] == topic,
               "unverified student")
    train = get_rows(military if topic in battle.TOPICS else camp, topic, "train")
    cfg = PLAN["tree"]
    original = tree.fit(train, max_depth=cfg["max_depth"], min_leaf=cfg["min_leaf"])
    table = compact.compile_tree(original, max_nodes=cfg["max_nodes"])
    mask = baselines.fit(train)
    return dict(topic=topic, student=net, tree=table, full_tree=original, mask=mask)


def bind(spec):
    topic, net = spec["topic"], spec["student"]
    frozen = compiled.compile_model(net)
    known = frozenset(net["actions"])

    def neural(topic, x, legal):
        options = [a for a in legal if a in known]
        bd.require(options, "no trained option")
        return frozen.predict(bd.transformed(net, x, legal), options)

    def table(topic, x, legal):
        result = compact.predict(spec["tree"], x, legal)
        bd.require(tree.predict(spec["full_tree"], x, legal) == result, "integer tree changed decision")
        return result

    policies = dict(student=neural, tree=table,
                    mask=lambda t, x, legal: baselines.predict(spec["mask"], legal, mask_only=True))
    if topic in battle.TOPICS:
        policies.update(rule=battle.blind, guard=lambda *a: "guard")
    else:
        policies.update(rule=lambda *a: "none", immediate=lambda *a: "immediate", delayed=lambda *a: "delayed")
    return policies


def controls(camp, military, freeze, out, workers):
    check_source()
    bd.require(json.loads((freeze / "receipt.json").read_bytes()) == GPU, "wrong local weights")
    folder = next_folder("training", "apprentice-controls", directory=out)
    folder.mkdir()
    print(folder, flush=True)
    meta = dict(schema=PLAN["schema"], plan=bd.digest(PLAN), models={})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(camp, military, freeze, name) for name in bd.plan()["topics"]]
        for spec in pool.map(fit_one, jobs):
            name = spec["topic"]
            bind(spec)
            write(folder / (name + ".json"), spec)
            meta["models"][name] = bd.digest(spec)
            print(name, len(spec["tree"]["nodes"]), meta["models"][name], flush=True)
    write(folder / "receipt.json", meta)
    print("controls", bd.digest(meta), flush=True)
    return folder


def read_controls(folder, topic, locked=None):
    meta = json.loads((folder / "receipt.json").read_bytes())
    bd.require(meta["plan"] == bd.digest(PLAN) and (locked is None or bd.digest(meta) == locked),
               "control fingerprint mismatch")
    spec = json.loads((folder / (topic+".json")).read_bytes())
    name = GPU["selected"][topic]
    bd.require(spec["topic"] == topic and bd.digest(spec) == meta["models"][topic] and
               bd.digest(spec["student"]) == GPU["verified"][name]["model"], "control mismatch")
    return spec


def disabled(*args, **kwargs):
    raise AssertionError("teacher must be disconnected")


def _worker(folder, locked):
    global SPECS, POLICIES, TEACHER
    SPECS = {t: read_controls(folder, t, locked) for t in battle.TOPICS}
    POLICIES = {t: bind(spec) for t, spec in SPECS.items()}
    TEACHER = doctrine.advise
    doctrine.advise = disabled


def _episodes(job):
    """Students and controls run first. The reference has a separate, freshly reset world."""
    group, topic, variant = job
    results = []
    for policy in PLAN["comparison"]:
        teacher = policy == "demonstrator"
        choose = TEACHER if teacher else POLICIES[topic][policy]
        for mirror in (False, True):
            trace = [] if policy == "student" else None
            _, report = battle.play(topic, group["index"], variant, choose, mirror=mirror,
                                    group=group["group"], trace=trace)
            row = dict(topic=topic, group=group["group"], index=group["index"], variant=variant,
                       mirror=mirror, policy=policy, split=group["split"],
                       teacher_disconnected=not teacher, report=report)
            if trace is not None:
                row["trace"] = trace
            results.append(row)
    return results


def policies_hashes(spec):
    source = {k: v for k, v in BATTLE["sources"].items() if Path(k).stem in RULE_SOURCE}
    return {k: bd.digest(dict(policy=k, topic=spec["topic"], source=source,
                              control=bd.digest(spec[k]) if k in spec else k))
            for k in PLAN["comparison"]}


def play(folder, locked, split, out, workers):
    check_source()
    bd.require(split in PLAN["split_order"], "wrong execution split")
    groups = [g for g in battle_set.design("study") if g["split"] == split]
    target = next_folder("training", "apprentice-" + split, directory=out)
    target.mkdir()
    print(target, flush=True)
    jobs = [(g, t, v) for g in groups for t in battle.TOPICS for v in range(4)]
    digests = {t: policies_hashes(read_controls(folder, t, locked)) for t in battle.TOPICS}
    ledger = sha256()
    count = 0
    with (target / "military.jsonl").open("xb") as f:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker, initargs=(folder, locked)) as pool:
            for n, results in enumerate(pool.map(_episodes, jobs, chunksize=2), 1):
                for row in results:
                    row["model_sha256"] = digests[row["topic"]][row["policy"]]
                    raw = bd.raw(row)+b"\n"
                    ledger.update(raw)
                    f.write(raw)
                    count += 1
                if n % 60 == 0:
                    print(f"{split} {n}/{len(jobs)} jobs, {count} episodes", flush=True)
    bd.require(count == len(jobs) * 2 * len(PLAN["comparison"]), "incomplete comparison")
    write(target / "receipt.json", dict(plan=bd.digest(PLAN), split=split, controls=locked,
                                        groups=groups, digests=digests, count=count, ledger=ledger.hexdigest()))
    print(ledger.hexdigest(), flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--data-dir", type=Path)
    sub = parser.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("controls")
    for k in ("camp", "military", "freeze"):
        c.add_argument(k, type=Path)
    p = sub.add_parser("play")
    p.add_argument("controls", type=Path)
    p.add_argument("locked")
    p.add_argument("split", choices=PLAN["split_order"])
    args = parser.parse_args()
    if args.mode == "controls":
        controls(args.camp, args.military, args.freeze, args.data_dir, args.workers)
    else:
        play(args.controls, args.locked, args.split, args.data_dir, args.workers)


if __name__ == "__main__":
    main()
