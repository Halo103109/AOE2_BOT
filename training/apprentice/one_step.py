"""Precommit one-step choices, then open independent economic outcomes and labels."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from tools.project_data import next_folder
from . import batch_data as bd, camp_pair, camp_score, dataset, execution as ex, metrics, novelty


def _choices(args):
    folder, locked, camp, military, topic, split, dest = args
    spec = ex.read_controls(folder, topic, locked)
    root = military if topic in ex.battle.TOPICS else camp
    rows = ex.get_rows(root, topic, split)
    by_policy = {}
    for key, fn in ex.bind(spec).items():
        picks = [fn(topic, r["x"].copy(), r["legal"].copy()) for r in rows]
        bd.require(all(a in r["legal"] for a, r in zip(picks, rows, strict=True)), "invalid decision")
        by_policy[key] = picks
    result = dict(topic=topic, split=split, locked=locked, choices=by_policy,
                  inputs=bd.digest([{k: v for k, v in r.items() if k != "label"} for r in rows]))
    ex.write(dest / (topic + ".json"), result)
    return topic, bd.digest(result)


def _economic_evidence(camp, rows, split, topic):
    plan = json.loads((camp / "plan.json").read_bytes())
    bd.require(dataset.digest(plan) == ex.CAMP["run"], "wrong economic generator or layouts")
    items = []
    for i, group in enumerate(plan["groups"]):
        if group["split"] != split:
            continue
        entries = dataset._read(camp / "groups" / f"{i:05}.json", i, group, ex.CAMP["run"])
        items.extend(e for e in entries if e["row"] is not None and e["row"]["topic"] == topic)
    bd.require([e["row"] for e in items] == rows, "economic labels out of order")
    return items


def _economy(camp, rows, split, topic, choices):
    items = _economic_evidence(camp, rows, split, topic)
    choices = dict(choices, demonstrator=[r["label"] for r in rows])
    bd.require(set(choices) == set(ex.PLAN["camps"]), "missing control")
    comparisons = {}
    for name in choices:
        if name != "student":
            comparisons[name] = camp_pair.compare(
                items, choices["student"], choices[name], seed=ex.PLAN["seed"], draws=ex.PLAN["draws"])
    mistakes = []
    for item, pick in zip(items, choices["student"], strict=True):
        entry = item["evidence"]["original"]
        arms = entry["arms"]
        score = arms[pick]["score"]
        regret = max(v["score"] for v in arms.values()) - score
        if regret > 0:
            mistakes.append(dict(group=item["row"]["group"], index=entry["i"], resource=entry["resource"],
                                 chose=pick, net=score, best_gap=regret, label=item["row"]["label"]))
    kept = {}
    for m in sorted(mistakes, key=lambda m: (-m["best_gap"], m["group"], m["index"], m["resource"])):
        kept.setdefault(m["group"], m)
    preferred = all(comparisons[k]["equal_value"]["gain_vs_none"]["lo"] > 0
                    for k in ("rule", "immediate", "delayed"))
    return dict(student=camp_score.summarize(items, choices["student"]), paired=comparisons,
                worst=list(kept.values())[:3], retains_net_gain=preferred)


def _score(args):
    folder, locked, camp, military, topic, split, dest, expected = args
    root = military if topic in ex.battle.TOPICS else camp
    data = json.loads((dest / (topic + ".json")).read_bytes())
    bd.require(bd.digest(data) == expected and data["locked"] == locked, "choices were changed")
    rows = ex.get_rows(root, topic, split)
    train = ex.get_rows(root, topic, "train")
    preds = data["choices"]
    settings = dict(seed=ex.PLAN["seed"], draws=ex.PLAN["draws"])
    out = dict(topic=topic, split=split, decisions=len(rows), commitment=expected,
               novel=novelty.compare(train, rows, preds["student"], preds["mask"]),
               tree_nodes=len(ex.read_controls(folder, topic, locked)["tree"]["nodes"]))
    for name in ("mask", "tree"):
        report = metrics.compare(rows, preds["student"], preds[name], **settings)
        out[name] = report["all"]
    if topic not in ex.battle.TOPICS:
        out["economy"] = _economy(camp, rows, split, topic, preds)
    return topic, out


def assess(folder, locked, camp, military, split, out, workers):
    ex.check_source()
    bd.require(split in ex.PLAN["split_order"], "wrong split")
    dest = next_folder("training", "apprentice-choices-" + split, directory=out)
    dest.mkdir()
    print(dest, flush=True)
    jobs = [(folder, locked, camp, military, topic, split, dest) for topic in bd.plan()["topics"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        sealed = dict(pool.map(_choices, jobs))
        ex.write(dest / "commitments.json", sealed)
        print("committed", bd.digest(sealed), flush=True)
        reports = dict(pool.map(_score, [(*job, sealed[job[4]]) for job in jobs]))
    ex.write(dest / "report.json", reports)
    print(bd.digest(reports), flush=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("locked")
    parser.add_argument("camp", type=Path)
    parser.add_argument("military", type=Path)
    parser.add_argument("split", choices=ex.PLAN["split_order"])
    args = parser.parse_args()
    assess(args.controls, args.locked, args.camp, args.military, args.split, args.data_dir, args.workers)
