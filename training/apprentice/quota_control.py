"""Do next-worker labels beat predicting the aggregate first? A local, grouped E02 check."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import mean

from tools import teacher_schedule
from tools.project_data import next_folder
from tools.sim_output import write_new_file
from training.worker_clone import model as prior
from . import metrics, quota, tree
from .dataset import encode, digest, fingerprint
from .split_check import audit


def key(point):
    return 1 + point.age_status // 100, point.villagers


def vector(point):
    return tuple(point.fixed()[k] for k in quota.ACTIONS)


def inputs(x):
    # Separate observable counts from the identically named action keys.
    return {(k + "_count" if k in quota.ACTIONS else k): v for k, v in x.items()}


def ordered_action(target, x, legal):
    """Follow a predicted allocation with feedback, without consulting a teacher."""
    state = quota.initial(x["age"], x["villagers"], {k: x[k + "_count"] for k in quota.ACTIONS})
    chosen = quota._balanced_action(state, dict(zip(quota.ACTIONS, target, strict=True)))
    if chosen not in legal:
        raise ValueError("unexpected quota menu")
    return chosen


def evaluate(points):
    """All plans in an (age, head count) cell are held out together."""
    if len(set(points)) != len(points):
        raise ValueError("quota points must be deduplicated")
    rows = [dict(r, x=inputs(r["x"])) for r in quota.rows(points)]
    keys = sorted(set(map(key, points)))
    if len(keys) < 2:
        raise ValueError("need two or more independent contexts")
    actions = {name: [] for name in ("tree", "prior")}
    teacher = []
    details = []
    for age, n in keys:
        unseen = quota.group_id(age, n)
        fit = [r for r in rows if r["group"] != unseen]
        valid = [r for r in rows if r["group"] == unseen]
        audit({"train": fit, "validation": valid, "final": []}, strict=True)
        # The prior's loader requires distinct rows. Keys separate alternatives only,
        # and use_plan=False removes every key from its regression design.
        members = sorted((p for p in points if key(p) != (age, n)), key=lambda p: (key(p), vector(p)))
        train = [prior.Label(prior.State(*key(p), f"alternative-{i}"), vector(p))
                 for i, p in enumerate(members)]
        count_fit = prior.fit(train, 0.25, use_plan=False)
        if count_fit.plans:
            raise ValueError("the prior must not have a plan feature")
        target = count_fit.predict(prior.State(age, n, "unknown"))
        direct = tree.fit(fit, max_depth=5, min_leaf=4)
        tree.check(direct)
        frozen = {"tree": direct, "prior": asdict(count_fit)}
        policies = {"tree": partial(tree.predict, direct), "prior": partial(ordered_action, target)}
        teacher.extend(valid)
        # Free-running allocations are generated before consulting the held-out targets.
        outcomes = {name: quota.rollout(age, n, lambda x, legal: policy(inputs(x), legal))
                    for name, policy in policies.items()}
        if tuple(outcomes["prior"][k] for k in quota.ACTIONS) != tuple(target):
            raise ValueError("prior execution failed to reproduce its predicted counts")
        held = [p for p in points if key(p) == (age, n)]
        results = {}
        for name, policy in policies.items():
            predictions = [policy(r["x"], r["legal"]) for r in valid]
            actions[name].extend(predictions)
            got = outcomes[name]
            moves = [sum(abs(got[k] - p.fixed()[k]) for k in quota.ACTIONS) // 2 for p in held]
            results[name] = dict(predictions=predictions, counts=got, transfers=moves,
                                 shift_fraction=mean(moves) / n, exact=mean(int(v == 0) for v in moves))
        details.append(dict(group=unseen, fit_groups=len(keys)-1, held_points=len(held),
                            models=frozen, results=results))
    scores = metrics.compare(teacher, actions["tree"], actions["prior"], seed=17, draws=2000)
    block = scores["all"]
    rollout = {k: {stat: mean(r["results"][k][stat] for r in details)
                   for stat in ("shift_fraction", "exact")} for k in actions}
    deltas = [r["results"]["tree"]["shift_fraction"] - r["results"]["prior"]["shift_fraction"]
              for r in details]
    precision = block["paired"]
    report = dict(schema="apprentice.quota-control.v1", topic="E02", points=len(points),
                  groups=len(keys), rows=len(rows), folds=len(details), rows_sha256=digest(rows),
                  independent_rollout=rollout, better=sum(d < 0 for d in deltas),
                  tied=sum(d == 0 for d in deltas), worse=sum(d > 0 for d in deltas),
                  teacher_prefix=dict(tree=precision["candidate_group_accuracy"],
                                      prior=precision["baseline_group_accuracy"]))
    return report, dict(rows=rows, folds=details, metrics=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    points = teacher_schedule.unique_fixed(teacher_schedule.read_locked())
    report, data = evaluate(points)
    root = next_folder("training", "quota", directory=args.data_dir)
    root.mkdir()
    files = dict(data, report=report, points=[asdict(p) for p in points])
    for name, obj in files.items():
        write_new_file(root / (name + ".json"), encode(obj))
    sources = fingerprint(["training/apprentice/quota_control.py", "training/apprentice/quota.py",
                           "training/apprentice/metrics.py", "training/apprentice/tree.py",
                           "training/worker_clone/model.py", "tools/teacher_schedule.py"])
    manifest = dict(protocol="apprentice.quota-control.v1", sources=sources,
                    artifacts={k: digest(v) for k, v in files.items()})
    write_new_file(root / "manifest.json", encode(manifest))
    print(root)
    print(encode(report), end="")


if __name__ == "__main__":
    main()
