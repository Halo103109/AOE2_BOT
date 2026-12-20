"""Generate forked combat data in restartable family shards without policy feedback."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from time import perf_counter

from sim import Rules
from training.tactical_clone import battle, frozen_policy as fp, search_rollout
from training.tactical_clone.archive import encoded, stamp
from . import protocol as pr, shards, tree
from .protocol import require


def direct(spec, choose, blocks):
    """Independent rollout path, selecting a new intent only at registered boundaries."""
    current = None
    remaining = iter(blocks)
    steps = 0

    def select(x):
        nonlocal steps, current
        if not steps:
            current = choose(x)
            steps = next(remaining)
        steps -= 1
        return current

    return search_rollout.play(
        fp.study(), Rules.load(), battle.Layout(*spec["row"]), spec["riders"], spec["condition"],
        spec["reverse"], select, horizon_s=sum(blocks) * pr.plan()["decision_s"])


def verify_branch(spec, branches, leaf):
    """Compare one complete macro path against the original controller implementation."""
    prefix = iter((leaf // 9, leaf // 3 % 3, leaf % 3))
    node = 0

    def choose(x):
        nonlocal node
        require(x == branches["nodes"][node], "node observation does not match direct run")
        action = next(prefix)
        node = 3 * node + 1 + action
        return fp.ACTIONS[action]

    reference = direct(spec, choose, pr.plan()["blocks"])
    require(reference["metrics"] == branches["leaves"][leaf], "branch differs from direct run")
    return reference["events"]["digest"]


def _generate(root, group, study):
    """A worker can only see the one group passed to it. Never mutate old shards."""
    split, name = group["split"], group["family"]
    specs = list(pr.scenarios(group))
    saved = False
    if shards.exists(root, split, name, study=study):
        data = shards.load(root, split, name, study=study)
        require(data["group"] == group and [c["spec"] for c in data["cases"]] == specs,
                "reused shard is for different scenarios")
        saved = True
    else:
        cfg, rules, plan = pr.plan(), Rules.load(), fp.study()
        require(rules.fingerprint == cfg["rules_sha256"], "different worker rules")
        data = dict(group=group, cases=[], checks=[])
        for n, spec in enumerate(specs):
            branches = tree.build(plan, rules, battle.Layout(*spec["row"]), spec["riders"],
                                  spec["condition"], spec["reverse"], cfg["blocks"])
            data["cases"].append(dict(spec=spec, **branches))
            # Two independently evaluated leaves per family, more on pilot data.
            probes = range(27) if split == "smoke" and n in (0, len(specs)-1) else (
                [(n + spec["row"][1]) % 27] if n < 2 else [])
            for leaf in probes:
                checksum = verify_branch(spec, branches, leaf)
                data["checks"].append([n, leaf, checksum])
        shards.save(root, split, name, data, study=study)
    return dict(family=name, count=len(specs), direct=len(data["checks"]),
                digest=stamp(encoded(data))), saved


def prepare(root, split, workers=1, *, final_lock=None):
    """Retain an immutable exact manifest. Worker count and elapsed time are not data."""
    require(type(workers) is int and 1 <= workers <= 16, "choose 1 to 16 workers")
    pr.verify_engine()
    groups = pr.groups(split, final_lock=final_lock)
    study = pr.generator_id()
    start = perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for item, saved in pool.map(_generate, repeat(Path(root)), groups, repeat(study)):
            results.append(item)
            print(f"{split} {len(results)}/{len(groups)} {item['family']} "
                  f"{'verified' if saved else 'saved'} in {perf_counter()-start:.1f}s", flush=True)
    manifest = dict(schema="knight.corpus.v1", plan=pr.PLAN_HASH, generator=study, split=split,
                    groups=results, count=sum(a["count"] for a in results),
                    direct=sum(a["direct"] for a in results))
    shards.save(root, split, "inventory", manifest, study=study)
    return manifest


def read(root, split, *, final_lock=None):
    """Read only this phase's immutable inventory, checking completeness and ordering."""
    groups = pr.groups(split, final_lock=final_lock)
    study = pr.generator_id()
    inventory = shards.load(root, split, "inventory", study=study)
    require(inventory["plan"] == pr.PLAN_HASH and inventory["generator"] == study
            and inventory["split"] == split, "wrong corpus")
    count = 0
    for group, item in zip(groups, inventory["groups"], strict=True):
        data = shards.load(root, split, group["family"], study=study)
        require(item["family"] == group["family"] and data["group"] == group
                and stamp(encoded(data)) == item["digest"]
                and item["count"] == len(data["cases"]) and item["direct"] == len(data["checks"]),
                "corpus changed")
        for spec, case in zip(pr.scenarios(group), data["cases"], strict=True):
            require(spec == case["spec"] and len(case["nodes"]) == 13 and len(case["leaves"]) == 27,
                    "case changed")
            count += 1
            yield case
    require(count == inventory["count"], "missing cases")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=pr.RUN)
    ap.add_argument("--split", choices=("smoke", "train"), required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    record = prepare(args.root, args.split, args.workers)
    n = sum(1 for _ in read(args.root, args.split))
    print("roots", n, "leaves", n * 27, "direct", record["direct"], stamp(encoded(record)))


if __name__ == "__main__":
    main()
