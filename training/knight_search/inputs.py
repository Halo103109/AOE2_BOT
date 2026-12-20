"""Only compressed training codes and payoffs may leave the offline simulator."""
from __future__ import annotations

import argparse
from pathlib import Path

from training.tactical_clone import frozen_policy as fp, search_policy as policy
from training.tactical_clone.archive import stamp, encoded
from . import actions, protocol as pr, shards
from .protocol import require


def utility(leaf):
    return round(leaf["utility"] * 1_000_000)


def prior_map(bundle, names):
    require(bundle.official, "expected original frozen LAB-01 student files")
    return {k: policy.build(bundle.plan, bundle, policy.default(k)) for k in names}


def prepare(root, split, warm, output):
    """No map geometry, initial state, bot sources, weights or holdouts in the export."""
    from . import corpus
    require(split in ("train", "smoke"), "only pilot and training inputs may be exported")
    cfg = pr.plan()
    bundle = fp.load(warm)
    require(stamp((warm / "train/examples.json").read_bytes()) == fp.PINS["examples"],
            "wrong training examples")
    choices = prior_map(bundle, cfg["search"])
    tables = {name: [] for name in choices}
    rewards = []
    for case in corpus.read(root, split):
        rewards.append([utility(leaf) for leaf in case["leaves"]])
        for name, choose in choices.items():
            tables[name].append([actions.encode(x, choose) for x in case["nodes"]])
    manifest = shards.load(root, split, "inventory", study=pr.generator_id())
    payload = dict(schema="knight.fitness.v1", split=split, plan=pr.PLAN_HASH, codes=tables,
                   utilities=rewards, source=stamp(encoded(manifest)))
    validate(payload, split)
    shards.save(output, split, "fitness", payload, study=pr.PLAN_HASH)
    require(shards.load(output, split, "fitness", study=pr.PLAN_HASH) == payload, "export mismatch")
    return stamp(encoded(payload))


def validate(payload, split):
    require(split in ("train", "smoke") and type(payload) is dict and
            set(payload) == {"schema", "split", "plan", "codes", "utilities", "source"} and
            payload["schema"] == "knight.fitness.v1" and payload["plan"] == pr.PLAN_HASH and
            payload["split"] == split, "incompatible training table")
    cfg = pr.plan()
    count = 24 if split == "smoke" else 3888
    require(len(payload["utilities"]) == count and set(payload["codes"]) == set(cfg["search"]),
            "wrong case count or priors")
    for prior in cfg["search"]:
        cases = list(zip(payload["codes"][prior], payload["utilities"], strict=True))
        actions.scores(cases, [])
    require(type(payload["source"]) is str and len(payload["source"]) == 64 and
            set(payload["source"]) <= set("0123456789abcdef"), "invalid source digest")


def load(folder, split, *, expected):
    payload = shards.load(folder, split, "fitness", study=pr.PLAN_HASH)
    validate(payload, split)
    require(stamp(encoded(payload)) == expected, "wrong training input digest")
    return payload


def cases(payload, name):
    return list(zip(payload["codes"][name], payload["utilities"], strict=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=pr.RUN)
    ap.add_argument("--split", choices=("smoke", "train"), required=True)
    ap.add_argument("--warm", type=Path, default=fp.DEFAULT_RUN)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    print(prepare(args.root, args.split, args.warm, args.output))


if __name__ == "__main__":
    main()
