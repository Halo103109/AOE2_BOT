"""Grouped, deterministic E03/E04 counterfactual data collection, without model fitting."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from . import camp_teacher as teacher
from .dataset import collect, digest

PROTOCOL = "apprentice.camp-study.v1"
SOURCES = ("training/apprentice/camp_set.py", "training/apprentice/camp_teacher.py",
           "tools/sim_camp_payback.py", "tools/sim_camp_lifetime.py")
SIZES = {"pilot": (8, 2, 2), "study": (336, 72, 72)}


def geometry(p):
    # Vary resources, reserves, patch size and lateral sign within the same independent group.
    return (p["reach"], p["crew"], p["rival"], p["start"], p["nodes"], abs(p["lateral"]))


def design(stage):
    """Freeze splits without observing labels. Exclude previously inspected development fixtures."""
    if stage not in SIZES:
        raise ValueError("invalid stage")
    by_shape = defaultdict(lambda: defaultdict(list))
    reserved = set()
    for i in range(teacher.CASES):
        p = teacher.params(i)
        key = geometry(p)
        by_shape[key][p["amount"]].append(i)
        if i < 128 or i == 160:
            reserved.add(key)
    keys = sorted(by_shape.keys() - reserved, key=lambda key: digest([PROTOCOL, key]))
    start = sum(SIZES["pilot"]) if stage == "study" else 0
    ntrain, nvalid, nfinal = SIZES[stage]
    count = ntrain + nvalid + nfinal
    if len(keys) < start + count:
        raise ValueError("insufficient disjoint groups")
    groups = []
    for index, key in enumerate(keys[start:start + count]):
        group = "camp:" + digest(key)[:20]
        variants = by_shape[key]
        levels = sorted(variants, key=lambda a: digest([PROTOCOL, key, a]))
        choices = [min(variants[level], key=lambda i: digest([PROTOCOL, i]))
                   for level in levels[:1 if stage == "pilot" else 3]]
        groups.append(dict(group=group, indices=choices, mirror=stage == "pilot" or index % 24 == 0,
                           split="train" if index < ntrain else "validation" if index < ntrain + nvalid else "final"))
    return groups


def generate(spec):
    items = []
    for i in spec["indices"]:
        for res in teacher.RESOURCES:
            row, ev = teacher.sample(res, i)
            evidence = {"original": ev, "failure": ev["failure"]}
            if spec["mirror"]:
                flip, other = teacher.sample(res, i, mirror=True)
                evidence["mirrored"] = other
                if row != flip:
                    row = None
                    evidence["failure"] = "mirror disagreement"
            if row is not None:
                row = dict(row, group=spec["group"])
            items.append(dict(row=row, evidence=evidence))
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=SIZES, default="pilot")
    parser.add_argument("--workers", type=int, default=1)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--data-dir", type=Path)
    paths.add_argument("--resume", type=Path)
    args = parser.parse_args()
    try:
        collect("camp-" + args.stage, design(args.stage), generate, sources=SOURCES,
                protocol=PROTOCOL, workers=args.workers, directory=args.data_dir, resume=args.resume)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
