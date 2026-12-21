"""Freeze visible military decisions, retaining commands and outcomes only for audit."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

from . import battle, cavalry, doctrine, siege
from .dataset import collect, digest

PROTOCOL = "apprentice.battle-study.v2"
SOURCES = tuple("training/apprentice/" + s + ".py" for s in (
    "battle_set", "battle", "doctrine", "intents", "local_view", *battle.TOPICS))
SIZES = {"pilot": (36, 12, 12), "study": (300, 60, 60)}


def geometry(i):
    """Conservative grouping key. Do not split seats, threats or shifts of unit labels."""
    case = battle.naval_scene(i)
    spec = case["scene"]
    # Different coves and seats can produce exactly the same 30 s sequence.
    # Use starting formation and rendezvous, irrespective of coast, hp or seed.
    formation = [(u["kind"], u["pos"]) for u in spec["units"]]
    sea = digest([case["home"], formation, i % 3])
    land = cavalry.make(i)
    army = [u["pos"] for u in land["scene"]["units"] if u["label"] == land["actor"]]
    cav = digest([land["home"], army, i % 5])
    ram = siege.make(i)
    start, = [u["pos"] for u in ram["scene"]["units"] if u["label"] == ram["actor"]]
    return cav, digest([ram["home"], start]), sea


@lru_cache(maxsize=1)
def _indices():
    # Each 60-slot block covers the periods of all three scenario families.
    # Preserve the family while rejecting already used starting geometry.
    used = {k for i in range(512) for k in geometry(i)}
    selected = []
    for slot in range(sum(map(sum, SIZES.values()))):
        # Do not reuse any scenario id from the rejected exploratory study.
        base = 2100 if slot < sum(SIZES["pilot"]) else 8400
        for i in range(base + slot, 30000, 60):
            keys = geometry(i)
            if used.isdisjoint(keys):
                selected.append((i, keys))
                used.update(keys)
                break
        else:
            raise ValueError("insufficient disjoint layouts")
    return tuple(selected)


def design(stage):
    if stage not in SIZES:
        raise ValueError("unknown stage")
    offset = sum(SIZES["pilot"]) if stage == "study" else 0
    ntrain, nvalid, nfinal = SIZES[stage]
    specs = []
    for n, (index, keys) in enumerate(_indices()[offset:offset+ntrain+nvalid+nfinal]):
        split = "train" if n < ntrain else "validation" if n < ntrain + nvalid else "final"
        specs.append(dict(group="arena:" + digest(keys)[:20], index=index, shapes=list(keys), split=split))
    return specs


def opening(topic, index, variant, mirror):
    w, seat, actor, home = battle.prepare(topic, index, variant, mirror)
    x, menu = doctrine.observe(w.observe(seat), actor, w.rules, home, (w.grid.width, w.grid.height))
    return x, list(menu), doctrine.advise(topic, x, list(menu))


def generate(spec):
    """Retain one row per unique decision per episode. Never sample mirrored outcomes twice."""
    items = []
    for topic in battle.TOPICS:
        for variant in range(4):
            index = spec["index"]
            rows, audit = battle.play(topic, index, variant, doctrine.advise, group=spec["group"], demonstrate=True)
            first = rows[0]
            reflected = opening(topic, index, variant, True)
            if reflected != (first["x"], first["legal"], first["label"]):
                raise ValueError(f"opening reflection mismatch for {topic} {index} {variant}")
            retained = {}
            sequence = []
            for row in rows:
                state = digest([row["x"], row["legal"]])
                fresh = state not in retained
                n, label = retained.setdefault(state, (len(retained), row["label"]))
                if label != row["label"]:
                    raise ValueError("different teacher decisions for the same state")
                sequence.append(n)
                if fresh:
                    ev = dict(variant=variant, step=len(sequence)-1, failure=None)
                    if n == 0:
                        ev.update(episode=audit, sequence=sequence, mirror_sha256=digest(reflected))
                    items.append(dict(row=row, evidence=ev))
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
        collect("battle-" + args.stage, design(args.stage), generate, sources=SOURCES,
                protocol=PROTOCOL, workers=args.workers, directory=args.data_dir, resume=args.resume)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
