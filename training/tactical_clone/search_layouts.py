"""Deterministic layout panel for LAB-02 multi-step search: train, validation, final.

Only prepares geometry. It reads the sealed study plan and the two pilot plans (no
results, branches, weights or holdout scores) and never runs a game or a fit.
A family is one mirror-canonical geometry; its mirror and seed copies, rider counts,
conditions and seat swaps always share one split. Old training layouts may only
train; old holdout and pilot layouts, and anything within `min_gap` tiles of them,
are retired everywhere.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from random import Random
import sys

from .archive import PLANS, ROOT, encoded, stamp, validate
from .frozen_policy import PINS

SPLITS = dict(train="s", validation="v", final="x")
PURPOSES = dict(train="train", tune="validation", final="final")
GUARDS, FORTS = ("none", "light", "heavy"), ("none", "empty", "crew")
CONDITIONS = [[g, f] for g in GUARDS for f in FORTS]
SPEC = dict(
    schema="knight-search.layouts.v1", namespace="lab02-search-v1",
    reach=dict(near=[6.0, 7.5], mid=[9.0, 11.0], far=[12.0, 14.5]),
    screens=["barrier", "bait", "flank"], delays=[0, 2], crews=[4, 9, 15],
    per_cell=dict(final=1, validation=1, train=2), riders=[1, 2, 4],
    seeds=1, min_gap=0.5, quantum=0.125, attempts=48,
)


def legacy(root=ROOT):
    """Old rows by role. The study plan digest must equal the sealed pin."""
    plan = json.loads((root / PLANS / "study-plan-v1.json").read_bytes())
    if stamp(encoded(plan)) != PINS["plan"]:
        raise ValueError("study plan differs from the sealed pin")
    validate(plan)
    old = dict(train=plan["train"]["layouts"], holdout=plan["diagnostics"]["layouts"], pilot=[])
    digests = dict(study=PINS["plan"])
    for name in ("pilot", "pilot2"):
        pilot = json.loads((root / PLANS / f"{name}-plan-v1.json").read_bytes())
        validate(pilot)
        digests[name] = stamp(encoded(pilot))
        old["pilot"] += [r for r in pilot["train"]["layouts"] if r not in old["pilot"]]
    return plan, old, digests


def canonical(row):
    """Mirror across the lane axis (lane and spear offsets change sign) is one family."""
    d, lane, vg, sx, sy = row[2:7]
    return min((d, lane, vg, sx, sy), (d, -lane, vg, sx, -sy))


def gap(a, b):
    return max(abs(x - y) for x, y in zip(canonical(a), canonical(b)))


def envelope(row, plan, riders, half):
    """Why a row cannot be spawned in either seat orientation, or None."""
    m = plan["map"]
    cx, mid = m["tc"]
    d, lane, vg, sx, sy, _, crew = row[2:9]
    j, start, y0 = m["jitter_sixteenths"] / 16, cx - d, mid + lane
    n = 2 * riders
    groups = [(start, y0, riders, m["knight_gap"]), (start + vg, y0, 1, 0),
              (start + sx, y0 + sy, n, m["spear_gap"])]
    for x, y, count, spacing in groups:
        spread = (count - 1) / 2 * spacing + j
        lo, hi, top, bottom = x - j, x + j + 1 / 32, y - spread, y + spread
        if lo < 1 or hi > m["width"] - 1 or top < 1 or bottom > m["height"] - 1:
            return "bounds"
        if hi > cx - half - .5 and lo < cx + half + .5 and bottom > mid - half - .5 \
                and top < mid + half + .5:
            return "tc_footprint"
    if start < m["rally_margin"] + 1 or cx + 5.25 > m["width"] - 1 or abs(lane) < half + .5:
        return "lane_or_rally"
    return None


def draw(spec, cell, slot, attempt):
    reach, screen, delay = cell
    key = encoded([spec["namespace"], cell, slot, attempt])
    rng, q = Random(int.from_bytes(sha256(key).digest()[:8], "big")), spec["quantum"]

    def u(a, b):
        return round(rng.uniform(a, b) / q) * q
    d, vg, lane = u(*spec["reach"][reach]), u(2.25, 4.5), u(2.75, 4.75)
    if screen == "barrier":
        sx, sy = max(1.25, vg - u(.75, 1.75)), u(-.75, .75)
    elif screen == "bait":
        sx, sy = vg + u(.75, 1.75), u(-.75, .75)
    else:
        sx, sy = vg + u(-.5, .5), rng.choice((-1, 1)) * u(1.5, 2.5)
    return [d, lane, vg, sx, sy, delay]


def generate(spec=SPEC, root=ROOT):
    from sim import Rules
    if not (0 < spec["quantum"] <= spec["min_gap"] and spec["seeds"] >= 1
            and min(spec["per_cell"].values()) >= 1 and set(spec["per_cell"]) == set(SPLITS)
            and all(type(n) is int and n > 0 for n in spec["riders"])
            and all(type(c) is int and 0 < c <= 15 for c in spec["crews"])):
        raise ValueError("spec would leave a split empty, merge copies or exceed the crew cap")
    plan, old, digests = legacy(root)
    half = Rules.load().types[plan["roles"]["fort"]].footprint / 2
    used_seeds = {r[1] for rows in old.values() for r in rows} | {plan["shuffle_seed"]}
    old_rows = [r for rows in old.values() for r in rows]
    families, excluded = [], []
    cells = [(r, s, d) for r in spec["reach"] for s in spec["screens"] for d in spec["delays"]]
    for ci, cell in enumerate(cells):
        slots = [split for split, k in spec["per_cell"].items() for _ in range(k)]
        for slot, split in enumerate(slots):
            crew = spec["crews"][(ci + slot) % len(spec["crews"])]
            for attempt in range(spec["attempts"]):
                row = ["?", 0, *draw(spec, list(cell), slot, attempt), crew]
                why = envelope(row, plan, max(spec["riders"]), half)
                near = [o[0] for o in old_rows if gap(row, o) < spec["min_gap"]]
                near += [f["family"] for f in families if gap(row, f["rows"][0]) < spec["min_gap"]]
                if why or near:
                    excluded.append(dict(cell=list(cell), slot=slot, attempt=attempt,
                                         reason=why or "near:" + ",".join(near)))
                    continue
                n = sum(f["split"] == split for f in families)
                fid = f"{SPLITS[split]}{n:03d}"
                rows = []
                for c in range(spec["seeds"] * 2):
                    seed = int.from_bytes(sha256(encoded([spec["namespace"], fid, c])).digest()[:4], "big")
                    while seed in used_seeds:
                        seed += 1
                    used_seeds.add(seed)
                    sign = 1 if c % 2 == 0 else -1  # odd copies mirror the lane side
                    rows.append([f"{fid}{c}", seed, row[2], sign * row[3], row[4], row[5],
                                 sign * row[6] + 0.0, row[7], crew])
                families.append(dict(family=fid, split=split, cell=list(cell), crew=crew,
                                     geometry=list(canonical(row)), rows=rows,
                                     fingerprint=stamp(encoded(canonical(row)))))
                break
            else:
                raise ValueError(f"no admissible geometry for cell {cell} slot {slot}")
    panel = dict(schema=spec["schema"], spec=deepcopy(spec), sources=digests,
                 conditions=CONDITIONS, retired={k: [r[0] for r in old[k]] for k in ("holdout", "pilot")},
                 legacy_train=[r[0] for r in old["train"]], families=families, excluded=excluded)
    panel["fingerprint"] = stamp(encoded(panel))
    return panel


def audit(splits, root=ROOT, min_gap=SPEC["min_gap"]):
    """Leak checks on raw rows, independent of family labels. Returns conflicts."""
    _, old, _ = legacy(root)
    flat = [(s, r) for s, rows in splits.items() for r in rows]
    bad = []
    for i, (s, r) in enumerate(flat):
        # An exact old training row may train again; it is not re-judged against old rows.
        legacy_train = s == "train" and r in old["train"]
        for kind, rows in old.items():
            for o in rows:
                if not legacy_train and (r[0] == o[0] or r[1] == o[1] or gap(r, o) < min_gap):
                    bad.append(f"{s}:{r[0]} overlaps old {kind} {o[0]}")
        for t, o in flat[i + 1:]:
            if s != t and (r[0] == o[0] or r[1] == o[1] or gap(r, o) < min_gap):
                bad.append(f"{s}:{r[0]} and {t}:{o[0]} share id, seed or geometry")
            elif s == t and (r[0] == o[0] or r[1] == o[1]):
                bad.append(f"{s}:{r[0]} duplicates id or seed of {o[0]}")
    return bad


def check(panel, root=ROOT):
    """Regenerate from the stored spec and re-audit; any drift or leak raises."""
    body = {k: v for k, v in panel.items() if k != "fingerprint"}
    if stamp(encoded(body)) != panel.get("fingerprint"):
        raise ValueError("panel fingerprint mismatch")
    if generate(panel["spec"], root) != panel:
        raise ValueError("panel does not regenerate from its spec")
    splits = {s: [r for f in panel["families"] if f["split"] == s for r in f["rows"]] for s in SPLITS}
    bad = audit(splits, root, panel["spec"]["min_gap"])
    if bad:
        raise ValueError("leak: " + "; ".join(bad[:5]))
    for s in SPLITS:
        seen = {tuple(f["cell"]) for f in panel["families"] if f["split"] == s}
        if len(seen) != len(panel["spec"]["reach"]) * len(panel["spec"]["screens"]) * len(panel["spec"]["delays"]):
            raise ValueError(f"{s} misses a cell")
    return splits


def rows(panel, purpose, commit=None):
    """train -> train rows, tune -> validation rows, final -> final rows (needs commit)."""
    if purpose not in PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}; use one of {', '.join(PURPOSES)}")
    if purpose == "final" and commit != panel.get("fingerprint"):
        raise PermissionError("final rows need the preregistered panel fingerprint as commit")
    return deepcopy(check(panel)[PURPOSES[purpose]])


def guard(row, panel, purpose):
    """Refuse any row whose use would leak; returns the split it belongs to."""
    splits, (_, old, _) = check(panel), legacy()
    for split, members in splits.items():
        if list(row) in members:
            if PURPOSES.get(purpose) != split:
                raise PermissionError(f"{row[0]} is {split}; it cannot serve {purpose}")
            return split
    for kind, members in old.items():
        if list(row) in members:
            if kind == "train" and purpose == "train":
                return "legacy_train"
            raise PermissionError(f"old {kind} layout {row[0]} was seen by the clone study "
                                  f"and cannot serve {purpose}")
    raise PermissionError(f"{row[0]} is unregistered; change the spec so it gets a fingerprint")


def redact(panel):
    """A copy safe for tuning code: final geometry replaced by its commitment."""
    out = deepcopy(panel)
    for f in out["families"]:
        if f["split"] == "final":
            f.pop("rows"), f.pop("geometry")
    return out


def build(panel, riders=None, conditions=CONDITIONS, families=None):
    """Construct every row with the real tactical setup in both seats. Returns count."""
    from sim import Rules
    from .battle import Layout, setup
    plan, rules, n = legacy()[0], Rules.load(), 0
    cases = [(row, k, c, rev) for f in families or panel["families"] for row in f["rows"]
             for k in riders or [max(panel["spec"]["riders"])] for c in conditions
             for rev in (False, True)]
    for row, k, cond, reverse in cases:
        try:
            w, pair = setup(plan, rules, Layout(*row), k, tuple(cond), reverse)
        except ValueError as e:
            raise ValueError(f"{row[0]} riders={k} {cond} reverse={reverse}: {e}") from e
        if not w.grid.contains(pair.escape):
            raise ValueError(f"{row[0]} escape point off map")
        n += 1
    return n


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", action="store_true", help="construct every row and condition")
    args = cli.parse_args(argv)
    panel = generate()
    report = dict(fingerprint=panel["fingerprint"], sources=panel["sources"],
                  rows={s: len(r) for s, r in check(panel).items()},
                  families={s: sum(f["split"] == s for f in panel["families"]) for s in SPLITS},
                  excluded=Counter(e["reason"].split(":")[0] for e in panel["excluded"]),
                  retired=panel["retired"])
    if args.build:
        report["built_worlds"] = build(panel)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
