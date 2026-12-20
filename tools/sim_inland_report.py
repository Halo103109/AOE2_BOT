"""Generate or verify the paired inland study and optionally replay each order stream."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import itertools
import json
from pathlib import Path

from sim import Rules
from tools.sim_campaign import ROOT
from tools.sim_campaign_report import SOURCE, canonical, persist, replay_actions
from tools.sim_inland import DESIGN, design, opening, trial

FILES = SOURCE + [
    DESIGN,
    ROOT / "sim/scenario.py",
    ROOT / "tools/sim_inland_control.py",
    ROOT / "tools/sim_inland.py",
    Path(__file__).resolve(),
]


def sources():
    return {
        p.relative_to(ROOT).as_posix(): sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        for p in FILES
    }


def conditions(plan, split):
    if split not in ("pilot", "panel") or plan["schema"] != "coast.inland.v1":
        raise ValueError("unknown panel")
    for group in (plan["pilot"] + plan["panel"], plan["arms"], plan["cases"]):
        if not group or len(group) != len(set(group)):
            raise ValueError("duplicate or absent conditions")
    if set(plan["arms"]) != {"keep", "sweep", "reinforce", "transfer"}:
        raise ValueError("unexpected arms")
    cases = plan["cases"] if split == "panel" else ["reserve", "equal_ledger"]
    return list(itertools.product(cases, plan[split], (False, True), (False, True)))


def summary(rows, plan, split):
    keys = conditions(plan, split)
    arms = plan["arms"]
    known = {(r["case"], r["seed"], r["mirror"], r["swap"], r["arm"]): r for r in rows}
    if set(known) != {(*k, arm) for k in keys for arm in arms} or len(known) != len(rows):
        raise ValueError("incomplete pairing")
    for key in keys:
        if len({(known[key + (arm,)]["prefix"], known[key + (arm,)]["branch_s"]) for arm in arms}) != 1:
            raise ValueError("different prefix across interventions")
    same = 0
    by_seat = 0

    def measures(r):
        return {
            k: v
            for k, v in r.items()
            if k not in ("swap", "attack_slot", "mirror", "prefix", "trial_sha256")
        }

    for case, seed, m, s in keys:
        for arm in arms:
            row = known[case, seed, m, s, arm]
            if row["attack_slot"] != 1 + int(s) or not (
                len(row["prefix"]) == len(row["trial_sha256"]) == 64
            ):
                raise ValueError("invalid seat or digest")
            if not m:
                same += measures(row) == measures(known[case, seed, True, s, arm])
            if not s:
                by_seat += measures(row) == measures(known[case, seed, m, True, arm])
    cases = {}
    for case in dict.fromkeys(k[0] for k in keys):
        by_arm = {}
        for arm in arms:
            group = [r for r in rows if r["case"] == case and r["arm"] == arm]
            by_arm[arm] = dict(
                results=dict(Counter(r["result"] for r in group)),
                quiet=sum(r["quiet_end"] for r in group),
                capital_down=sum(r["capital_down_s"] is not None for r in group),
                arrival=sum(r["arrived"] for r in group),
                shots=sum(r["launches"] for r in group),
                hits=sum(r["hits"] for r in group),
                soldiers_left=sum(r["soldiers_left"] for r in group),
                villagers_left=sum(r["villagers_left"] for r in group),
                rejected=sum(r["rejected"] for r in group),
            )
        cases[case] = by_arm
    return dict(
        starts=len(keys),
        trials=len(rows),
        unreached=sum(known[k + ("keep",)]["branch_s"] is None for k in keys),
        pairs=len(rows) // 2,
        mirrored_same=same,
        swapped_same=by_seat,
        cases=cases,
    )


def process(args):
    (case, seed, mirror, swap), rules_path, output, verify, replay, plan, fingerprint = args
    rules = Rules.load(rules_path)
    if rules.fingerprint != fingerprint:
        raise ValueError("input profile changed")
    checkpoint = opening(case, seed, mirror, swap, rules, plan=plan)
    rows = []
    for arm in plan["arms"]:
        row, raw = trial(checkpoint, arm, plan=plan)
        payload = canonical(raw)
        file = output / f"{case}-{seed}-s{int(swap)}-m{int(mirror)}-{arm}.json.gz"
        row["trial_sha256"] = persist(file, payload, verify, True)
        if replay:
            replay_actions(json.loads(payload), rules)
        rows.append(row)
    if checkpoint.checkpoint != checkpoint.state.checksum():
        raise ValueError("prefix mutated by policy")
    return rows


def panel(output, rules_path=None, *, split="pilot", verify=False, replay=False, workers=1):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be positive")
    plan = design()
    locked = sources()
    fingerprint = Rules.load(rules_path).fingerprint
    keys = conditions(plan, split)
    if not verify:
        output.mkdir(parents=True, exist_ok=False)
    jobs = [(key, rules_path, output, verify, replay, plan, fingerprint) for key in keys]
    rows = []

    def collect(groups):
        for i, group in enumerate(groups):
            rows.extend(group)
            if i % 4 == 3:
                print(
                    group[0]["case"], i + 1, "of", len(jobs), "starts", len(rows), "branches", flush=True
                )

    if workers == 1:
        collect(map(process, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            collect(pool.map(process, jobs))
    if locked != sources():
        raise ValueError("source changed during run")
    data = dict(
        schema="coast.inland.panel.v1",
        split=split,
        calibrated=False,
        native_trials=0,
        training_eligible=False,
        source=locked,
        rules=fingerprint,
        seeds=plan[split],
        summary=summary(rows, plan, split),
        rows=rows,
    )
    persist(output / "summary.json", canonical(data, pretty=True), verify)
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--rules", type=Path)
    ap.add_argument("--split", choices=["pilot", "panel"], default="pilot")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    if not args.output.resolve().is_relative_to((ROOT / "build").resolve()):
        ap.error("use a fresh local study folder under build/")
    data = panel(
        args.output,
        args.rules,
        split=args.split,
        verify=args.verify,
        replay=args.replay,
        workers=args.workers,
    )
    print({k: v for k, v in data["summary"].items() if k != "cases"})


if __name__ == "__main__":
    main()
