"""Frozen comparison of two teacher-inspired heuristics in original build-site scenarios."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from sim import Rules
from tools import sim_foundation_cases as fixtures, sim_foundation_trial as game, sim_study as study
from tools.sim_campaign_report import canonical, persist

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/foundations/plan-v1.json"
FILES = [
    PROTOCOL,
    Path(__file__).resolve(),
    ROOT / "sim/reference.json",
    *(
        ROOT / "sim" / f"{module}.py"
        for module in (
            "__init__",
            "model",
            "world",
            "rules",
            "map",
            "combat",
            "economy",
            "run",
            "scenario",
        )
    ),
    *(
        ROOT / "tools" / f"{module}.py"
        for module in (
            "sim_study",
            "sim_campaign",
            "sim_campaign_referee",
            "sim_campaign_report",
            "site_agents",
            "sim_foundation_cases",
            "sim_foundation_trial",
        )
    ),
]


def protocol():
    return json.loads(PROTOCOL.read_bytes())


def process(args):
    case, plan, output, verify, replay = args
    rules = Rules.load()
    members = []
    policies = plan[case["study"]]["policies"]
    for mirror in (False, True):
        s = fixtures.prepare(case, plan, mirror, rules)
        file = output / (case["case"] + f"-m{int(mirror)}.json.gz")
        branches = {k: game.play(s, plan, k) for k in policies}
        record = dict(
            case=case,
            mirror=mirror,
            preparation=s.w.events,
            tick=s.w.tick,
            home=s.home,
            away=s.away,
            sites=s.sites,
            leads=s.leads,
            reserves=s.reserves,
            decoy=s.decoy,
            trials=branches,
        )
        if len({b["initial"] for b in branches.values()}) != 1:
            raise ValueError("unmatched initial state")
        if case["study"] == "raid":
            control = branches["leave"]["metrics"]
            if control["first_finish_s"] != case["remaining"] or control["loss_builders"]:
                raise ValueError("unverified no-contact reference")
        sha = persist(file, canonical(record), verify, True)
        if replay:
            stored = json.loads(gzip.decompress(file.read_bytes()))
            for k in policies:
                game.replay(s, stored["trials"][k])
        members.append(
            dict(
                mirror=mirror,
                sha256=sha,
                initial=s.w.checksum(),
                metrics={k: b["metrics"] for k, b in branches.items()},
                decisions={k: b["decision_sha256"] for k, b in branches.items()},
            )
        )
    diffs = compare(members, policies)
    return dict(case=case, members=members, differences=diffs)


def compare(members, policies):
    a, b = members
    if [m["mirror"] for m in members] != [False, True] or any(
        set(m[k]) != set(policies) for m in members for k in ("decisions", "metrics")
    ):
        raise ValueError("missing orientation or policy")
    diffs = {}
    for k in policies:
        ea = a["metrics"][k]
        eb = b["metrics"][k]
        differences = sorted(
            key for key in set(ea) | set(eb) if key not in ea or key not in eb or ea[key] != eb[key]
        )
        if a["decisions"][k] != b["decisions"][k]:
            differences.append("orders")
        if differences:
            diffs[k] = differences
    return diffs


def audit(rows, plan):
    if [r["case"] for r in rows] != list(fixtures.cases(plan)):
        raise ValueError("changed or missing case")
    counts = Counter()
    distinct = set()
    for row in rows:
        task = row["case"]["study"]
        diff = compare(row["members"], plan[task]["policies"])
        if diff != row["differences"]:
            raise ValueError("wrong mirror result")
        counts["pairs"] += len(plan[task]["policies"])
        counts["failed_pairs"] += len(diff)
        counts[task] += 1
        for member in row["members"]:
            if member["sha256"] in distinct:
                raise ValueError("duplicate file")
            distinct.add(member["sha256"])
            for m in member["metrics"].values():
                counts["accepted"] += m["accepted"]
                counts["rejected"] += m["rejected"]
                counts["directions"] += 1
                if m["loss_workers"] != m["loss_reserve"] + m["loss_builders"] + m["loss_decoy"]:
                    raise ValueError("missing worker casualty")
                if m["completed"] != sum(n is not None for n in m["completion_s"].values()):
                    raise ValueError("missing project")
    return dict(counts)


def panel(output, workers=1, verify=False, replay=False):
    p = protocol()
    lock = study.begin(ROOT, FILES, output, verify)
    jobs = [(case, p, output, verify, replay) for case in fixtures.cases(p)]
    rows = []
    for row in study.ordered(process, jobs, workers):
        rows.append(row)
        print(len(rows), row["case"]["case"], row["differences"], flush=True)
    result = dict(
        schema="construction.study.v1",
        native_trials=0,
        training_eligible=False,
        rules=Rules.load().fingerprint,
        checks=audit(rows, p),
        rows=rows,
    )
    return study.finish(ROOT, FILES, lock, output, result, verify)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--replay", action="store_true")
    a = parser.parse_args(argv)
    if a.workers < 1 or not a.output.resolve().is_relative_to((ROOT / "build").resolve()):
        parser.error("choose an unused directory under build/ and a positive worker count")
    data = panel(a.output, a.workers, a.verify, a.replay)
    print(data["checks"])


if __name__ == "__main__":
    main()
