"""Recompute the island geometry comparison using only the compact public receipts."""
from __future__ import annotations

import json
from collections import Counter
from tools import sim_depth as lab


def selected(profile, version):
    artifact = lab.PROTOCOL.with_name(f"depth-{profile}-v{version}.json")
    data = json.loads(artifact.read_bytes())
    differences = lab.pairs(data["rows"], lab.protocol())
    if (
        data["training_eligible"]
        or data["native_trials"]
        or {k: sorted(v) for k, v in differences.items()}
        != {k: sorted(v) for k, v in data["mirror_differences"].items()}
    ):
        raise ValueError("invalid depth study")
    return data


def inspect(a, b):
    """No winner imputation. Keep paired orientation changes in view even if totals agree."""
    if a["rules"] != b["rules"] or a["checks"] != b["checks"] or any(b["mirror_differences"].values()):
        raise ValueError("incompatible geometry, rules or unresolved mirrors")

    def group(doc):
        return {(s["case"], s["mirror"]): s for s in doc["rows"]}

    before, after = group(a), group(b)
    if before.keys() != after.keys() or len(after) != len(b["rows"]):
        raise ValueError("missing or duplicate branch")
    changed = []
    endings = []
    for key, row in after.items():
        old = before[key]
        if old["trial_sha256"] != row["trial_sha256"]:
            changed.append(key)
        if (old["status"], old["winners"], old["end_s"]) != (
            row["status"],
            row["winners"],
            row["end_s"],
        ):
            endings.append(key)
    summaries = {}
    for name, chart in b["checks"]["geometry"].items():
        rows = [r for r in b["rows"] if not r["mirror"] and r["layout"] == name]
        people = [s for r in rows for s in r["seats"].values()]

        def damage(kind):
            return sum(
                n for s in people for k, n in s["damage_received"][kind].items() if k in chart["guns"]
            )

        times = [s["first_dock_s"] for s in people if s["first_dock_s"] is not None]
        summaries[name] = dict(
            seats=len(people),
            trials=len(rows),
            first_dock_range_s=[min(times), max(times)] if times else [],
            seats_finishing_port=len(times),
            landed=sum(s["landed"] for s in people),
            drowned=sum(s["drowned"] for s in people),
            landed_damage=sum(s["landed_damage"] for s in people),
            vessel_damage_base=damage("town_center"),
            vessel_damage_worker=damage("villager"),
            base_loss=Counter(
                s["original_base_lost"]["cause"] for s in people if s["original_base_lost"]
            ),
            status=Counter(r["status"] for r in rows),
            first_ports={k["case"]: [s["first_dock_s"] for s in k["seats"].values()] for k in rows},
        )
    return dict(
        before_mirrors=sum(not r for r in a["mirror_differences"].values()),
        after_mirrors=sum(not r for r in b["mirror_differences"].values()),
        changed_trials=len(changed),
        changed_endings=endings,
        layouts=summaries,
    )


def run():
    return {p: inspect(selected(p, 1), selected(p, 2)) for p in lab.protocol()["profiles"]}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
