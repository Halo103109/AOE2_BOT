"""Summarize the paired public project receipts without access to training or the game."""
from collections import Counter
import json
from statistics import median

from tools import sim_foundations as lab


def reduce_arm(rows, plan, task, key):
    items = [r["members"][0]["metrics"][key] for r in rows]
    if not items:
        raise ValueError("empty slice")
    keys = [
        "completed",
        "surviving_completed",
        "lost_unfinished",
        "loss_workers",
        "loss_builders",
        "loss_reserve",
        "loss_decoy",
        "loss_riders",
        "wood",
        "rider_hp",
        "builder_contact",
        "site_damage",
        "work_s",
        "reserve_work_s",
        "reserve_walk_s",
        "accepted",
        "rejected",
    ]
    total = {k: sum(m[k] for m in items) for k in keys}
    times = [m["first_finish_s"] for m in items if m["first_finish_s"] is not None]
    total.update(
        cases=len(items),
        first_order=Counter(m["first_order"] for m in items),
        first_hit=Counter(m["first_hit"] for m in items),
        status=Counter(s for m in items for s in m["status"].values()),
        cases_completed=len(times),
        first_median_if_complete_s=median(times) if times else None,
    )
    if task == "raid":
        cap = plan["raid"]["deadline_s"]
        delays = []
        for m, row in zip(items, rows, strict=True):
            control = row["members"][0]["metrics"]["leave"]
            predicted = row["case"]["remaining"]
            if control["first_finish_s"] != predicted or control["loss_builders"]:
                raise ValueError("invalid no-raid reference")
            if m["work_s"] + m["unspent_work_s"] != control["work_s"]:
                raise ValueError("inconsistent remaining labor")
            finish = m["first_finish_s"]
            if finish is not None and not predicted <= finish <= cap:
                raise ValueError("impossible timing")
            delays.append((finish if finish is not None else cap) - predicted)
        total["delay_through_cutoff_s"] = sum(delays)
        total["work_missing_s"] = sum(m["unspent_work_s"] for m in items)
    return total


def review(data):
    plan = lab.protocol()
    rows = data["rows"]
    if data["schema"] != "construction.study.v1" or data["native_trials"] or data["training_eligible"]:
        raise ValueError("wrong study")
    if lab.audit(rows, plan) != data["checks"] or data["checks"]["failed_pairs"]:
        raise ValueError("require matching directions")
    result = {}
    for task, group in (("assist", "pressure"), ("raid", "pikes")):
        eligible = [r for r in rows if r["case"]["study"] == task]
        groups = {"all": eligible}
        for field in (group, "kind", ("wood" if task == "assist" else "decoy")):
            for val in sorted({r["case"][field] for r in eligible}):
                groups[f"{field}={val}"] = [r for r in eligible if r["case"][field] == val]
        result[task] = {
            label: {k: reduce_arm(selected, plan, task, k) for k in plan[task]["policies"]}
            for label, selected in groups.items()
        }
    return result


def load():
    return review(json.loads(lab.PROTOCOL.with_name("results-v1.json").read_bytes()))


if __name__ == "__main__":
    print(json.dumps(load(), sort_keys=True, indent=2))
