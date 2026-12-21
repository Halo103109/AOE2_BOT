"""Describe the two selected failure modes using only the published validation ledger."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from . import assess, batch_data as bd, raid_review, ram_review, results


def classify(record):
    bd.require(record["split"] == "validation" and record["policy"] == "student"
               and record["teacher_disconnected"] is True, "need a validation student")
    fn = {"cavalry": raid_review.diagnose, "siege": ram_review.diagnose}[record["topic"]]
    return fn(record["trace"], record["report"])


def ledger(folder, controls):
    public = json.loads(results.PUBLIC.read_bytes())
    bd.require(public["decision"]["research_only"] == ["B02", "L04"], "unsupported skills")
    receipt, records = assess.load_ledger(folder, controls, public["controls"])
    bd.require(receipt["split"] == "validation" and
               receipt["ledger"] == public["split"]["validation"]["battles"]["ledger"],
               "need the validation ledger")
    return records


def audit(records):
    pairs = {t: Counter() for t in ("cavalry", "siege")}
    totals = {t: Counter() for t in pairs}
    for key, record in records.items():
        topic, _, _, _, policy, mirror = key
        if topic not in totals or policy != "student" or mirror:
            continue
        stat = classify(record)
        bd.require(stat == classify(records[(*key[:-1], True)]), "diagnostic mirror mismatch")
        name = stat["bucket"]
        pairs[topic][name] += 1
        counts = totals[topic]
        counts["episodes"] += 1
        if topic == "cavalry":
            for k in ("exposed_steps", "safe_steps", "skipped_safe_steps", "pursue_steps"):
                counts[k] += stat[k]
            if name == "ordered_no_hit":
                counts["attempt_no_hit_with_retreat"] += int(stat["withdraw_steps"] > 0)
                counts["attempt_no_hit_dead"] += record["report"]["outcome"]["dead"]
        elif name != "fired":
            counts["no_fire_with_order"] += int(stat["assault_orders"] > 0)
            counts["no_fire_with_intercept"] += int(stat["intercept_steps"] > 0)
            counts["no_fire_with_later_withdrawal"] += int(stat["withdraw_after_assault"] > 0)
    return dict(buckets=pairs, totals=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    parser.add_argument("controls", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(ledger(args.validation, args.controls)), sort_keys=True, indent=2))
