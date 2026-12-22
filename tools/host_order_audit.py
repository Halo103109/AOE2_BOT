"""Audit K's pre-order view, single-callback summaries, and independent production receipts."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from tools import host_order_check as source


SCHEMA = "ab.host.visibility.v1"
RECEIPT = source.dev.RECEIPT.with_name("host-visibility.json")
digest = source.sites.digest
COUNTS = {711: "hook", 9240: "checks", 9241: "passed", 9249: "evaluations", 9250: "valid", 9251: "advice"}


def quantities(d):
    return all(type(v) is int and v >= 0 for v in d)


def audit(sample):
    civ = sample["civ"]
    if (sample["schema"] != source.SCHEMA or sample["training_eligible"] is not False
            or sample["status"] != "running" or sample["failure"] is not None
            or sample["layout"] != "both" or sample["seed"] != 11 or civ not in source.PINS
            or sample["scripts"] != source.PINS[civ] or sample["hz"] != 2
            or sample["tick"] != 3600 or sample["seconds"] != 1800):
        raise ValueError("wrong package, layout or unfinished observation")
    rows, final = sample["rows"], sample["tick"]
    if not rows or rows[0]["tick"] != 0:
        raise ValueError("missing initial view")
    hits, visible, ages, sightings, produced = Counter(), Counter(), Counter(), {}, Counter()
    evidence, after = [], Counter()
    first_after, first_castle = None, None
    with_three, on_advice, among_checks = Counter(), Counter(), Counter()
    for row, stop in zip(rows, [r["tick"] for r in rows[1:]] + [final], strict=True):
        now, seen, age = row["tick"], row["seen"], row["age"]
        if (not quantities((now, seen, age, stop)) or not now < stop <= final
                or now % 2 or stop % 2 or age not in (1, 2, 3, 4)):
            raise ValueError("invalid PER sample clock or count")
        # Rows include every change of age or visible headcount. Expand just
        # that interval, never repeat its endpoint orders or callback counts.
        visible[str(seen)] += (stop-now)//2
        if age >= 3 and first_castle is None:
            first_castle = now
        if seen:
            sightings.setdefault("seen", now)
        if seen >= 3:
            sightings.setdefault("three_seen", now)
            ages[str(age)] += (stop-now)//2
        if (not quantities(row[k] for k in COUNTS.values())
                or not row["advice"] <= row["valid"] <= row["evaluations"]
                or row["evaluations"] != row["passed"] or row["passed"] > row["checks"]):
            raise ValueError("inconsistent advisor branch counts")
        for number, label in COUNTS.items():
            hits[str(number)] += row[label]
        detail, state = row["detail"], row["decision"]
        if (state is not None) != (row["checks"] == 1):
            raise ValueError("cannot attribute final registers to multiple calls")
        if state is not None and (state["civ"] != {"britons": 1, "byzantines": 7}[civ] or age != 2):
            raise ValueError("unexpected controller civilization or age")
        if (detail is not None) != (row["checks"] == row["evaluations"] == 1):
            raise ValueError("missing or stale reply")
        if detail is not None:
            if (state["hostile"] != 1 or state["civ"] != 7 or state["skirm"] != detail["skirm"]
                    or detail["valid"] != row["valid"] or detail["advice"] != row["advice"]
                    or (detail["ack"] == 2) != bool(row["valid"])
                    or bool(row["advice"]) != bool(row["valid"] and detail["counter"] > detail["bow"])):
                raise ValueError("invalid XS acknowledgement or advice")
        for order in row["orders"]:
            if (type(order["accepted"]) is not bool or bool(order["reason"]) == order["accepted"]
                    or not quantities([order["queued"]])):
                raise ValueError("invalid queue receipt")
            if order["accepted"]:
                item = order["item"]
                produced[item] += 1
                if seen >= 3:
                    with_three[item] += 1
                if "three_seen" in sightings:
                    after[item] += 1
                    if first_after is None:
                        first_after = dict(tick=now, age=age, seen=seen, item=item)
                if state is not None:
                    among_checks[item] += 1
                if detail is not None and row["advice"]:
                    on_advice[item] += 1
        if row["checks"] or (seen >= 3 and row["orders"]):
            evidence.append({k: row[k] for k in (
                "tick", "age", "seen", "checks", "evaluations", "decision", "detail", "orders")})
    if (dict(visible) != sample["observations"] or sightings != sample["first"]
            or any(sample["hits"][k] != n for k, n in hits.items())):
        raise ValueError("visibility or rule counts disagree")
    return dict(raw_sha256=digest(sample), input_digest=sample["input_digest"],
                session_digest=sample["session_digest"], sightings=sightings, scans_by_seen=dict(visible),
                three_by_age=dict(ages), rules=sample["hits"], all_xs=sample["all_xs"],
                accepted=dict(produced), accepted_while_three_visible=dict(with_three),
                accepted_from_first_three=dict(after), first_order_from_three=first_after,
                first_castle=first_castle,
                accepted_with_one_check=dict(among_checks), accepted_with_counter_advice=dict(on_advice),
                trained=sample["produced"], evidence=evidence, tags=sample["tags"])


def collect(samples):
    cases = {s["civ"]: audit(s) for s in samples}
    if (len(samples) != len(cases) or set(cases) != set(source.PINS)
            or any(samples[0][k] != samples[1][k] for k in ("build", "control", "catalog"))
            or samples[0]["input_digest"] == samples[1]["input_digest"]):
        raise ValueError("expected paired civilization windows")
    return dict(schema=SCHEMA, training_eligible=False, unfinished=True, seconds=1800, hz=2, seed=11,
                layout="both", opening=samples[0]["build"], control=samples[0]["control"],
                catalog=samples[0]["catalog"], scripts=source.PINS, windows=cases)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs=2)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = collect([json.loads(p.read_bytes()) for p in args.inputs])
    if args.check:
        if data != json.loads(RECEIPT.read_bytes()):
            raise ValueError("different K production observations")
        print("Verified", digest(data))
    else:
        print(json.dumps(data, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
