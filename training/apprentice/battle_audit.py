"""Verify a local military teaching archive without evaluating any model on it."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from . import ambiguity, battle, battle_set, dataset, paired


def checked(root, stage):
    """Only byte checks on held rows. No final-set rewards, models or selection."""
    plan = json.loads((root / "plan.json").read_bytes())
    receipt = json.loads((root / "manifest.json").read_bytes())
    audit = json.loads((root / "audit.json").read_bytes())
    specs = battle_set.design(stage)
    expected = dataset.fingerprint(battle_set.SOURCES)
    if (plan["protocol"] != battle_set.PROTOCOL or plan["groups"] != specs
            or plan["sources"] != expected or plan["kind"] != "battle-" + stage
            or plan["simulator"] != dataset.check(dataset.PROJECT)["package_commit"]
            or dataset.digest(plan) != receipt["run"] or receipt["audit"] != dataset.digest(audit)
            or receipt["totals"] != audit["totals"] or not audit["ok"] or audit["warnings"]
            or receipt["excluded"] or len(receipt["groups"]) != len(specs)):
        raise ValueError("archive did not pass the current data protocol")
    for i, expected_hash in enumerate(receipt["groups"]):
        if sha256((root / "groups" / f"{i:05}.json").read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"inconsistent archive group {i}")
    for split in ("train", "validation", "final"):
        if sha256((root / (split + ".json")).read_bytes()).hexdigest() != receipt["splits"][split]["sha256"]:
            raise ValueError(f"inconsistent {split} panel")
    if stage == "pilot":
        return receipt
    rows = json.loads((root / "train.json").read_bytes())
    teachers = ambiguity.audit(rows)["topics"]
    for topic, item in teachers.items():
        item.pop("features")
        if item["conflicting_states"]:
            raise ValueError("inconsistent training demonstrations")
        item["labels"] = dict(Counter(r["label"] for r in rows if r["topic"] == topic))
    return dict(protocol=plan["protocol"], simulator=plan["simulator"], sources=plan["sources"],
                run=receipt["run"], splits=receipt["splits"], groups=dataset.digest(receipt["groups"]),
                audit=receipt["audit"], totals=receipt["totals"], excluded=receipt["excluded"],
                training=teachers, observation_overlap=audit["observation_overlap"]["by_pair"],
                rows={k: v["rows_by_split"] for k, v in audit["topics"].items()},
                mirrors=12 * len(specs))


def pilot_contrast(root):
    """Pure development comparison. Never accept a study directory as a pilot."""
    receipt = checked(root, "pilot")
    specs = battle_set.design("pilot")
    stats = {}
    for topic in battle.TOPICS:
        ids, demo, attack = [], [], []
        for i, spec in enumerate(specs):
            parts = dataset._read(root / "groups" / f"{i:05}.json", i, spec, receipt["run"])
            for part in parts:
                ev = part["evidence"]
                if part["row"]["topic"] != topic or "episode" not in ev:
                    continue
                ids.append(spec["group"])
                demo.append(ev["episode"]["outcome"])
                _, other = battle.play(topic, spec["index"], ev["variant"], battle.blind)
                attack.append(other["outcome"])
        if len(ids) != len(specs)*4:
            raise ValueError("missing comparison")
        stats[topic] = paired.compare(ids, demo, attack)
    return dict(run=receipt["run"], scope="pilot vs naive chase, per-layout mean delta", topics=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("pilot", type=Path)
    args = parser.parse_args()
    result = checked(args.study, "study")
    result["development"] = pilot_contrast(args.pilot)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
