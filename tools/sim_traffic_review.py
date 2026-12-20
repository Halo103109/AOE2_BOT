"""Post-study re-score of frozen worker predictions after changing only soft contacts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from tools import sim_traffic as lab
from training.worker_clone import evaluation as ev

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = lab.PROTOCOL.with_name("results-v1.json")
COMPARISON = lab.PROTOCOL.with_name("rescore-v1.json")


def read_pair(parent, folder):
    traces = lab.inputs(parent, lab.protocol())
    data = json.loads((folder / "summary.json").read_bytes())
    if data != json.loads(SUMMARY.read_bytes()):
        raise ValueError("unrecognized traffic report")
    metrics = json.loads((folder / "details.json").read_bytes())
    actual = lab.summarize(metrics, len(traces))
    if any(data[k] != v for k, v in actual.items()):
        raise ValueError("missing or edited traffic rows")
    receipts = {}
    for (name, pin), row in zip(traces, metrics, strict=True):
        body = decompress((folder / Path(name).name).read_bytes())
        if sha256(body).hexdigest() != row["sha256"]:
            raise ValueError("changed trajectory")
        raw = json.loads(body)
        if raw["parent"] != pin or len(raw["trials"]) != 2:
            raise ValueError("changed pairing")
        left, right = raw["trials"]
        item = {}
        for arm in ("base", "change"):
            if left[arm]["delivered"] != right[arm]["delivered"] or left[arm]["metrics"] != row[arm]:
                raise ValueError("unreconciled deliveries")
            item[arm] = ev.expand(left[arm]["delivered"])
        key = Path(name).name.removesuffix(".json.gz")
        if key in receipts:
            raise ValueError("duplicate physical trial")
        receipts[key] = item
    return receipts


def score(records, receipts, arm):
    labels, scored = [], []
    for item in records:
        r = ev.Label(ev.State(**item["label"]["state"]), tuple(item["label"]["counts"]))
        labels.append(r)
        delivered = {k: receipts[v][arm] for k, v in item["trace"].items()}
        rates = {}
        for key in ev.METHODS:
            n = ev.jobs(item["choices"][key], r.counts)
            rates[key] = dict(
                changes=n,
                fraction=n / r.state.villagers,
                exact=int(n == 0),
                delivery=ev.mix(delivered[key], delivered["teacher"]),
            )
        if arm == "base" and rates != item["scores"]:
            raise ValueError("old score does not match the archived row")
        scored.append(dict(label=asdict(r), scores=rates))
    return ev.aggregate(labels, scored)


def evaluate(parent, folder):
    receipts = read_pair(parent, folder)
    files = json.loads((parent / "manifest.json").read_bytes())["files"]
    tests = json.loads((parent / "report.json").read_bytes())["tests"]
    out = {}
    used = set()
    for split in ("context", "book"):
        file = split + ".json"
        body = (parent / file).read_bytes()
        if sha256(body).hexdigest() != files[file]:
            raise ValueError("predictions changed")
        rows = json.loads(body)["predictions"]
        used.update(name for row in rows for name in row["trace"].values())
        arms = {arm: score(rows, receipts, arm) for arm in ("base", "change")}
        if arms["base"] != tests[split]["pooled"]:
            raise ValueError("old scores differ from the published run")
        out[split] = {
            arm: {k: result["delivery"] for k, result in rates["methods"].items()}
            for arm, rates in arms.items()
        }
    if used != set(receipts):
        raise ValueError("unused trace")
    return dict(
        schema="traffic.rescore.v1",
        post_hoc=True,
        native_trials=0,
        training_updates=0,
        traffic_rows=json.loads(SUMMARY.read_bytes())["rows_sha256"],
        groups=len(receipts),
        delivery_distance=out,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "build/study-inputs/worker-clone-01")
    p.add_argument("--traffic", type=Path, default=ROOT / "build/study-inputs/traffic-v1")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    actual = evaluate(a.source, a.traffic)
    if a.check and actual != json.loads(COMPARISON.read_bytes()):
        raise ValueError("comparison differs")
    print(json.dumps(actual, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
