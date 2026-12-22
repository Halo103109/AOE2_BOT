"""Compare three matched engine revisions on the same private 30-minute window."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_window_check as history


RECEIPT = history.RECEIPT.with_name("host-workers.json")
SCHEMA = "ab.host.workers.v1"
CASE = "rehoboam-official"
VERSIONS = ("1a1330bc71d2d756031a4a57b184dbd6f223ae8b",
            "e66b188fb6c48ee5ce2bfb1b8ffb1d2641d7f353",
            "aebd801b57fb67700f405d554641c0110c57bb90")


def worker(seat, state):
    snapshot = state["snapshots"]["3600"]
    h = state["host"]
    accepted = h["accepted"]
    return dict(workers=seat["villagers"], last=snapshot["workers"],
                outside=seat["idle_outside_seconds"], cargo=seat["idle_with_cargo_seconds"],
                sheltered=seat["sheltered_seconds"], total=seat["worker_seconds"],
                delivered=h["delivered"],
                accepted={k: accepted.get(k, 0) for k in (
                    "gather", "idle", "helper/gather", "helper/idle", "manager/gather", "manager/idle")},
                first_age={k: t for k, t in seat["first_ticks"].items() if k.startswith("reached_age/")},
                trained=seat["trained"], shelter=seat["shelter"], inside=seat["ending_inside"])


def collect(inputs):
    old = json.loads(history.RECEIPT.read_bytes())["samples"][CASE]
    scripts = {k: s["script"] for k, s in old["seats"].items()}
    windows = []
    last, identity = None, None
    for revision, data in zip(VERSIONS, inputs, strict=True):
        samples = data.get("samples", {})
        if data != history.source.packet(samples) or set(samples) != {CASE}:
            raise ValueError("expected a single intact development observation")
        raw = samples[CASE]
        row = history.compact(CASE, raw)
        identity = identity or row["input_digest"]
        if (row["input_digest"] != identity or any(
                seat["script"] != scripts[k] for k, seat in row["seats"].items())):
            raise ValueError("mismatched scripts or world")
        seats, changed = {}, {}
        for k, seat in row["seats"].items():
            current = raw["seats"][k]
            seats[k] = worker(seat, current)
            if last:
                before = last["seats"][k]["snapshots"]
                if before.keys() != current["snapshots"].keys():
                    raise ValueError("different observation intervals")
                changed[k] = min((int(t) for t, v in before.items() if v != current["snapshots"][t]),
                                 default=None)
        windows.append(dict(sim=revision, raw_digest=row["raw_digest"], session=row["session_digest"],
                            first_changed_sample_tick=changed, seats=seats))
        last = raw
    result = dict(schema=SCHEMA, case=CASE, scripts=scripts, input_digest=identity, windows=windows,
                  hz=2, seed=11, seconds=1800, unfinished=True, training_eligible=False)
    check(result)
    return result


def check(summary):
    rows = summary["windows"]
    if (summary["schema"] != SCHEMA or summary["case"] != CASE or summary["unfinished"] is not True
            or summary["training_eligible"] is not False or (summary["hz"], summary["seed"],
                                                            summary["seconds"]) != (2, 11, 1800)
            or tuple(r["sim"] for r in rows) != VERSIONS or len({r["session"] for r in rows}) != 3):
        raise ValueError("unexpected worker comparison")
    for r in rows:
        if set(r["seats"]) != {"1", "2"}:
            raise ValueError("missing seat")
        for seat in r["seats"].values():
            if (sum(seat["last"].values()) != seat["workers"]
                    or not 0 <= seat["inside"] <= seat["workers"]
                    or min(seat[k] for k in ("outside", "cargo", "sheltered")) < 0
                    or sum(seat[k] for k in ("outside", "cargo", "sheltered")) > seat["total"]):
                raise ValueError("incoherent worker counts")
    if ([r["seats"]["1"]["accepted"]["helper/idle"] for r in rows] != [30, 0, 0]
            or rows[1]["first_changed_sample_tick"] != {"1": 3600, "2": 3600}):
        raise ValueError("different helper baseline")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("observations", nargs=3, type=Path, help="baseline, zero shares, then field dispatch")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = collect([json.loads(path.read_bytes()) for path in args.observations])
    if args.check:
        if result != json.loads(RECEIPT.read_bytes()):
            raise ValueError("worker observations changed")
        print("Verified", history.digest(result))
    else:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
