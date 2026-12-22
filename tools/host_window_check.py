"""Condense transactional windows from private runs. No league, rewards or training."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_development_check as source


SCHEMA = "ab.host.windows.v1"
RECEIPT = source.RECEIPT.with_name("host-windows.json")
digest = source.multi.startup.digest


def compact(key, run):
    if (key not in source.CASES or run.get("training_eligible") is not False
            or run["status"] != "running" or run["failure"] is not None or run["manual_empty"]
            or run["finished_window"] is not True or run["tick"] != 2*source.WINDOW
            or run["seconds"] != source.WINDOW or run["hz"] != 2 or run["seed"] != 11
            or set(run["seats"]) != {"1", "2"}):
        raise ValueError(f"incomplete or unexpected observation window {key}")
    out = dict(input_digest=run["input_digest"], session_digest=run["session_digest"],
               report_sha256=run["report_sha256"], raw_digest=digest(run), seats={})
    for pos, name in enumerate(source.CASES[key].scripts, 1):
        row = run["seats"][str(pos)]
        h, t = row["host"], row["timing"]
        last = row["snapshots"][str(run["tick"])]
        if (row["sample"] != name or h["scans"] != source.WINDOW or h["manager_passes"] != source.WINDOW
                or t["readings"] != source.WINDOW or last["used"] != h["population"]
                or h["stock"] != last["stock"] or not h["completed"].get("trained/villager")
                or "shelter" not in row or not h["approximation_tags"]):
            raise ValueError("unexpected roster, cadence or missing worker evidence")
        traffic = row["shelter"]
        left = (traffic["boarded"] + traffic["recruited_inside"]
                - traffic["exited"] - traffic["lost_inside"])
        if not (0 <= left <= traffic["inside_peak"] and 0 <= traffic["exited_to_resource"] <= traffic["exited"]
                and 0 <= t["sheltered"] <= t["total_workers"]
                and min(t["idle_outside"], t["return_idle"]) >= 0
                and t["sheltered"] + t["idle_outside"] + t["return_idle"] <= t["total_workers"]):
            raise ValueError("inconsistent building occupancy ledger")
        out["seats"][str(pos)] = dict(
            name=name, script=h["script"], scans=h["scans"], manager_passes=h["manager_passes"],
            xs_calls=h["calls"], final_age=last["age"], population=last["used"],
            villagers=last["finished"].get("villager", 0), workers=last["workers"],
            trained={k.split("/", 1)[1]: v for k, v in h["completed"].items() if k.startswith("trained/")},
            built={k.split("/", 1)[1]: v for k, v in h["completed"].items() if k.startswith("constructed/")},
            removed=row["removed"],
            first_ticks={k: v for k, v in sorted(row["events"].items()) if k.startswith("reached_age/")
                         or k in ("contact", "observed/range", "train/archer", "attack")},
            shelter=traffic, ending_inside=left, sheltered_seconds=t["sheltered"],
            idle_outside_seconds=t["idle_outside"], idle_with_cargo_seconds=t["return_idle"],
            worker_seconds=t["total_workers"], idle_at_1500=row["snapshots"]["3000"]["workers"].get("idle", 0),
            direct_attacks=h["accepted"].get("attack", 0),
            xs_requests=row["operations"]["xs-script-call"], tags=h["approximation_tags"])
    return out


def collect(inputs):
    samples, shared, scripts = {}, None, {}
    for data in inputs:
        raw = data.get("samples", {})
        if not raw or data != source.packet(raw):
            raise ValueError("expected intact host development samples")
        for key, run in raw.items():
            if key in samples:
                raise ValueError("duplicate case")
            row = compact(key, run)
            shared = shared or run["control"]
            if (run["control"] != shared or shared["herd_food"] != [676, 676]
                    or shared["offsets"] != source.progress.OFFSETS):
                raise ValueError("different terrain or herd inputs")
            for seat in row["seats"].values():
                if scripts.setdefault(seat["name"], seat["script"]) != seat["script"]:
                    raise ValueError("mixed revisions of one script")
            samples[key] = row
    if set(samples) != set(source.CASES):
        raise ValueError("expected all three windows")
    return dict(schema=SCHEMA, training_eligible=False, unfinished=True, hz=2,
                seconds=source.WINDOW, seed=11, control=shared, samples=samples,
                samples_sha256=digest(samples))


def verify(summary):
    if (summary["schema"] != SCHEMA or summary["training_eligible"] is not False
            or summary["unfinished"] is not True or summary["seconds"] != source.WINDOW
            or summary["hz"] != 2 or summary["seed"] != 11 or set(summary["samples"]) != set(source.CASES)
            or summary["control"]["herd_food"] != [676, 676]
            or summary["control"]["offsets"] != source.progress.OFFSETS
            or summary["samples_sha256"] != digest(summary["samples"])):
        raise ValueError("invalid or incomplete summary")
    for key, run in summary["samples"].items():
        if set(run["seats"]) != {"1", "2"}:
            raise ValueError("unexpected seat count")
        for i, expected in enumerate(source.CASES[key].scripts, 1):
            row = run["seats"][str(i)]
            events, traffic = row["first_ticks"], row["shelter"]
            inside = (traffic["boarded"] + traffic["recruited_inside"]
                      - traffic["exited"] - traffic["lost_inside"])
            if (sum(row["workers"].values()) != row["villagers"] or row["ending_inside"] != inside
                    or not 0 <= inside <= traffic["inside_peak"]
                    or not 0 <= traffic["exited_to_resource"] <= traffic["exited"]
                    or row["idle_outside_seconds"] + row["idle_with_cargo_seconds"]
                    + row["sheltered_seconds"] > row["worker_seconds"]):
                raise ValueError("invalid population or worker observations")
            if (row["name"] != expected or row["scans"] != source.WINDOW
                    or row["manager_passes"] != source.WINDOW or not row["tags"]
                    or row["final_age"] < 3 or not 0 < events.get("reached_age/2", 0)
                    < events.get("reached_age/3", 0) <= 2*source.WINDOW):
                raise ValueError("expected both age advances and disclosed approximations")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = collect([json.loads(path.read_bytes()) for path in args.runs])
    if args.check:
        verify(data)
        if data != json.loads(RECEIPT.read_bytes()):
            raise ValueError("window summary changed")
        print("Verified three windows, still in progress at the cutoff", data["samples_sha256"])
    else:
        print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
