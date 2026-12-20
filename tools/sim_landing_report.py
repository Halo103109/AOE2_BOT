"""Run and reproduce the SEA-04/05 paired measurements with optional local referee traces."""
import argparse
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean
import sys


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments/landing"
WORK = ROOT / "build/study-inputs/landing-v1"
PLAN = json.loads((DATA/"protocol-v1.json").read_text(encoding="utf8"))
STAGES = ("shore", "landing")


def digest(path):
    return sha256(path.read_text(encoding="utf8").encode()).hexdigest()


def kernel_digest(path):
    names = ("__init__.py", "world.py", "combat.py", "economy.py", "rules.py", "map.py", "model.py",
             "reference.json")
    hashes = {name: digest(path/name) for name in names}
    return sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def pinned():
    """Opt into a specific locally archived sim only after checking its normalized files."""
    path = WORK / ("core-" + PLAN["kernel_commit"][:7])
    if kernel_digest(path/"sim") != PLAN["kernel_sha256"]:
        raise ValueError("wrong pinned kernel")
    if "sim" in sys.modules:
        raise ValueError("start a fresh process to choose the pinned kernel")
    sys.path.insert(0, str(path))


def csv_text(rows):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def stats(stage, rows, **filters):
    selected = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    result, snapshots = {}, None
    fields = ("main_down gun_down escort_losses defender_ships_lost militia_trained "
              "no_queue_s new_wood interruption_cost main_hits in_range_s defense_hits" if stage == "shore" else
              "pikes_lost naval_damage_to_pikes defenders_exposed second_landed leaked "
              "base_hp_lost base_down carrier_lost ship_shots ship_hits reserve_losses")
    for arm in PLAN[stage]["arms"]:
        sample = [r for r in selected if r["arm"] == arm]
        keys = {(r["seed"], r["direction"], r["posture"], r["castle"], r["scout"],
                 r["escort"], r["wave"], r["support"], r["snapshot"]) for r in sample}
        if not sample or len(sample) != len(keys) or (snapshots is not None and snapshots != keys):
            raise ValueError("unpaired or duplicate snapshot")
        snapshots = keys
        result[arm] = {k: round(mean(r[k] for r in sample), 4) for k in fields.split()}
    return dict(filters=filters, pairs=len(snapshots), means=result)


def summary(stage, rows):
    if stage == "shore":
        slices = [stats(stage, rows, posture=arm) for arm in PLAN[stage]["posture"]]
        for flag in ("castle", "escort", "scout"):
            for state in (False, True):
                slices.append(stats(stage, rows, posture="close" if flag == "castle" else "offshore",
                                    **{flag: state}))
    else:
        slices = [stats(stage, rows, wave=wave, support=support)
                  for wave in PLAN[stage]["departure_s"] for support in (False, True)]
    return dict(branches=len(rows), groups=slices)


def simulate(split, rules, trace_file=None):
    import sim
    from tools.sim_landing import run

    kernel = Path(sim.__file__).parent
    files = ("experiments/landing/protocol-v1.json", "tools/sim_landing.py",
             "tools/sim_landing_control.py", "tools/sim_landing_report.py")
    source = {k: digest(ROOT/k) for k in files}
    fingerprint = kernel_digest(kernel)
    payload = dict(version=PLAN["version"], split=split, seeds=PLAN[split], source=source,
                   kernel_sha256=fingerprint, kernel_commit=(PLAN["kernel_commit"] if
                   fingerprint == PLAN["kernel_sha256"] else None), profile=rules.label,
                   rule_fingerprint=rules.fingerprint, evidence="uncalibrated simulator only")
    stream = sha256()
    records = 0

    def trace(record):
        nonlocal records
        line = (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
        if trace_file:
            trace_file.write(line)
        stream.update(line)
        records += 1

    result = {}
    for stage in STAGES:
        rows = list(run(stage, split, rules, trace=trace))
        data = csv_text(rows)
        result[stage + ".csv"] = data
        payload[stage] = dict(sha256=sha256(data.encode()).hexdigest(), **summary(stage, rows))
        print(stage, len(rows), "branches evaluated", flush=True)
    if kernel_digest(kernel) != fingerprint or any(digest(ROOT/k) != v for k, v in source.items()):
        raise ValueError("source changed during experiment")
    payload["referee_jsonl"] = dict(records=records, sha256=stream.hexdigest())
    result["report.json"] = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    return result


def verify_trace(path, report):
    expected = json.loads(report)["referee_jsonl"]
    digest_stream, count = sha256(), 0
    with gzip.open(path, "rb") as stream:
        for line in stream:
            digest_stream.update(line)
            count += 1
    if digest_stream.hexdigest() != expected["sha256"] or count != expected["records"]:
        raise ValueError("referee digest mismatch")


def save(folder, files, check):
    for name, content in files.items():
        path = folder/name
        if (check or path.exists()) and path.read_text(encoding="utf8") != content:
            raise ValueError(f"changed historical evidence: {name}")
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            if not (folder/name).exists():
                with (folder/name).open("x", encoding="utf8", newline="\n") as stream:
                    stream.write(content)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=("pilot", "panel"), default="pilot")
    cli.add_argument("--pinned", action="store_true")
    cli.add_argument("--rules", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--trace", type=Path, help="optional local *.jsonl.gz referee file inside build/")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.pinned:
        pinned()
    from sim import Rules

    rules = Rules.load(args.rules)
    path = args.trace
    if path and (not path.resolve().is_relative_to((ROOT/"build").resolve()) or
                 not path.name.endswith(".jsonl.gz")):
        cli.error("keep raw referee traces under build/ as *.jsonl.gz")
    if path and not path.exists() and not args.check:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
            files = simulate(args.split, rules, stream)
    else:
        files = simulate(args.split, rules)
    if path:
        verify_trace(path, files["report.json"])
    save(args.output, files, args.check)
    print(args.split, rules.fingerprint, json.loads(files["report.json"])["referee_jsonl"])


if __name__ == "__main__":
    main()
