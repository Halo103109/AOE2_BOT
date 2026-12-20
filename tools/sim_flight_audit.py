"""Compare the frozen landing experiment before and after correcting the shot clock."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from tools.sim_landing_report import verify_trace

KERNEL = {
    "prior": "b121fa0467261dd50c35fcc9c44a10ac1a552045a95bcd3c7320189b80f49a91",
    "release": "809e687f6e6367975d3dc572954eb53f9c0b1832da7afd922663c36219cf12cb",
}
PROFILES = {
    "reference": "f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4",
    "imperial": "ca2769c22bcd3995a75a60fc0bf3976955d19617fb7c5658d77db8172b15f052",
}
SETTINGS = ("stage", "seed", "direction", "posture", "castle", "scout", "escort",
            "wave", "support", "snapshot", "arm")


def read(root, version, profile):
    folder = root / f"{version}-{profile}"
    metadata = (folder / "report.json").read_text(encoding="utf8")
    report = json.loads(metadata)
    if (report["split"] != "panel" or report["kernel_sha256"] != KERNEL[version] or
            report["rule_fingerprint"] != PROFILES[profile]):
        raise ValueError(f"unexpected kernel, panel or profile in {folder}")
    verify_trace(folder.with_suffix(".jsonl.gz"), metadata)
    rows = {}
    for stage, expected in (("landing", 128), ("shore", 512)):
        table = (folder / (stage + ".csv")).read_text(encoding="utf8")
        if sha256(table.encode()).hexdigest() != report[stage]["sha256"]:
            raise ValueError("changed table")
        rows[stage] = list(csv.DictReader(StringIO(table)))
        if len(rows[stage]) != expected:
            raise ValueError("missing branches")
    return report, rows


def differences(before, after):
    def keys(rows):
        return [tuple(row[k] for k in SETTINGS) for row in rows]
    pairs = keys(before)
    if len(set(pairs)) != len(pairs) or keys(after) != pairs:
        raise ValueError("different order, duplicated branch or unmatched initial states")
    return dict(branches=len(pairs), changed=sum(a != b for a, b in zip(before, after)),
                by_column=dict(Counter(k for a, b in zip(before, after) for k in a if a[k] != b[k])))


def totals(rows, fields):
    return {k: sum(int(row[k]) for row in rows) for k in fields.split()}


def compare(root, profile):
    docs, data = {}, {}
    for version in KERNEL:
        docs[version], data[version] = read(root, version, profile)
    if any(docs["prior"][k] != docs["release"][k] for k in ("version", "seeds", "source")):
        raise ValueError("changed protocol, scripts or seeds")
    diff = {name: differences(data["prior"][name], data["release"][name])
            for name in ("landing", "shore")}
    counts = {}
    for version, rows in data.items():
        interception = {}
        for wave in ("feint", "rapid", "delayed", "rally"):
            group = [r for r in rows["landing"] if r["arm"] == "block" and r["wave"] == wave]
            if len(group) != 8:
                raise ValueError("incomplete interception group")
            interception[wave] = dict(
                branches=len(group), positive_carrier_loss=sum(int(r["carrier_lost"]) > 0 for r in group),
                **totals(group, "ship_shots ship_hits second_landed transport_losses"))
        counts[version] = dict(
            block=interception, shore=totals(rows["shore"],
            "defense_hits gun_down main_down main_hp_lost defender_ships_lost"),
            rows={k: docs[version][k]["sha256"] for k in ("shore", "landing")},
            referee=docs[version]["referee_jsonl"])
    return dict(rules=PROFILES[profile], source=docs["prior"]["source"], seeds=docs["prior"]["seeds"],
                differences=diff, totals=counts)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    payload = dict(schema="sim.flight.v1", native_trials=0, calibrated=False, kernels=KERNEL,
                   profiles={name: compare(args.directory, name) for name in PROFILES})
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
