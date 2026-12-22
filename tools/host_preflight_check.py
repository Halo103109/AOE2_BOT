"""Referee-only PER/XS shape checks on the programs actually compiled for each seat."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_match_check as multi, host_progress_check as progress


SCHEMA = "ab.host.preflight.v1"
RECEIPT = multi.RECEIPT.with_name("host-preflight.json")
CASES = {
    "k-official": multi.CASES["k-official"],
    "core-immortal": multi.CASES["core-immortal"],
    "rehoboam-official": multi.Case((None, None), ("rehoboam180k", "official")),
    "four": multi.CASES["four"],
    "four-core": multi.Case((1, 2, 1, 2), ("official", "core060", "mirror010f", "rehoboam180k")),
    "manual": multi.CASES["manual"],
}


def inspect_case(case, catalog, book, *, releases, game):
    m = multi.for_layout(case, catalog, book, releases=releases, game=game)
    results = {}
    for seat, name in enumerate(case.scripts, 1):
        if name is None:
            continue
        data = m.preflight(seat)
        counts = data.pop("operations")
        data.update(sample=name, signatures=len(counts), references=sum(counts.values()),
                    counts_sha256=multi.startup.digest(counts))
        if m.operation_counts(seat):
            raise RuntimeError("preflight executed a script")
        results[str(seat)] = data
    return dict(seats=results, teams=list(case.teams), scanned_ticks=m.turn.tick)


def packet(samples):
    return dict(schema=SCHEMA, static_only=True, training_eligible=False,
                samples=samples, samples_sha256=multi.startup.digest(samples))


def verify(ref, actual):
    samples = ref.get("samples", {})
    if not actual or ref != packet(samples) or set(samples) != set(CASES):
        raise ValueError("invalid preflight receipt")
    for key, row in actual.items():
        if key not in CASES or samples[key] != row:
            raise ValueError(f"preflight changed: {key}")
        case = CASES[key]
        names = {str(i): name for i, name in enumerate(case.scripts, 1) if name is not None}
        if (row["scanned_ticks"] != 0 or row["teams"] != list(case.teams)
                or {s: d["sample"] for s, d in row["seats"].items()} != names):
            raise ValueError(f"unexpected roster or non-static receipt: {key}")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", required=True, type=Path)
    p.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    p.add_argument("--releases", type=Path)
    p.add_argument("--game", type=Path)
    p.add_argument("--case", choices=CASES, action="append")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    multi.startup.use_sim(args.sim)
    catalog, base = progress.profile(args.profiles)
    book = dict(base, systems=dict(base["systems"], incoming={}, aid={}))
    rows = {key: inspect_case(CASES[key], catalog, book, releases=args.releases, game=args.game)
            for key in dict.fromkeys(args.case or CASES)}
    if args.check:
        verify(json.loads(RECEIPT.read_bytes()), rows)
        print("Verified", len(rows), "preflight cases", multi.startup.digest(rows))
    else:
        print(json.dumps(packet(rows), sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
