"""Re-time an already verified team game with direction and backend interleaved."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from platform import machine, python_version, system
from statistics import median
from time import perf_counter

from sim import native_check, native_join
from sim.native import use_native
from sim.rules import digest

EXPECTED = Path(__file__).resolve().parents[1] / "experiments/sim-completeness/native-combined-v1.json"
# A four-treatment Williams design. Each treatment occurs once at each position
# in one block. Every ordered pair of different treatments occurs once as neighbors.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def run(path, reference_path=EXPECTED):
    expected = native_join.join_files([reference_path])
    if not expected["combined"]:
        raise ValueError("verify the full combined profile first")
    path = path.resolve(strict=True)
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected["library_sha256"]:
        raise ValueError("use the trusted release library from the verified run")
    configured = native_check.inputs(True)
    if (configured["rules"].fingerprint != expected["match_rules"] or
            digest(configured["book"]) != expected["openings"]):
        raise ValueError("input profile changed")
    reference = {r["reverse"]: r for r in expected["cases"] if r["case"] == "team"}
    game = native_check.cases()["team"]
    seed = expected["seed"]
    results = []
    for i, sequence in enumerate(((0, 1, 2, 3), *ORDERS, *reversed(ORDERS))):
        for treatment in sequence:
            rev, native = bool(treatment & 2), bool(treatment & 1)
            row = reference[rev]
            with (use_native(path) if native else nullcontext()) as library:
                start = perf_counter()
                result = native_check.run_once(game, seed, rev, None, configured)
                elapsed = perf_counter() - start
                if native and library.calls != row["calls"]:
                    raise AssertionError("different native calls")
            if result != (row["ticks"], row["final"], row["summary"]):
                raise AssertionError("different simulation")
            if i:
                results.append(dict(round=i, reverse=rev, native=native, seconds=elapsed))
        print("checked", i, flush=True)

    stats = []
    for rev in (False, True):
        by_mode = [median(x["seconds"] for x in results if x["reverse"] == rev and x["native"] == mode)
                   for mode in (False, True)]
        stats.append(dict(reverse=rev, python=by_mode[0], native=by_mode[1],
                          speedup=by_mode[0] / by_mode[1]))
    return dict(schema="sim.paired_timing.v1", reference=digest(expected), platform=system(),
                python=python_version(), machine=machine(), game="team", seed=seed,
                warmup_per_treatment=1, samples=results, medians=stats)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("library", type=Path)
    cli.add_argument("--reference", type=Path, default=EXPECTED, help="verified --combined --mirror report")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("choose an unused path")
    outcome = run(args.library, args.reference)
    with args.output.open("x", encoding="utf8", newline="\n") as target:
        json.dump(outcome, target, indent=2, allow_nan=False, sort_keys=True)
        target.write("\n")
    print(json.dumps(outcome["medians"]))


if __name__ == "__main__":
    main()
