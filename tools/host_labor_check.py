"""Cross a moving herd with one optional idle labor pass, using fixed local scripts."""
from __future__ import annotations

from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import sys

from tools import host_opening_check as startup, host_world_check as economy

SCHEMA = "ab.host.labor.v1"
RECEIPT = economy.RECEIPT.with_name("host-labor.json")
SEEDS = (11, 29)
# (enable controllable animals, run idle allocation between two PER scans)
CASES = {"baseline": (False, False), "herd": (True, False),
         "interval": (False, True), "both": (True, True)}
LIVESTOCK = {"speed": 0.7, "capture_radius": 7}
SAMPLE = "mirror010f"


def scenario(original, key):
    book = deepcopy(original)
    active, between = CASES[key]
    if "livestock" in book["systems"] or "herd" not in book["site_sources"]:
        raise ValueError("requires fixed, typed and immobile herd sites")
    if active:
        book["systems"]["livestock"] = dict(LIVESTOCK)
    return book, between


def summarize(result):
    if (result["fixture"] != "one-active-seat" or result["training_eligible"] is not False
            or not result["allow_approximate"] or not result["auto_gather"]
            or result["resource_order"] != ["food", "wood", "gold", "stone"]
            or "harvest_drawn_by_source" not in result):
        raise ValueError("unexpected probe or missing harvest ledger")
    columns = ("ok", "error", "strict_first_stop", "seed", "seconds", "end_tick", "scans",
               "steps", "opening_digest", "order_digest", "digest", "engine_rules",
               "initial_stock", "final_stock", "worker_observations", "accepted", "blocked",
               "rejected", "livestock_orders", "livestock_prepared", "harvest_drawn_by_source")
    summary = {key: result[key] for key in columns if key in result}
    return dict(summary, report_sha256=startup.digest(result), training_eligible=False,
                between_scans=result.get("between_scans", False),
                finished_villagers=sum(row["event"] == "trained" and row["item"] == "villager"
                                       for row in result["completed"]),
                collected_food=result["accounts"].get("collected", [0])[0],
                delivered_food=result["accounts"].get("delivered", [0])[0])


def verify(receipt, results):
    expected = {f"{seed}/{case}" for seed in SEEDS for case in CASES}
    samples = receipt.get("samples", {})
    if (receipt.get("schema") != SCHEMA or receipt.get("script") != SAMPLE
            or set(samples) != expected or not results or receipt.get("livestock") != LIVESTOCK
            or startup.digest(samples) != receipt.get("samples_sha256")):
        raise ValueError("wrong labor comparison or modified digest")
    for key, result in results.items():
        if result.get("training_eligible") is not False or result != samples.get(key):
            raise ValueError(f"labor comparison changed: {key}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True, type=Path)
    parser.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    parser.add_argument("--game", type=Path)
    parser.add_argument("--releases", type=Path)
    parser.add_argument("--sample", choices=startup.OPENINGS, default=SAMPLE)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check and (args.sample != SAMPLE or set(args.seed or ()) - set(SEEDS)):
        parser.error("--check requires a frozen sample and seed")
    match = startup.use_sim(args.sim)
    catalog, base = economy.profile(args.profiles)
    cfg = match.Match(cap=100, limit_s=economy.DURATION+1, civs=("britons", ""))
    script = startup.expand(args.sample, cfg, releases=args.releases, game=args.game)
    samples = {}
    for seed in dict.fromkeys(args.seed or SEEDS):
        for key in dict.fromkeys(args.case or CASES):
            name = f"{seed}/{key}"
            book, between = scenario(base, key)
            row = summarize(economy.run(script, cfg, catalog, book, seed=seed, between_scans=between))
            samples[name] = row
            print(name, row["scans"], "scans", row["delivered_food"], "food in stockpile",
                  file=sys.stderr, flush=True)
    if args.check:
        verify(json.loads(RECEIPT.read_bytes()), samples)
        print("Verified", len(samples), "labor fixtures", startup.digest(samples))
    else:
        print(json.dumps(dict(schema=SCHEMA, script=args.sample, livestock=LIVESTOCK,
                              samples=samples, samples_sha256=startup.digest(samples)),
                         sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False))
    return int(not all(s["ok"] for s in samples.values()))


if __name__ == "__main__":
    raise SystemExit(main())
