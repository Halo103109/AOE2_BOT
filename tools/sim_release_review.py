"""Cross-check an offline release against three full acceptance panels and independent step traces.

Run from the same checkout as the release. Local raw reports are retained separately.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from sim import Rules, acceptance, batch, match
from sim.preflight import preflight
from sim.rules import digest
from tools import sim_bundle


PROFILES = {
    "standard": ("sim/standard.json", "sim/combined.json"),
    "catalog": ("build/sim-data/catalog-v1/match.rules.json", "build/sim-data/work-v1/catalog.json"),
    "work": ("build/sim-data/work-v1/match.rules.json", "build/sim-data/work-v1/combined.json"),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def reviewed(path):
    def unique(pairs):
        result = dict(pairs)
        check(len(result) == len(pairs), "duplicate key in source report")
        return result

    def number(value):
        n = float(value)
        check(isfinite(n), "non-finite value in source report")
        return n

    raw = path.read_bytes()
    parsed = json.loads(raw, parse_constant=number, parse_float=number, object_pairs_hook=unique)
    return parsed, sha256(raw).hexdigest()


def verify_trace(data, trial, row, other, default_plan):
    cfg = data["config"]
    same = ("terrain", "teams", "limit_s", "hz", "interval")
    plan = row["config"]
    strategies = plan["strategies"] or [default_plan] * len(plan["teams"])
    check(data["schema"] == "sim.mirror_probe.v1" and data["status"] == "matched"
          and data["divergence"] is None and cfg["seed"] == trial["seed"]
          and all(cfg[k] == plan[k] for k in same) and cfg["strategies"] == strategies
          and cfg["seconds"] is None and cfg["num_tol"] == 1e-9 and cfg["rules_fingerprint"] == trial["match_rules"]
          and cfg["openings_digest"] == trial["match_openings"], "trace scenario mismatch")
    # An equally long run can still be a different game. Bind each orientation
    # to a separate acceptance run by its start, end, and complete ordered event log.
    expected = [{k: r[k] for k in ("reverse", "initial", "final", "events")} for r in (row, other)]
    check(row["reverse"] is False and other["reverse"] is True
          and data.get("runs") == expected, "trace state or events do not match panel")
    check(data["ticks_checked"] == row["tick"] and data["time_s"] == row["seconds"]
          and 0 <= data["max_pos_error"] <= cfg["pos_tol"] == 1e-5, "partial or inaccurate trace")


def verify_panel(data, seed, key, rules_id, book_id):
    check(data["schema"] == "sim.acceptance.v1" and data["seed"] == seed
          and data["seconds"] == 4200 and data["full"] is True and data["mirror"] is True and data.get("strict_mirror") is True
          and data["custom_matches"] is (key != "standard") and data["workers"] >= 2,
          "incomplete or unexpected panel")
    check(type(data["seed"]) is int and type(data["workers"]) is int, "invalid seed or worker count")
    check((data["match_rules"], data["match_openings"]) == (rules_id, book_id), "wrong input files")
    rows = data["rows"]
    plans = [asdict(c) for c in acceptance.skirmishes(4200)]
    battles = ["land", "sea", "armies_2v1", "armies_squad_ffa3"]
    check(len(rows) == 2 * (len(plans) + len(battles)), "missing runs")
    for reverse in (False, True):
        block = [r for r in rows if r["reverse"] is reverse]
        names = [r["name"] for r in block if r["mode"] != "match"]
        regular = [r for r in block if r["mode"] == "match"]
        check(names == battles and digest([r["config"] for r in regular]) == digest(plans)
              and all(r["rules"] == rules_id for r in regular), "scenario coverage changed")
    for r in rows:
        outcome = r["reconciliation"]
        check(outcome["ok"] and outcome["state_ok"] and not outcome["errors"], "unreconciled run")
        check(r["status"] in ("timeout", "win", "draw") and (r["status"] == "win") == bool(r["winners"])
              and all(str(w) in r["players"] for w in r["winners"]), "invalid outcome")
        check(type(r["tick"]) is int and r["tick"] > 0 and all(
            type(value) is int and value >= 0 for value in r["counts"].values()), "invalid clock or event count")
        if r["mode"] == "match":
            cfg = r["config"]
            check(set(r["players"]) == {str(i + 1) for i in range(len(cfg["teams"]))}
                  and r["tick"] == cfg["hz"] * r["seconds"]
                  and r["seconds"] <= cfg["limit_s"]
                  and (r["status"] != "timeout" or r["seconds"] == cfg["limit_s"]),
                  "incomplete match or mismatched seats")
        check(all(type(x["count"]) is int and x["count"] > 0 for x in r["rejections"])
              and sum(x["count"] for x in r["rejections"]) == r["counts"].get("rejected", 0),
              "inconsistent rejection count")
        check(type(r["transport"]["voyages"]) is int and all(
            type(n) is int and n >= 0 for n in r["transport"]["outcomes"].values())
              and sum(r["transport"]["outcomes"].values()) == r["transport"]["voyages"],
              "passenger total mismatch")
    paired = list(acceptance.pairs(rows))
    observed = acceptance.coverage(rows)
    check(data["pairs"] == paired and all(p["equal"] for p in paired)
          and observed == data["observed"] and all(observed.values()), "failed mirror or coverage")
    groups = data["batch"]
    jobs = {j["id"] for j in batch.benchmark_jobs()}
    same = dict(job=True, outcome=True, report=True, rules=True, state=True, trajectory=True)
    check(groups["all_match"] and groups["counts"] == {"match": len(jobs)}
          and {r["id"] for r in groups["rows"]} == jobs and len(groups["rows"]) == len(jobs)
          and all(r["status"] == "match" and r["same"] == same
                  and not any(r[k] for k in ("hp_error", "stock_error", "tick_error"))
                  for r in groups["rows"]), "batch mismatch")
    check(not data["accounting_errors"] and data["ok"], "panel reported failure")


def first_turn(rules, opening, case):
    """Check the two inactive hooks by actual behavior with an unchanged controller."""
    from sim.economy import audit

    civ, plans = case["civ"], case["strategies"]
    cfg = match.Match(teams=(None, None), strategies=tuple(plans), terrain=case["terrain"],
                      limit_s=3, hz=2, interval=3, civs=(civ, civ) if civ else ())
    world, bots = match.setup(cfg, seed=0, rules=rules, book=opening, trace=True)
    commands = {k: tuple(bot(world.observe(k))) for k, bot in bots.items()}
    receipts = world.advance(commands, until=cfg.interval)
    audit(world)
    check(not any(reason for _, _, reason in receipts), "rejected opening command")
    check([len(commands[k]) for k in sorted(commands)] == case["orders"]
          and world.tick == case["ticks"], "preflight and opening differ")
    return dict(commands={k: [asdict(o) for o in v] for k, v in commands.items()},
                count=sum(map(len, commands.values())), receipts=receipts, events=digest(world.events))


def starters(rules, opening, *, previous=None):
    """Re-run all civilization starts on each map. Never publish raw local rule entries."""
    data = preflight(rules, opening, seed=0)
    check(data["ok"] and data["rules_fingerprint"] == rules.fingerprint
          and data["openings_fingerprint"] == digest(opening), "incompatible pair")
    expected = {(civ, terrain) for civ in (list(rules.civilizations) or [""]) for terrain in match.TERRAINS}
    cases = data["checks"]
    check(expected == {(r["civ"], r["terrain"]) for r in cases}
          and all(r["ok"] and r["ticks"] and sum(r["orders"]) for r in cases),
          "missing opening coverage")
    summary = dict(seed=0, cases=len(cases), map_civ_pairs=len(expected), checks=digest(cases),
                   commands=sum(sum(row["orders"]) for row in cases))
    if previous is not None:
        records = []
        for i, case in enumerate(cases):
            a = first_turn(rules, previous, case)
            b = first_turn(rules, opening, case)
            check(a == b, "removing inactive hooks changed a recorded opening")
            records.append([i, a["count"], digest(a)])
        summary.update(previous=digest(previous), paired_commands=digest(records))
    return summary


def verify_controls(data, seed):
    """Recreate the manual seats and battles once, then reuse the reference across profiles."""
    check(data["seat_test_rules"] == acceptance.inputs()["rules"].fingerprint,
          "manual controller rules changed")
    check(digest(data["external"]) == digest(acceptance.seats(seed)), "manual seats did not replay")
    reference = [row for reverse in (False, True) for row in acceptance.battles(seed, reverse)]
    check(digest([row for row in data["rows"] if row["mode"] != "match"]) == digest(reference),
          "battle controls did not replay")


def native_results(folder, stage, root=Path(".")):
    """Rejoin complete, independently saved native validation shards without loading a DLL."""
    from sim import native_join

    results = {}
    common = None
    for key in ("reference", *PROFILES):
        stem = f"{stage}-{key}"
        args = {}
        if key in ("catalog", "work"):
            rules, book = PROFILES[key]
            args = dict(rules=root / rules, openings=root / book)
        parts = [reviewed(folder / f"{stem}-{part}.json") for part in ("a", "b")]
        joined = native_join.join_reports([doc for doc, _ in parts], **args)
        saved, report_id = reviewed(folder / f"{stem}-full.json")
        check(digest(joined) == digest(saved), "native shard union differs from saved report")
        check(joined["seed"] == 77 and joined["repeats"] == 0
              and joined["combined"] is (key == "standard"), "unexpected native check settings")
        rows = joined["cases"]
        controls = [r for r in rows if r["case"] in ("choke", "fleet", "mixed")]
        identity = dict(library=joined["library_sha256"], python=joined["python"],
                        controls=digest(controls), settings=digest([r["settings"] for r in rows]))
        check(len(controls) == 6 and len(rows) == 16 and common in (None, identity),
              "native cross-profile controls changed")
        common = identity
        results[key] = dict(rules=joined["match_rules"], openings=joined["openings"],
                            directions=len(rows), ticks=sum(r["ticks"] for r in rows),
                            session_ticks=joined["session"]["ticks"], calls=joined["counts"],
                            trajectories=digest([r["trace"] for r in rows]),
                            shards=[h for _, h in parts], source_report=report_id)
    return dict(shared=common, profiles=results)


def join_native(report, folder, stage):
    native = native_results(folder, stage)
    for key, panel in report["panels"].items():
        result = native["profiles"][key]
        check((panel["match_rules"], panel["match_openings"]) == (result["rules"], result["openings"]),
              "native and acceptance inputs do not match")
    report["native"] = native


def check_package(archive):
    package = sim_bundle.check_bundle(archive)
    check(package["ok"] and not package["tracked_changes"], "release must be clean")
    return package


def record_traces(key, folder, stage, seed, indexes=None, root=Path(".")):
    """Re-run both orientations one tick at a time on the identical source checkout."""
    from tools.sim_mirror_probe import probe_match

    scenarios = tuple(acceptance.skirmishes(4200))
    selected = tuple(range(len(scenarios)) if indexes is None else indexes)
    check(selected and len(set(selected)) == len(selected) and all(
        type(n) is int and 0 <= n < len(scenarios) for n in selected), "bad scenario selection")
    rules, book = PROFILES[key]
    opts = dict(rules=Rules.load(root / rules), book=match.openings(root / book))
    targets = {n: folder / f"{stage}-trace-{key}-s{seed}-{n}.json" for n in selected}
    check(all(not p.exists() and not p.is_symlink() for p in targets.values()), "trace already exists")
    matched = True
    for n, target in targets.items():
        row = probe_match(scenarios[n], seed=seed, **opts, case_name=target.stem, max_wall_s=1800)
        raw = json.dumps(row, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with target.open("xb") as f:
            f.write(raw.encode())
        print(target.stem, row["status"], row["ticks_checked"], row["max_pos_error"], flush=True)
        matched &= row["status"] == "matched"
    check(matched, "unmatched traces, see saved reports")


def review(archive, folder, stage, seed, root=Path(".")):
    package = check_package(archive)
    panels, controls = {}, None
    for key, (rules, book) in PROFILES.items():
        trial, raw_id = reviewed(folder / f"{stage}-{key}-s{seed}.json")
        loaded = Rules.load(root / rules)
        rules_id = loaded.fingerprint
        opening = match.openings(root / book)
        verify_panel(trial, seed, key, rules_id, digest(opening))
        if controls is None:
            verify_controls(trial, seed)
        current = digest([trial["batch"], trial["external"], trial["seat_test_rules"],
                          [r for r in trial["rows"] if r["mode"] != "match"]])
        check(controls in (None, current), "shared control results changed")
        controls = current
        result = acceptance.compact(trial)
        baseline = match.openings(root / PROFILES["standard"][1]) if key == "catalog" else None
        result.update(source_report=raw_id, rows_digest=digest(trial["rows"]), traces=[],
                      starts=starters(loaded, opening, previous=baseline))
        panels[key] = result
        paired = [[r for r in trial["rows"] if r["mode"] == "match" and r["reverse"] is rev]
                  for rev in (False, True)]
        for n, (row, other) in enumerate(zip(*paired, strict=True)):
            trace, trace_id = reviewed(folder / f"{stage}-trace-{key}-s{seed}-{n}.json")
            verify_trace(trace, trial, row, other, opening["default"])
            counts = {k: row["counts"].get(k, 0) for k in
                      ("accepted", "rejected", "delivery", "trained", "constructed", "researched", "damage", "death")}
            result["traces"].append(dict(terrain=row["config"]["terrain"], seats=len(row["players"]),
                                         ticks=trace["ticks_checked"], max_pos_error=trace["max_pos_error"],
                                         forward_counts=counts, source_trace=trace_id))
    return dict(schema="sim.release.review.v1", package=package, seed=seed, panels=panels,
                shared_controls=controls, game_trials=0, training_updates=0, calibrated=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("build/field-trials"))
    ap.add_argument("--stage", required=True)
    ap.add_argument("--native-folder", type=Path, help="also verify four sets of complete native reports")
    ap.add_argument("--seed", type=int, default=17)
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path, help="compact review of all panels and traces")
    target.add_argument("--probe", choices=PROFILES, help="generate independent traces for one profile")
    ap.add_argument("--index", type=int, action="append", help="probe selected scenario numbers (zero-based)")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not args.stage.replace("-", "").isalnum():
        ap.error("use a simple stage name")
    if args.seed < 0 or (args.check and args.probe) or (args.index and not args.probe):
        ap.error("use a nonnegative seed, --index only with --probe and --check only with --output")
    if args.probe:
        if args.native_folder:
            ap.error("use --native-folder only during review")
        check_package(args.archive)
        record_traces(args.probe, args.folder, args.stage, args.seed, args.index)
        return
    report = review(args.archive, args.folder, args.stage, args.seed)
    if args.native_folder:
        join_native(report, args.native_folder, args.stage)
    raw = (json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.check:
        check(args.output.read_bytes() == raw, "summary mismatch")
    else:
        with args.output.open("xb") as f:
            f.write(raw)
    print(sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
