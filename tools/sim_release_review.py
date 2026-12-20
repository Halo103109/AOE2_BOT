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

from sim import Rules, acceptance, batch, crossings, match
from sim.preflight import preflight
from sim.rules import digest
from tools import sim_bundle


PROFILES = {
    "standard": ("sim/standard.json", "sim/combined.json"),
    "catalog": ("build/sim-data/catalog-v1/match.rules.json", "build/sim-data/work-v1/catalog.json"),
    "work": ("build/sim-data/work-v1/match.rules.json", "build/sim-data/work-v1/combined.json"),
}
_KNOWN_TRANSPORT_OUTCOMES = frozenset(crossings.OUTCOMES) - {"unknown"}
_NATIVE_CONTROLS = frozenset(("choke", "fleet", "mixed"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def _text(value):
    return type(value) is str and bool(value.strip())


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _check_outcome(row, *, teams=None):
    players = row.get("players")
    winners = row.get("winners")
    check(type(players) is dict
          and all(type(k) is str and type(v) is dict for k, v in players.items())
          and row.get("status") in ("timeout", "win", "draw")
          and type(winners) is list and (row["status"] == "win") == bool(winners)
          and all(type(w) is int and str(w) in players for w in winners)
          and winners == sorted(set(winners)), "invalid outcome")
    if teams is not None and winners:
        sides = {teams[w - 1] if teams[w - 1] is not None else -w for w in winners}
        check(len(sides) == 1, "invalid outcome")


def _check_reconciliation(row):
    outcome = row.get("reconciliation")
    check(type(outcome) is dict and outcome.get("ok") is True and outcome.get("state_ok") is True
          and outcome.get("errors") == [], "unreconciled run")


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
    check(type(parsed) is dict, "source report must be a JSON object")
    return parsed, sha256(raw).hexdigest()


def verify_trace(data, trial, row, other, default_plan):
    check(all(type(x) is dict for x in (data, trial, row, other))
          and type(data.get("config")) is dict and type(row.get("config")) is dict
          and type(other.get("config")) is dict, "trace scenario mismatch")
    cfg = data["config"]
    same = ("terrain", "teams", "limit_s", "hz", "interval")
    plan = row["config"]
    check(row.get("mode") == "match" and other.get("mode") == "match"
          and all(k in plan and k in cfg for k in (*same, "strategies"))
          and digest(other["config"]) == digest(plan), "trace scenario mismatch")
    teams = plan["teams"]
    check(type(teams) in (list, tuple) and len(teams) >= 2 and all(t is None or type(t) is int for t in teams)
          and type(plan["hz"]) is int and plan["hz"] > 0
          and _number(plan["limit_s"]) and plan["limit_s"] > 0
          and _number(plan["interval"]) and plan["interval"] > 0
          and type(plan["strategies"]) in (list, tuple), "trace scenario mismatch")
    strategies = list(plan["strategies"]) or [default_plan] * len(teams)
    check(len(strategies) == len(teams) and all(_text(s) for s in strategies), "trace scenario mismatch")
    if "grid" in cfg:
        grid = cfg["grid"]
        check(type(grid) in (list, tuple) and len(grid) == 2
              and all(type(v) is int and v > 0 for v in grid), "trace scenario mismatch")
    check(data.get("schema") == "sim.mirror_probe.v1" and data.get("status") == "matched"
          and data.get("divergence") is None
          and type(cfg.get("seed")) is int and type(trial.get("seed")) is int
          and cfg["seed"] == trial["seed"] >= 0
          and all(digest(cfg[k]) == digest(plan[k]) for k in same)
          and type(cfg["strategies"]) in (list, tuple) and list(cfg["strategies"]) == strategies
          and cfg.get("seconds") is None and _number(cfg.get("num_tol")) and cfg["num_tol"] == 1e-9
          and _text(trial.get("match_rules")) and _text(trial.get("match_openings"))
          and cfg.get("rules_fingerprint") == trial["match_rules"]
          and cfg.get("openings_digest") == trial["match_openings"]
          and row.get("rules") == trial["match_rules"] and other.get("rules") == trial["match_rules"],
          "trace scenario mismatch")
    # An equally long run can still be a different game. Bind each orientation
    # to a separate acceptance run by its start, end, and complete ordered event log.
    check(row.get("reverse") is False and other.get("reverse") is True
          and all(_text(r.get(k)) for r in (row, other) for k in ("initial", "final", "events"))
          and row["initial"] != row["final"] and other["initial"] != other["final"]
          and row["final"] != other["final"], "trace state or events do not match panel")
    expected = [{k: r[k] for k in ("reverse", "initial", "final", "events")} for r in (row, other)]
    runs = data.get("runs")
    check(type(runs) is list and all(type(r) is dict and type(r.get("reverse")) is bool for r in runs)
          and runs == expected, "trace state or events do not match panel")
    _check_reconciliation(row)
    _check_reconciliation(other)
    _check_outcome(row, teams=teams)
    _check_outcome(other, teams=teams)
    seats = {str(i + 1) for i in range(len(teams))}
    check(row["status"] == other["status"] and row["winners"] == other["winners"]
          and set(row["players"]) == seats and set(other["players"]) == seats,
          "trace outcome or seats do not match panel")
    check(type(data.get("ticks_checked")) is int and data["ticks_checked"] > 0
          and type(row.get("tick")) is int and type(other.get("tick")) is int
          and data["ticks_checked"] == row["tick"] == other["tick"]
          and _number(data.get("time_s")) and _number(row.get("seconds")) and _number(other.get("seconds"))
          and data["time_s"] == row["seconds"] == other["seconds"] > 0
          and data["ticks_checked"] == cfg["hz"] * data["time_s"]
          and data["time_s"] <= cfg["limit_s"]
          and (row["status"] != "timeout" or data["time_s"] == cfg["limit_s"])
          and _number(data.get("max_pos_error")) and _number(cfg.get("pos_tol"))
          and 0 <= data["max_pos_error"] <= cfg["pos_tol"] == 1e-5, "partial or inaccurate trace")


def verify_panel(data, seed, key, rules_id, book_id):
    check(type(data) is dict and key in PROFILES, "incomplete or unexpected panel")
    check(type(seed) is int and seed >= 0 and type(data.get("seed")) is int
          and type(data.get("workers")) is int, "invalid seed or worker count")
    check(data.get("schema") == "sim.acceptance.v1" and data["seed"] == seed
          and type(data.get("seconds")) is int and data["seconds"] == 4200
          and data.get("full") is True and data.get("mirror") is True and data.get("strict_mirror") is True
          and data.get("custom_matches") is (key != "standard") and data["workers"] >= 2,
          "incomplete or unexpected panel")
    check(_text(rules_id) and _text(book_id)
          and (data.get("match_rules"), data.get("match_openings")) == (rules_id, book_id), "wrong input files")
    rows = data.get("rows")
    check(type(rows) is list, "missing runs")
    plans = [asdict(c) for c in acceptance.skirmishes(4200)]
    battles = [("arena", "land"), ("arena", "sea"), ("armies", "armies_2v1"), ("armies", "armies_squad_ffa3")]
    check(len(rows) == 2 * (len(plans) + len(battles)), "missing runs")
    for reverse in (False, True):
        block = [r for r in rows if type(r) is dict and r.get("reverse") is reverse]
        controls = [(r.get("mode"), r.get("name")) for r in block if r.get("mode") != "match"]
        regular = [r for r in block if r.get("mode") == "match"]
        check(controls == battles and all("name" not in r for r in regular)
              and all("config" in r for r in regular)
              and digest([r["config"] for r in regular]) == digest(plans)
              and all(r.get("rules") == rules_id for r in regular), "scenario coverage changed")
    for r in rows:
        _check_reconciliation(r)
        check(_text(r.get("rules")) and _text(r.get("initial")) and _text(r.get("final"))
              and _text(r.get("events")) and r["initial"] != r["final"], "invalid run digests")
        check(type(r.get("tick")) is int and r["tick"] > 0
              and _number(r.get("seconds")) and r["seconds"] > 0
              and type(r.get("counts")) is dict
              and all(_text(k) and type(v) is int and v >= 0 for k, v in r["counts"].items()),
              "invalid clock or event count")
        if r["mode"] == "match":
            cfg = r["config"]
            _check_outcome(r, teams=cfg["teams"])
            check(set(r["players"]) == {str(i + 1) for i in range(len(cfg["teams"]))}
                  and r["tick"] == cfg["hz"] * r["seconds"]
                  and r["seconds"] <= cfg["limit_s"]
                  and (r["status"] != "timeout" or r["seconds"] == cfg["limit_s"])
                  and sum(r["counts"].values()) > 0,
                  "incomplete match or mismatched seats")
            if "starting_trees" in r or "remaining_trees" in r:
                check(type(r.get("starting_trees")) is int and type(r.get("remaining_trees")) is int
                      and r["starting_trees"] >= r["remaining_trees"] >= 0
                      and r["starting_trees"] - r["remaining_trees"] == r["counts"].get("tree_cleared", 0),
                      "inconsistent tree count")
        else:
            _check_outcome(r)
        rejections = r.get("rejections")
        check(type(rejections) is list
              and all(type(x) is dict and _text(x.get("verb")) and _text(x.get("reason"))
                      and type(x.get("count")) is int and x["count"] > 0 for x in rejections)
              and len({(x["verb"], x["reason"]) for x in rejections}) == len(rejections)
              and sum(x["count"] for x in rejections) == r["counts"].get("rejected", 0),
              "inconsistent rejection count")
        transport = r.get("transport")
        check(type(transport) is dict and type(transport.get("voyages")) is int
              and type(transport.get("outcomes")) is dict
              and all(k in _KNOWN_TRANSPORT_OUTCOMES and type(n) is int and n >= 0
                      for k, n in transport["outcomes"].items())
              and sum(transport["outcomes"].values()) == transport["voyages"],
              "passenger total mismatch")
    forward = [r for r in rows if r["reverse"] is False]
    backward = [r for r in rows if r["reverse"] is True]
    for a, b in zip(forward, backward, strict=True):
        check(all(a.get(k) == b.get(k) for k in ("mode", "name", "rules", "config", "config_digest")),
              "unpaired runs")
        check(a["final"] != b["final"], "mirrored final state did not change")
        check(a["seconds"] == b["seconds"] and a["rejections"] == b["rejections"],
              "failed mirror or coverage")
    paired = list(acceptance.pairs(rows))
    observed = acceptance.coverage(rows)
    check(digest(data.get("pairs")) == digest(paired) and all(p["equal"] is True for p in paired)
          and digest(data.get("observed")) == digest(observed) and all(v is True for v in observed.values()),
          "failed mirror or coverage")
    groups = data.get("batch")
    jobs = {j["id"] for j in batch.benchmark_jobs()}
    same = dict(job=True, outcome=True, report=True, rules=True, state=True, trajectory=True)
    check(type(groups) is dict and groups.get("all_match") is True
          and type(groups.get("counts")) is dict and groups["counts"] == {"match": len(jobs)}
          and type(groups["counts"].get("match")) is int
          and type(groups.get("rows")) is list
          and all(type(r) is dict for r in groups["rows"])
          and {r.get("id") for r in groups["rows"]} == jobs and len(groups["rows"]) == len(jobs)
          and all(r.get("status") == "match" and type(r.get("same")) is dict
                  and r["same"].keys() == same.keys() and all(v is True for v in r["same"].values())
                  and all(_number(r.get(k)) and r[k] == 0 for k in ("hp_error", "stock_error"))
                  and type(r.get("tick_error")) is int and r["tick_error"] == 0
                  for r in groups["rows"]), "batch mismatch")
    if "maximum" in groups:
        worst = groups["maximum"]
        check(type(worst) is dict and worst.keys() == {"tick_error", "hp_error", "stock_error"}
              and all(_number(v) and v == 0 for v in worst.values())
              and type(worst["tick_error"]) is int, "batch mismatch")
    check(data.get("accounting_errors") == [] and data.get("ok") is True, "panel reported failure")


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
    host = None
    seen_profiles = set()
    seen_sessions = set()
    seen_match_digests = {}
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
        controls = [r for r in rows if r["case"] in _NATIVE_CONTROLS]
        identity = dict(library=joined["library_sha256"], python=joined["python"],
                        controls=digest(controls), settings=digest([r["settings"] for r in rows]))
        env = (joined["platform"], joined["machine"])
        check(len(controls) == 6 and len(rows) == 16
              and common in (None, identity) and host in (None, env),
              "native cross-profile controls changed")
        by_case = {(r["case"], r["reverse"]): r for r in rows}
        for name in {r["case"] for r in rows}:
            fwd, rev = by_case[(name, False)], by_case[(name, True)]
            check(fwd["final"] != rev["final"] and fwd["trace"] != rev["trace"],
                  "mirrored native case did not change")
        pair = (joined["match_rules"], joined["openings"])
        check(pair not in seen_profiles, "duplicate native profile inputs")
        seen_profiles.add(pair)
        checkpoint = joined["session"]["checkpoint"]
        check(checkpoint not in seen_sessions, "duplicate native session checkpoint across profiles")
        seen_sessions.add(checkpoint)
        for r in rows:
            if r["case"] not in _NATIVE_CONTROLS:
                for field in ("final", "trace"):
                    tag = (r["case"], r["reverse"], field, r[field])
                    prior = seen_match_digests.setdefault(tag, joined["match_rules"])
                    check(prior == joined["match_rules"],
                          "native match digest reused across different rules profiles")
        common = identity
        host = env
        results[key] = dict(rules=joined["match_rules"], openings=joined["openings"],
                            directions=len(rows), ticks=sum(r["ticks"] for r in rows),
                            session_ticks=joined["session"]["ticks"], calls=joined["counts"],
                            trajectories=digest([r["trace"] for r in rows]),
                            shards=[h for _, h in parts], source_report=report_id)
    return dict(shared=common, profiles=results)


def join_native(report, folder, stage, root=None):
    native = native_results(folder, stage) if root is None else native_results(folder, stage, root=root)
    panels = report.get("panels") if type(report) is dict else None
    profiles = native.get("profiles") if type(native) is dict else None
    check(type(panels) is dict and bool(panels) and type(profiles) is dict and bool(profiles),
          "missing panel or native profiles")
    check(set(panels) <= set(PROFILES) and set(panels) == set(profiles) - {"reference"},
          "native and acceptance profiles do not match")
    seen = set()
    for result in profiles.values():
        check(type(result) is dict and _text(result.get("rules")) and _text(result.get("openings")),
              "native and acceptance inputs do not match")
        pair = (result["rules"], result["openings"])
        check(pair not in seen, "duplicate native profile inputs")
        seen.add(pair)
    for key, panel in panels.items():
        result = profiles[key]
        check(type(panel) is dict and _text(panel.get("match_rules")) and _text(panel.get("match_openings"))
              and (panel["match_rules"], panel["match_openings"]) == (result["rules"], result["openings"]),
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
    check(type(seed) is int and seed >= 0, "invalid seed")
    package = check_package(archive)
    panels, controls, seen_profiles = {}, None, set()
    for key, (rules, book) in PROFILES.items():
        trial, raw_id = reviewed(folder / f"{stage}-{key}-s{seed}.json")
        loaded = Rules.load(root / rules)
        rules_id = loaded.fingerprint
        opening = match.openings(root / book)
        book_id = digest(opening)
        check((rules_id, book_id) not in seen_profiles, "duplicate profile inputs")
        seen_profiles.add((rules_id, book_id))
        verify_panel(trial, seed, key, rules_id, book_id)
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
