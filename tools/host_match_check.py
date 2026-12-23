"""Local functional checks for simultaneous PER/XS seats. No league or training."""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from tools import host_labor_check as labor, host_opening_check as startup, host_world_check as economy

SCHEMA = "ab.host.multi.v1"
RECEIPT = startup.RECEIPT.with_name("host-multi.json")
SECONDS = 60


@dataclass(frozen=True)
class Case:
    teams: tuple
    scripts: tuple[str | None, ...]


CASES = {
    "k-official": Case((None, None), ("net075", "official")),
    "official-k": Case((None, None), ("official", "net075")),
    "core-immortal": Case((None, None), ("core060", "mirror010f")),
    "immortal-core": Case((None, None), ("mirror010f", "core060")),
    "four": Case((1, 1, 2, 2), ("net075", "rehoboam180k", "mirror010f", "official")),
    "manual": Case((1, 1, 2), (None, None, "core060")),
}


def prepare(key, catalog, book, *, releases, game, strict=False):
    return for_layout(CASES[key], catalog, book, releases=releases, game=game, strict=strict)


def for_layout(case, catalog, book, *, releases, game, strict=False, limit_s=120, civs=None, seed=11):
    from sim.per.host_match import Match, Package, Schedule, ScriptMatch
    packages, humans = {}, []
    for seat, sample in enumerate(case.scripts, 1):
        if sample is None:
            humans.append(seat)
            continue
        source, entry, per_root, xs_root = startup.package(sample, releases=releases, game=game)
        packages[seat] = Package(source, entry, per_root, xs_root, startup.DEFINES)
    schedule = Schedule(every=2, allow_approximate=not strict, auto_gather=not strict,
                        between_scans=not strict)
    if civs is None:
        civs = ("britons",)*len(case.teams)
    if len(civs) != len(case.teams):
        raise ValueError("expected a civilization per slot")
    cfg = Match(teams=case.teams, cap=100, limit_s=limit_s, civs=tuple(civs))
    # Swap seats on the *same* layout. Mirroring the map as well would restore the old homes.
    return ScriptMatch(cfg, packages, humans=humans, seed=seed, catalog=catalog, book=book,
                       schedule=schedule, reverse=False)


def run(root, seconds=SECONDS, *, restart=False):
    from sim.per import host_restart
    from sim.per.language import ScriptError
    m = root.fork()
    deadline = seconds * m.observe(1).hz
    cutoff = min(6*m.observe(1).hz, deadline)
    stopped = None
    verified = False
    try:
        while not m.done and m.turn.tick < deadline:
            # Human-designated seats submit no-op batches for this fixture only.
            m.step({p: [] for p in m.required}, ticks=min(m.interval, deadline-m.turn.tick))
            if restart and m.turn.tick == cutoff:
                alternate = host_restart.loads(root, host_restart.dumps(m))
                if alternate.report() != m.report():
                    raise ValueError("state after restart differs")
                m = alternate
                verified = True
    except ScriptError as exc:
        stopped = str(exc)
    data = m.report()
    return dict(ok=not stopped and m.turn.tick == deadline, failure=stopped,
                manual_empty_seats=list(data["inputs"]["humans"]),
                starting_centers={str(i): list(next(u.pos for u in root.observe(i).own
                                                    if u.kind == "town_center"))
                                  for i in range(1, len(data["inputs"]["scenario"]["teams"])+1)},
                training_eligible=False, requested_seconds=seconds,
                report_sha256=startup.digest(data), session_digest=data["session_digest"],
                input_digest=data["input_digest"], status=m.turn.status, tick=m.turn.tick,
                seats={k: compact(row, data["inputs"]["scripts"][k]) for k, row in data["scripts"].items()}), verified


def compact(row, identity):
    return dict(script=identity["script"], rules=identity["rules"], scans=row["scans"],
                steps=row["steps"], calls=row["xs_calls"], manager_passes=row["manager_passes"],
                machine_digest=row["machine_digest"], trace_digest=row["trace_digest"],
                accepted=row["accepted"], rejected=row["rejected"], blocked=row["blocked"],
                completed=row["completed"], stock=list(row["stock"]), population=row["population"],
                delivered=list(row["accounts"].get("delivered", [0]*4)),
                approximation_tags=row["approximation_tags"])


def verify(receipt, actual):
    samples = receipt.get("samples", {})
    if (receipt.get("schema") != SCHEMA or set(samples) != set(CASES) or not actual
            or startup.digest(samples) != receipt.get("samples_sha256")):
        raise ValueError("invalid simultaneous host samples")
    # A spectator has no seat. An empty manual slot still changes the
    # conditional branches loaded by the AI, even when it never issues orders.
    for key, case in CASES.items():
        row = samples[key]
        manual = [i for i, script in enumerate(case.scripts, 1) if script is None]
        scripted = {str(i) for i, script in enumerate(case.scripts, 1) if script is not None}
        if (row.get("manual_empty_seats") != manual or any(type(i) is not int for i in row["manual_empty_seats"])
                or set(row["seats"]) != scripted
                or set(row["starting_centers"]) != scripted | set(map(str, manual))):
            raise ValueError(f"incorrect player roster: {key}")
    for key, row in actual.items():
        if (row.get("training_eligible") is not False or row.get("requested_seconds") != SECONDS
                or row != samples.get(key)):
            raise ValueError(f"simultaneous host check changed: {key}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True, type=Path)
    parser.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    parser.add_argument("--game", type=Path)
    parser.add_argument("--releases", type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--seconds", type=int, default=SECONDS)
    parser.add_argument("--strict", action="store_true", help="stop at the first approximation, no worker help")
    parser.add_argument("--restart", action="store_true", help="also rebuild the opening and continue from it")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.seconds < 120 or args.check and (args.strict or args.seconds != SECONDS):
        parser.error("expected 1..119 seconds, --check requires frozen settings")
    startup.use_sim(args.sim)
    catalog, base = economy.profile(args.profiles)
    book, _ = labor.scenario(base, "both")
    results = {}
    for key in dict.fromkeys(args.case or CASES):
        root = prepare(key, catalog, book, releases=args.releases, game=args.game, strict=args.strict)
        row, restarted = run(root, args.seconds, restart=args.restart)
        results[key] = row
        if args.restart and row["ok"] and not restarted:
            raise ValueError("restart boundary was skipped")
        print(key, "tick", row["tick"], row["failure"] or "ok", "restart" if restarted else "",
              file=sys.stderr, flush=True)
    if args.check:
        verify(json.loads(RECEIPT.read_bytes()), results)
        print("Verified", len(results), "multi-seat openings", startup.digest(results))
    else:
        print(json.dumps(dict(schema=SCHEMA, samples=results, samples_sha256=startup.digest(results)),
                         sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False))
    return int(not all(s["ok"] for s in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
