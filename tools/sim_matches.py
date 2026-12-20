"""Small reproducible integration panel. No policy fitting or native-score inference."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from sim import Rules
from sim.match import Match, play, setup
from sim.rules import digest


def fixtures():
    # Development layouts are public. Do not mix them into calibration or evaluation.
    yield "open", 9, Match(strategies=("boom", "balanced"), limit_s=3600)
    yield "coast", 9, Match(terrain="coast", strategies=("rush", "balanced"), limit_s=3600)
    yield "2v1", 21, Match(teams=(7, 7, 3), strategies=("rush", "boom", "balanced"), limit_s=3300)
    yield "ffa", 22, Match(teams=(None,) * 3, strategies=("balanced", "rush", "boom"), limit_s=3300)


def summarize(report):
    events = report["trace"]
    by_owner = {}
    for key, p in report["players"].items():
        delivered = p["totals"].get("delivered", (0, 0, 0, 0))
        counts = {
            kind: p["built"].get(kind, 0) for kind in ("lumber_camp", "mining_camp", "workshop", "dock")
        }
        by_owner[key] = dict(
            team=p["team"],
            strategy=p["strategy"],
            ages=p["era_s"],
            buildings=sum(p["built"].values()),
            fields=p["built"].get("farm", 0),
            renewed=sum(p["renewed"].values()),
            selected=counts,
            delivered=delivered,
            produced=sum(p["produced"].values()),
            peak_pop=p["peak_pop"],
            losses=sum(p["lost"].values()),
            ships=sum(p["produced"].get(u, 0) for u in ("galley", "fire_ship", "cannon_galleon")),
            fishers=p["produced"].get("fishing_ship", 0),
        )
    counts = Counter(e["event"] for e in events)
    if dict(counts) != report["events"]:
        raise ValueError("incomplete event log")
    if report["status"] == "timeout" and report["winners"]:
        raise ValueError("timeout cannot decide a winner")
    return dict(
        seed=report["seed"],
        reverse=report["reverse"],
        status=report["status"],
        winners=report["winners"],
        end_s=report["time"],
        total_events=len(events),
        damage_events=counts["damage"],
        rejections=counts["rejected"],
        blocked_events=counts["blocked"],
        players=by_owner,
        fingerprint=report["fingerprint"],
        openings=report["openings"],
        config=report["config"],
        run_sha256=digest(report),
    )


def save(path, data, verify=False):
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if verify:
        if path.read_text(encoding="utf8") != payload:
            raise ValueError(f"different result: {path}")
    else:
        with path.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(payload)


def normalized(events, width, mirror):
    """Preserve order, times and damage. Only undo spatial reflection."""
    out = []
    for e in events:
        row = e.copy()
        for field in ("pos", "point", "destination", "aim"):
            if row.get(field) is not None:
                x, y = row[field]
                row[field] = (round(float(width - x if mirror else x), 6), round(float(y), 6))
        out.append(row)
    return out


def compare(a, b, width):
    from itertools import zip_longest

    left, right = normalized(a["trace"], width, False), normalized(b["trace"], width, True)
    delta = next(((i, x, y) for i, (x, y) in enumerate(zip_longest(left, right)) if x != y), None)
    return dict(
        same_outcome=(a["status"], a["winners"]) == (b["status"], b["winners"]),
        same_end_time=a["time"] == b["time"],
        same_players=a["players"] == b["players"],
        same_events=delta is None,
        first_event_diff=delta,
        normalized_trace_sha256=[digest(left), digest(right)],
    )


def panel(folder, profile=None, *, verify=False, pairs=True):
    rules = Rules.load(profile)
    if not verify:
        folder.mkdir(exist_ok=False, parents=True)
    root = Path(__file__).resolve().parents[1]
    files = [
        Path("tools/sim_matches.py"),
        Path("sim/openings.json"),
        Path("sim/reference.json"),
        *(
            Path(f"sim/{name}.py")
            for name in (
                "match",
                "settlement",
                "run",
                "model",
                "rules",
                "world",
                "combat",
                "economy",
                "map",
            )
        ),
    ]
    out = dict(
        schema="settlement.panel.v2",
        native_trials=0,
        calibrated=False,
        code={
            p.as_posix(): sha256((root / p).read_text(encoding="utf8").encode()).hexdigest()
            for p in files
        },
        games={},
        comparisons={},
    )
    for name, seed, cfg in fixtures():
        for reverse in [False, True] if pairs else [False]:
            tag = name + ("-mirrored" if reverse else "")
            report = play(cfg, seed=seed, rules=rules, reverse=reverse, trace=True)
            if reverse:
                width = setup(cfg, seed=seed, rules=rules)[0].grid.width
                out["comparisons"][name] = compare(initial, report, width)
            else:
                initial = report
            row = summarize(report)
            save(folder / (tag + ".json"), report, verify)
            out["games"][tag] = row
            print(tag, row["status"], row["winners"], row["end_s"], row["damage_events"], flush=True)
    save(folder / "summary.json", out, verify)
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--rules", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--single", action="store_true", help="skip mirrored runs")
    args = cli.parse_args(argv)
    panel(args.folder, args.rules, verify=args.verify, pairs=not args.single)


if __name__ == "__main__":
    main()
