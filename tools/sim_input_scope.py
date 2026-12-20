"""Report which deferred economy bonuses of a work profile reach each seat.

Reads the public aggregate counts (default ``experiments/catalog/work-v1.json``)
and, optionally, the matching local rules and openings. Seats carry an
arbitrary positive id, a team (``-`` for a solo seat) and a civilization key.
Nothing here changes rules, admission, training or the simulator.
"""
from __future__ import annotations

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

from sim import Rules, match
from sim.harvest import Harvest
from sim.model import Slot
from sim.rules import digest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "experiments" / "catalog" / "work-v1.json"
SCHEMA = "sim.input_scope.v1"
HEX = re.compile(r"[0-9a-f]{64}")
GENERIC = "-"       # the simulator's civilization-free baseline (Slot.civ == "")
MISSING = ("", "?")  # civilization not supplied


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def count(value):
    return type(value) is int and value >= 0


def load_evidence(path):
    """Accept only internally consistent aggregate counts with pinned fingerprints."""
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    require(doc.get("schema") == "sim.work.v1", "expected a sim.work.v1 summary")
    for key in ("rules", "openings", "harvest"):
        require(isinstance(doc.get(key), str) and HEX.fullmatch(doc[key]), f"missing {key} fingerprint")
    require(type(doc.get("calibrated")) is bool, "missing calibration flag")
    for key in ("civs", "included_types", "techs"):
        require(count(doc.get(key)), f"missing {key} count")
    cmd = doc.get("worker_commands")
    require(isinstance(cmd, dict), "missing worker_commands")
    scope = cmd.get("by_deferred_scope")
    require(isinstance(scope, dict) and set(scope) == {"civilization", "team", "unassigned"},
            "by_deferred_scope must hold civilization, team and unassigned")
    for part in ("civilization", "team"):
        require(isinstance(scope[part], dict) and all(isinstance(k, str) and k and count(v) and v > 0
                                                      for k, v in scope[part].items()),
                f"invalid {part} scope counts")
    sources = cmd.get("by_deferred_source")
    require(isinstance(sources, dict) and all(count(v) and v > 0 for v in sources.values()),
            "invalid by_deferred_source")
    require(all(count(cmd.get(k)) for k in ("total", "selected", "neutral", "deferred")),
            "missing command counts")
    require(count(scope["unassigned"]), "invalid unassigned count")
    require(cmd["total"] == cmd["selected"] + cmd["neutral"] + cmd["deferred"], "command totals differ")
    scoped = sum(scope["civilization"].values()) + sum(scope["team"].values()) + scope["unassigned"]
    require(cmd["deferred"] == sum(sources.values()) == scoped, "deferred counts differ by source and scope")
    return doc, sha256(raw).hexdigest()


def check_profile(evidence, rules_path, openings_path):
    """Recompute rules, openings and harvest fingerprints. Any mismatch rejects the run."""
    if rules_path is None and openings_path is None:
        return None
    require(rules_path is not None and openings_path is not None, "give both --rules and --openings")
    rules = Rules.load(rules_path)
    book = match.openings(Path(openings_path))
    harvest = book.get("systems", {}).get("harvest")
    require(isinstance(harvest, dict), "openings carry no harvest settings")
    found = dict(rules=rules.fingerprint, openings=digest(book),
                 harvest=Harvest.from_settings(harvest).fingerprint)
    for key, value in found.items():
        require(value == evidence[key], f"{key} fingerprint does not match the evidence")
    sizes = dict(civs=len(rules.civilizations), included_types=len(rules.types), techs=len(rules.techs))
    for key, value in sizes.items():
        require(value == evidence[key], f"{key} count does not match the evidence")
    scope = evidence["worker_commands"]["by_deferred_scope"]
    named = set(scope["civilization"]) | set(scope["team"])
    require(named <= rules.civilizations.keys(), "evidence names civilizations missing from the rules")
    return dict(status="matched", civilizations=sorted(rules.civilizations), **found)


def parse_seat(text):
    """ID:TEAM:CIV. TEAM '-' is solo. CIV '-' is the generic baseline, '' or '?' not supplied."""
    parts = text.split(":")
    require(len(parts) == 3, f"seat {text!r} must be ID:TEAM:CIV")
    sid, team, civ = (p.strip() for p in parts)
    require(sid.isdigit() and int(sid) > 0, f"invalid seat id in {text!r}")
    require(team == "-" or team.isdigit(), f"invalid team in {text!r}")
    slot = Slot(int(sid), None if team == "-" else int(team))
    return dict(seat=slot.id, team=slot.team, side=slot.side, civ=civ)


def classify(seat, scope, profile):
    civ = seat["civ"]
    if civ in MISSING:
        return "not_provided"
    if civ == GENERIC:
        return "generic"
    if profile is not None:
        return "known" if civ in profile["civilizations"] else "unknown"
    # Without the profile, only names the evidence itself lists are confirmed.
    return "known" if civ in scope["civilization"] or civ in scope["team"] else "unverified"


def assess(evidence, seats, profile):
    scope = evidence["worker_commands"]["by_deferred_scope"]
    ids = [s["seat"] for s in seats]
    require(len(ids) == len(set(ids)), "duplicate seat id")
    require(len({s["side"] for s in seats}) >= 2, "a match needs at least two sides")
    for s in seats:
        s["civ_status"] = classify(s, scope, profile)

    def items(other, kinds):
        rows = []
        if other["civ_status"] in ("unknown", "unverified", "not_provided"):
            return [dict(seat=other["seat"], civ=other["civ"], status=other["civ_status"])]
        for kind in kinds:
            n = scope[kind].get(other["civ"], 0) if other["civ_status"] == "known" else 0
            if n:
                rows.append(dict(seat=other["seat"], civ=other["civ"], scope=kind, commands=n))
        return rows

    report = []
    for s in sorted(seats, key=lambda x: x["seat"]):
        allies = [o for o in seats if o["side"] == s["side"] and o is not s]
        enemies = [o for o in seats if o["side"] != s["side"]]
        known = s["civ_status"] == "known"
        own = scope["civilization"].get(s["civ"], 0) if known else 0
        team = scope["team"].get(s["civ"], 0) if known else 0
        row = dict(seat=s["seat"], team=s["team"], side=s["side"], civ=s["civ"], civ_status=s["civ_status"],
                   own=dict(commands=own), team_provided=dict(commands=team),
                   ally_team=[i for o in allies for i in items(o, ("team",))],
                   enemy_indirect=[i for o in enemies for i in items(o, ("civilization", "team"))],
                   unassigned=scope["unassigned"])
        offline = []
        if profile is None:
            offline.append("profile_not_provided")
        if s["civ_status"] in ("unknown", "not_provided"):
            offline.append("civ_" + s["civ_status"])
        label = []
        if not evidence["calibrated"]:
            label.append("profile_uncalibrated")
        label += offline
        if s["civ_status"] in ("generic", "unverified"):
            label.append("civ_" + s["civ_status"])
        if own:
            label.append("own_deferred")
        if team:
            label.append("team_provided_deferred")
        for key, name in (("ally_team", "ally"), ("enemy_indirect", "enemy")):
            if any("commands" in i for i in row[key]):
                label.append(name + "_deferred")
            if any("status" in i for i in row[key]):
                label.append(name + "_unknown")
        if scope["unassigned"]:
            label.append("unassigned_deferred")
        row["offline_trial"] = "allowed" if not offline else "unchecked"
        row["offline_reasons"] = offline
        row["real_game_label"] = "excluded" if label else "not_excluded_by_this_check"
        row["label_reasons"] = label
        report.append(row)
    return report


def run(seats, *, evidence_path=EVIDENCE, rules=None, openings=None):
    evidence, evidence_sha = load_evidence(evidence_path)
    profile = check_profile(evidence, rules, openings)
    rows = assess(evidence, [parse_seat(s) if isinstance(s, str) else dict(s) for s in seats], profile)
    cmd = evidence["worker_commands"]
    profile_out = (dict(status="not_provided") if profile is None
                   else {k: v for k, v in profile.items() if k != "civilizations"})
    return dict(schema=SCHEMA,
                evidence=dict(sha256=evidence_sha, schema=evidence["schema"], build=evidence.get("build"),
                              rules=evidence["rules"], openings=evidence["openings"],
                              harvest=evidence["harvest"], calibrated=evidence["calibrated"],
                              deferred=cmd["deferred"], unassigned=cmd["by_deferred_scope"]["unassigned"]),
                profile=profile_out, seats=rows,
                totals=dict(seats=len(rows),
                            offline_allowed=sum(r["offline_trial"] == "allowed" for r in rows),
                            label_excluded=sum(r["real_game_label"] == "excluded" for r in rows)))


def write_new(path, report):
    raw = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:  # never overwrite an earlier report
        handle.write(raw)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seat", action="append", required=True, help="ID:TEAM:CIV, repeat per seat")
    parser.add_argument("--evidence", type=Path, default=EVIDENCE, help="sim.work.v1 summary")
    parser.add_argument("--rules", type=Path, help="match.rules.json of the same profile")
    parser.add_argument("--openings", type=Path, help="combined.json of the same profile")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file, refused if it exists")
    args = parser.parse_args(argv)
    try:
        report = run(args.seat, evidence_path=args.evidence, rules=args.rules, openings=args.openings)
        write_new(args.output, report)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    t = report["totals"]
    print(f"{t['seats']} seats, offline allowed {t['offline_allowed']}, "
          f"real-game labels excluded {t['label_excluded']}, profile {report['profile']['status']}")


if __name__ == "__main__":
    main()
