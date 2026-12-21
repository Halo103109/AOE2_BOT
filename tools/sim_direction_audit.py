"""Audit and aggregate simulator projectile-direction control outputs. Read-only; stdlib only."""
import argparse
import json
import math
from pathlib import Path

SCHEMA = "sim.motion.v1"
HEX = frozenset("0123456789abcdef")
MODES = ("legacy", "swept")
MOVING = ("toward", "away", "cross_a", "cross_b")
DIRS = ("still", *MOVING)
COLUMNS = ("shooter", "gap", "hz", "accurate",
           *(f"{m}_{k}" for m in MODES for k in (*DIRS, "disagreements")))


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _int(v, lo, hi=None, name="int"):
    _check(not isinstance(v, bool) and isinstance(v, int) and v >= lo and (hi is None or v <= hi), f"invalid {name}")
    return v


def _pos(v, name):
    _check(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v > 0, f"invalid {name}")
    return float(v)


def _mode(raw, rel):
    _check(isinstance(raw, dict), "invalid mode block")
    branches = raw.get("damage_branches")
    _check(isinstance(branches, dict) and set(branches) == set(DIRS), "invalid damage_branches")
    counts = {d: _int(branches[d], 0, rel, d) for d in DIRS}
    dis = _int(raw.get("motion_disagreements"), 0, rel, "motion_disagreements")
    mv = [counts[d] for d in MOVING]
    hits = sum(mv)
    _check(max(mv) - min(mv) <= dis <= hits and dis <= 4 * rel - hits, "inconsistent motion_disagreements")
    return counts, dis


def summarize(docs):
    docs = list(docs)
    _check(bool(docs), "no input documents")
    rules = common = None
    seen, recs = set(), []
    for doc in docs:
        _check(isinstance(doc, dict) and doc.get("schema") == SCHEMA
               and doc.get("calibrated") is False and doc.get("directions_share_launch") is True,
               "invalid document header")
        r, rows = doc.get("rules"), doc.get("rows")
        _check(isinstance(r, str) and len(r) == 64 and set(r) <= HEX and rules in (None, r), "invalid rules")
        _check(isinstance(rows, list) and bool(rows), "empty or invalid rows")
        rules = r
        for row in rows:
            _check(isinstance(row, dict) and ("rules" not in row or row["rules"] == rules), "invalid row")
            shooter, target = row.get("shooter"), row.get("target")
            _check(all(isinstance(s, str) and s.strip() for s in (shooter, target)), "invalid unit name")
            gap, spread = _pos(row.get("gap"), "gap"), _pos(row.get("spread"), "spread")
            hz, seed = _int(row.get("hz"), 1, name="hz"), _int(row.get("first_seed"), 0, name="first_seed")
            rel = _int(row.get("releases_per_mode"), 1, name="releases_per_mode")
            acc = _int(row.get("accurate"), 0, rel, "accurate")
            meta, key = (target, seed, rel, spread), (shooter, gap, hz)
            _check(common in (None, meta), "mismatched target, seed interval or spread")
            _check(key not in seen, "duplicate shooter/gap/hz cell")
            common = meta
            seen.add(key)
            recs.append((key, acc, {m: _mode(row.get(m), rel) for m in MODES}))
    shooters, gaps, hzs = sorted({k[0] for k in seen}), sorted({k[1] for k in seen}), sorted({k[2] for k in seen})
    _check(len(seen) == len(shooters) * len(gaps) * len(hzs), "missing grid cells")
    recs.sort(key=lambda r: r[0])
    target, seed, rel, spread = common
    return {
        "schema": "sim.direction_audit.v1",
        "inputs": {"schema": SCHEMA, "calibrated": False, "directions_share_launch": True, "rules": rules,
                   "files": len(docs), "rows": len(recs), "target": target, "spread": spread,
                   "first_seed": seed, "releases_per_mode": rel, "seed_range": [seed, seed + rel - 1]},
        "dimensions": {"shooters": shooters, "gaps": gaps, "hz": hzs, "directions": list(DIRS)},
        "launch_groups": {"per_row_per_mode": rel, "per_hz_per_mode": len(shooters) * len(gaps) * rel,
                          "total_per_mode": len(recs) * rel, "directions_share_launch": True,
                          "independent_direction_launches": False,
                          "note": "directions share sampled launches; do not treat direction counts as independent launches"},
        "disagreements": {m: {"total": sum(r[2][m][1] for r in recs),
                              "by_hz": {str(h): sum(r[2][m][1] for r in recs if r[0][2] == h) for h in hzs}}
                          for m in MODES},
        "table": {"columns": list(COLUMNS), "rows": [
            [k[0], k[1], k[2], acc, *(v for m in MODES for v in (*(ms[m][0][d] for d in DIRS), ms[m][1]))]
            for k, acc, ms in recs]},
    }


def _read(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream, parse_constant=lambda t: _check(False, f"non-finite JSON: {t}"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    try:
        report = summarize([_read(p) for p in parser.parse_args(argv).files])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
