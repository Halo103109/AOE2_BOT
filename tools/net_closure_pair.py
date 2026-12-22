"""Paired long-horizon closure audit for same-opening building-siting runs.

Target coverage diagnostic only (workshop, ram, and natural closure reachability),
not playing strength. Win rates and winner identity are intentionally omitted.
"""
from math import isfinite
from statistics import median

_SEATS = {"1v1": 2, "2v2": 4}
_STATUSES = frozenset(("win", "draw", "timeout"))
_RAMS = ("ram", "capped_ram", "siege_ram")
NOTE = "Target coverage audit only, not playing strength; win rate is intentionally omitted."


def _pos_time(value):
    try:
        seconds = float(value) if type(value) in (int, float) else -1.0
    except OverflowError as exc:
        raise ValueError("time must be finite") from exc
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("time must be a positive finite number")
    return seconds


def _counts(value, name):
    if not isinstance(value, dict) or any(type(k) is not str or not k or type(v) is not int or v < 0
                                          for k, v in value.items()):
        raise ValueError(f"{name} must map non-empty strings to non-negative ints")
    return value


def _parse_report(report, seats):
    if not isinstance(report, dict) or type(report.get("status")) is not str or report["status"] not in _STATUSES:
        raise ValueError("invalid report or status")
    seconds, players = _pos_time(report.get("time")), report.get("players")
    if not isinstance(players, dict) or not all(type(k) is str for k in players) or set(players) != seats:
        raise ValueError("players keys must match mode seats")
    workshop = ram = False
    for seat in seats:
        p = players[seat]
        if not isinstance(p, dict):
            raise ValueError("player entry must be a dict")
        built, produced = _counts(p.get("built"), "built"), _counts(p.get("produced"), "produced")
        workshop |= built.get("workshop", 0) > 0
        ram |= any(produced.get(u, 0) > 0 for u in _RAMS)
    return report["status"] != "timeout", seconds, workshop, ram


def _arm(items):
    closed = [t for ended, t, _, _ in items if ended]
    return dict(workshop_games=sum(w for _, _, w, _ in items), ram_games=sum(r for _, _, _, r in items),
                closed_games=len(closed), median_close_s=median(closed) if closed else None)


def summarize(rows):
    """Summarize paired base/extra long-horizon closure by mode (coverage only, no win rate)."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list")
    seen, grouped = set(), {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("mode")) is not str or row["mode"] not in _SEATS:
            raise ValueError("invalid row or mode")
        mode, seed, slot = row["mode"], row.get("seed"), row.get("slot")
        n = _SEATS[mode]
        if type(seed) is not int or seed < 0 or type(slot) is not int or not 1 <= slot <= n:
            raise ValueError("invalid seed or slot")
        if (mode, seed, slot) in seen:
            raise ValueError("duplicate row")
        seen.add((mode, seed, slot))
        seats, (seeds, pairs) = {str(i) for i in range(1, n + 1)}, grouped.setdefault(mode, (set(), []))
        seeds.add(seed)
        pairs.append((_parse_report(row.get("base"), seats), _parse_report(row.get("extra"), seats)))
    return {
        m: dict(seeds=len(s), pairs=len(p), both_closed=sum(b[0] and e[0] for b, e in p),
                both_timeout=sum(not b[0] and not e[0] for b, e in p),
                base_only_closed=sum(b[0] and not e[0] for b, e in p),
                extra_only_closed=sum(not b[0] and e[0] for b, e in p),
                arms=dict(base=_arm([b for b, _ in p]), extra=_arm([e for _, e in p])), note=NOTE)
        for m in ("1v1", "2v2") if m in grouped for s, p in (grouped[m],)
    }
