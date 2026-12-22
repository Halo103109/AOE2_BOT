"""Bracket real vs. simulated cumulative economy progress without interpolation.

Pure in-memory Python 3.11 standard-library helper. Compares one seat's five
cumulative economy columns at each real checkpoint against the tightest
bracketing simulator timestamps [left, right] (left == right on exact matches,
no extrapolation, no interpolation). Values in ``gap`` and ``mae_lower`` give a
lower bound on the absolute difference between the proxy (policy, map, and
simulator) and real measurements; they are NOT pure simulator error.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from math import fsum, isfinite

RESOURCE_FIELDS = ("food_total", "wood_total", "gold_total", "stone_total")
FIELDS = (*RESOURCE_FIELDS, "villagers_created")
BOUND_NOTE = (
    "Lower bound on absolute difference between proxy and real measurements, "
    "not pure simulator error."
)


def _int(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _nonneg_finite(value: object, name: str) -> float:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return 0.0 if value == 0 else float(value)


def _parse_player(row: object, label: str) -> tuple[int, dict[str, float | int]]:
    if not isinstance(row, Mapping) or "slot" not in row or "villagers_created" not in row:
        raise ValueError(f"{label} must be a mapping with required player fields")
    seat = _int(row["slot"], f"{label}.slot", 1)
    vals: dict[str, float | int] = {}
    for field in RESOURCE_FIELDS:
        if field not in row:
            raise ValueError(f"{label} missing {field!r}")
        vals[field] = _nonneg_finite(row[field], f"{label}.{field}")
    vals["villagers_created"] = _int(row["villagers_created"], f"{label}.villagers_created")
    return seat, vals


def _parse_series(checkpoints: object, slot: int, label: str):
    if not isinstance(checkpoints, (list, tuple)) or not checkpoints:
        raise ValueError(f"{label} must be a non-empty checkpoint list")
    series, prev_ms, prev_vals = [], None, None
    for i, cp in enumerate(checkpoints):
        if not isinstance(cp, Mapping) or "world_ms" not in cp or "players" not in cp:
            raise ValueError(f"{label}[{i}] must be a mapping with 'world_ms' and 'players'")
        world_ms = _int(cp["world_ms"], f"{label}[{i}].world_ms")
        if prev_ms is not None and world_ms <= prev_ms:
            raise ValueError(f"{label}[{i}].world_ms must strictly increase")
        players = cp["players"]
        if not isinstance(players, (list, tuple)) or not players:
            raise ValueError(f"{label}[{i}].players must be a non-empty list")
        seen, target = set(), None
        for j, player in enumerate(players):
            seat, vals = _parse_player(player, f"{label}[{i}].players[{j}]")
            if seat in seen:
                raise ValueError(f"{label}[{i}] has duplicate slot {seat}")
            seen.add(seat)
            if seat == slot:
                target = vals
        if target is None:
            raise ValueError(f"{label}[{i}] missing slot {slot}")
        if prev_vals is not None and any(target[k] < prev_vals[k] for k in FIELDS):
            raise ValueError(f"{label}[{i}] cumulative value regressed")
        series.append((world_ms, target))
        prev_ms, prev_vals = world_ms, target
    return series


def _gap(real_v: float | int, left_v: float | int, right_v: float | int) -> float | int:
    if real_v < left_v:
        return left_v - real_v
    if real_v > right_v:
        return right_v - real_v
    return 0 if type(real_v) is int else 0.0


def compare(real, sim, *, slot, max_span_ms=60000):
    """Bracket real checkpoints against sim for ``slot`` without interpolation.

    Returns JSON dict with ``rows``, ``missing``, ``mae_lower``, and ``note``
    (proxy-vs-real absolute difference lower bound, not pure simulator error).
    """
    seat, span_limit = _int(slot, "slot", 1), _int(max_span_ms, "max_span_ms")
    real_s = _parse_series(real, seat, "real")
    sim_s = _parse_series(sim, seat, "sim")
    sim_t = [t for t, _ in sim_s]
    rows, missing = [], []
    for t, rv in real_s:
        pos = bisect_left(sim_t, t)
        if pos < len(sim_t) and sim_t[pos] == t:
            li = ri = pos
        elif 0 < pos < len(sim_t):
            li, ri = pos - 1, pos
        else:
            missing.append(t)
            continue
        left_ms, lv = sim_s[li]
        right_ms, hv = sim_s[ri]
        if right_ms - left_ms > span_limit:
            missing.append(t)
            continue
        rows.append({"time": t, "left": left_ms, "right": right_ms,
                     "gap": {k: _gap(rv[k], lv[k], hv[k]) for k in FIELDS}})
    mae_lower = {k: (fsum(abs(r["gap"][k]) for r in rows) / len(rows) if rows else None)
                 for k in FIELDS}
    return {"rows": rows, "missing": missing, "mae_lower": mae_lower, "note": BOUND_NOTE}
