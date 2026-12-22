"""Post-divergence horizon deltas across paired full-match trajectories.

Explanatory diagnostic only, outside primary paired evaluation: pairs with
``tick is None`` are reported under ``no_divergence`` and excluded from horizon
means, so horizon summaries describe the diverged subset rather than the full
paired population.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Mapping
from math import fsum, isfinite

METRICS = ("villagers_created", "civilian_population", "military_population")
DEFAULT_HORIZONS = (60, 120, 240)
MAX_LAG_SECONDS = 60


def _int(value: object, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an int >= {minimum}")
    return value


def _nonneg_finite(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a non-negative finite number")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc
    if not isfinite(num) or num < 0.0:
        raise ValueError(f"{label} must be a non-negative finite number")
    return 0.0 if num == 0.0 else num


def _horizons(horizons: object) -> tuple[int, ...]:
    if isinstance(horizons, (str, bytes, bytearray, Mapping)) or not isinstance(horizons, Iterable):
        raise ValueError("horizons must be a non-empty iterable of positive ints")
    values = tuple(_int(h, "horizon", 1) for h in horizons)
    if not values or len(set(values)) != len(values):
        raise ValueError("horizons must be non-empty and unique")
    return values


def _parse_side(side: object, label: str) -> tuple[int, int, dict[int, tuple[int, int, float]]]:
    if not isinstance(side, Mapping) or any(k not in side for k in ("hz", "seat", "checkpoints")):
        raise ValueError(f"{label} must map 'hz', 'seat', and 'checkpoints'")
    hz, seat = _int(side["hz"], f"{label}.hz", 1), _int(side["seat"], f"{label}.seat", 1)
    checkpoints = side["checkpoints"]
    if not isinstance(checkpoints, (list, tuple)):
        raise ValueError(f"{label}.checkpoints must be a list or tuple")
    series: dict[int, tuple[int, int, float]] = {}
    prev = -1
    for i, row in enumerate(checkpoints):
        if not isinstance(row, Mapping) or "tick" not in row or "players" not in row:
            raise ValueError(f"{label}.checkpoints[{i}] must map 'tick' and 'players'")
        tick = _int(row["tick"], f"{label}.checkpoints[{i}].tick")
        if tick <= prev:
            raise ValueError(f"{label}.checkpoints[{i}].tick must be strictly increasing")
        prev = tick
        players = row["players"]
        if not isinstance(players, (list, tuple)) or not players:
            raise ValueError(f"{label}.checkpoints[{i}].players must be a non-empty list")
        seen: set[int] = set()
        found: tuple[int, int, float] | None = None
        for j, p in enumerate(players):
            pl = f"{label}.checkpoints[{i}].players[{j}]"
            if not isinstance(p, Mapping) or any(k not in p for k in ("slot", *METRICS)):
                raise ValueError(f"{pl} must map 'slot' and all metric fields")
            slot = _int(p["slot"], f"{pl}.slot", 1)
            if slot in seen:
                raise ValueError(f"{label}.checkpoints[{i}] has duplicate slot {slot}")
            seen.add(slot)
            vals = (
                _int(p["villagers_created"], f"{pl}.villagers_created"),
                _int(p["civilian_population"], f"{pl}.civilian_population"),
                _nonneg_finite(p["military_population"], f"{pl}.military_population"),
            )
            if slot == seat:
                found = vals
        if found is None:
            raise ValueError(f"{label}.checkpoints[{i}] is missing seat {seat}")
        series[tick] = found
    return hz, seat, series


def _parse_pair(pair: object, idx: int):
    if not isinstance(pair, Mapping) or any(k not in pair for k in ("a", "b", "tick")):
        raise ValueError(f"pairs[{idx}] must map 'a', 'b', and 'tick'")
    tick = None if pair["tick"] is None else _int(pair["tick"], f"pairs[{idx}].tick")
    hz_a, seat_a, series_a = _parse_side(pair["a"], f"pairs[{idx}].a")
    hz_b, seat_b, series_b = _parse_side(pair["b"], f"pairs[{idx}].b")
    if hz_a != hz_b or seat_a != seat_b:
        raise ValueError(f"pairs[{idx}] sides must share the same hz and seat")
    return hz_a, tick, [t for t in series_a if t in series_b], series_a, series_b


def summarize(
    pairs: Iterable[Mapping[str, object]],
    *,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
) -> dict[str, object]:
    """Compare paired post-divergence checkpoints at each requested horizon (seconds)."""
    horizon_list = _horizons(horizons)
    if isinstance(pairs, (str, bytes, bytearray, Mapping)) or not isinstance(pairs, Iterable):
        raise ValueError("pairs must be an iterable of paired match mappings")
    parsed = [_parse_pair(pair, i) for i, pair in enumerate(pairs)]
    diverged = [(hz, t0, common, sa, sb) for hz, t0, common, sa, sb in parsed if t0 is not None]
    rows: list[dict[str, object]] = []
    for horizon_s in horizon_list:
        deltas: list[list[float]] = [[], [], []]
        delays: list[float] = []
        missing = 0
        for hz, t0, common, sa, sb in diverged:
            target = t0 + hz * horizon_s
            pos = bisect_right(common, target) - 1
            if pos < 0 or common[pos] <= t0 or target - common[pos] >= MAX_LAG_SECONDS * hz:
                missing += 1
                continue
            t_sel = common[pos]
            for k in range(3):
                deltas[k].append(sb[t_sel][k] - sa[t_sel][k])
            delays.append((t_sel - t0) / hz)
        n = len(delays)
        rows.append({
            "horizon_s": horizon_s,
            "samples": n,
            "missing": missing,
            "min_delay_s": min(delays) if n else None,
            "max_delay_s": max(delays) if n else None,
            "mean_delta": {
                name: (0.0 if (m := fsum(vals) / n) == 0.0 else m) if n else None
                for name, vals in zip(METRICS, deltas, strict=True)
            },
        })
    return {
        "diagnostic_only": True,
        "scope": "post_divergence_subset_only",
        "delta": "b - a",
        "max_lag_s": MAX_LAG_SECONDS,
        "pairs": len(parsed),
        "diverged": len(diverged),
        "no_divergence": len(parsed) - len(diverged),
        "horizons": rows,
    }
