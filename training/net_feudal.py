"""Exhaustive pure-Feudal archery-range enumeration for offline round-3 diagnostics."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

BANDS = (
    "enemy_archer_only",
    "enemy_skirm_only",
    "archer_majority",
    "skirm_majority",
    "balanced",
)


def _validate_x(row: object, name: str) -> tuple[int, ...]:
    if not isinstance(row, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple")
    if len(row) != 12:
        raise ValueError(f"{name} must have length 12")
    for j in range(12):
        v = row[j]
        if type(v) is not int:
            raise TypeError(f"{name}[{j}] must be an int")
        if (not 0 <= v <= 15) if j < 8 else (v not in (0, 8)):
            raise ValueError(f"{name}[{j}] out of range")
    return tuple(row)


def _is_feudal_range(x: tuple[int, ...]) -> bool:
    return (
        x[0] == 0
        and x[1] == 0
        and x[4] == 0
        and x[5] == 0
        and x[8] == 0
        and x[9] == 0
        and x[10] == 0
        and x[11] == 0
        and (x[6] > 0 or x[7] > 0)
    )


def _generate(blocked: set[tuple[int, int, int, int]]) -> Iterator[tuple[int, ...]]:
    for oa in range(16):
        for os_ in range(16):
            for ea in range(16):
                for es in range(16):
                    if (ea == 0 and es == 0) or (oa, os_, ea, es) in blocked:
                        continue
                    yield (0, 0, oa, os_, 0, 0, ea, es, 0, 0, 0, 0)


def iter_range(*, exclude: Iterable[object] = ()) -> Iterator[tuple[int, ...]]:
    """Yield all pure-Feudal archery-range 12-tuples in lexicographic order."""
    if isinstance(exclude, (str, bytes, bytearray)):
        raise TypeError("exclude must be an iterable of 12-element inputs")
    blocked: set[tuple[int, int, int, int]] = set()
    for i, row in enumerate(exclude):
        x = _validate_x(row, f"exclude[{i}]")
        if _is_feudal_range(x):
            blocked.add((x[2], x[3], x[6], x[7]))
    return _generate(blocked)


def bands(x: object) -> str:
    """Classify a pure-Feudal archery-range input by enemy composition."""
    vals = _validate_x(x, "x")
    if not _is_feudal_range(vals):
        raise ValueError("x must be a pure feudal archery-range input")
    ea, es = vals[6], vals[7]
    if es == 0:
        return "enemy_archer_only"
    if ea == 0:
        return "enemy_skirm_only"
    if ea > es:
        return "archer_majority"
    if es > ea:
        return "skirm_majority"
    return "balanced"
