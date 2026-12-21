"""In-memory four-line option ordering under age and ready-queue limits."""

from __future__ import annotations

UNITS = (38, 93, 4, 7)
_INDEX = {unit: i for i, unit in enumerate(UNITS)}


def _seq(val: object, name: str) -> list | tuple:
    if not isinstance(val, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple")
    return val


def _int(val: object, name: str) -> int:
    if type(val) is not int:
        raise TypeError(f"{name} must be an int")
    return val


def choices(x: object, scores: object, *, ready: object) -> list[int]:
    """Return available unit IDs stably ordered by descending score."""
    xv, sv, rv = _seq(x, "x"), _seq(scores, "scores"), _seq(ready, "ready")
    if len(xv) != 12:
        raise ValueError("x must have length 12")
    for j in range(12):
        v = _int(xv[j], f"x[{j}]")
        if (not 0 <= v <= 15) if j < 8 else (v not in (0, 8)):
            raise ValueError(f"x[{j}] out of range")
    if len(sv) != 4:
        raise ValueError("scores must have length 4")
    for j in range(4):
        _int(sv[j], f"scores[{j}]")
    seen: set[int] = set()
    for i, u in enumerate(rv):
        if _int(u, f"ready[{i}]") not in _INDEX or u in seen:
            raise ValueError(f"invalid or duplicate ready[{i}]: {u}")
        seen.add(u)
    if not any(xv[4:8]):
        return []
    castle = xv[11] == 8
    return sorted((u for u in rv if castle or u != 38), key=lambda u: -sv[_INDEX[u]])
