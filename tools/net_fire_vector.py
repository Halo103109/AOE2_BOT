"""Independent observation normalization and advice gate for defense-fire exposure."""

from __future__ import annotations

from collections.abc import Mapping

UNITS = (448, 38, 4, 7)
FORTS = (109, 79, 82)
REACH = {109: 600, 79: 800, 82: 800}
REQUIRED = (
    "mode",
    "n",
    "majority",
    "unit",
    "upgrade",
    "fort",
    "reach",
    "crew",
    "army",
    "total",
    "distance",
)


def _seq(val: object, name: str) -> list | tuple:
    if not isinstance(val, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple")
    return val


def _int(val: object, name: str) -> int:
    if type(val) is not int:
        raise TypeError(f"{name} must be an int")
    return val


def derive(frame: object) -> list[int] | None:
    """Normalize a native squad-vs-defense frame into a 12-int vector, or None."""
    if not isinstance(frame, Mapping):
        return None
    vals: dict[str, int] = {}
    for key in REQUIRED:
        if key not in frame:
            return None
        val = frame[key]
        if type(val) is not int:
            return None
        vals[key] = val

    mode = vals["mode"]
    n = vals["n"]
    majority = vals["majority"]
    unit = vals["unit"]
    upgrade = vals["upgrade"]
    fort = vals["fort"]
    reach = vals["reach"]
    crew = vals["crew"]
    army = vals["army"]
    total = vals["total"]
    distance = vals["distance"]

    if mode not in (0, 1):
        return None
    if not 1 <= n <= 8 or majority != n:
        return None
    if unit not in UNITS or upgrade != unit:
        return None
    if fort not in REACH or reach != REACH[fort]:
        return None
    if crew not in (0, 1):
        return None
    workers = total - army
    if not 0 <= army <= 4 or not 0 <= workers <= 6:
        return None
    if not reach - 250 <= distance <= reach + 500:
        return None

    band = (distance - reach + 275) // 50
    return [
        *(8 if unit == u else 0 for u in UNITS),
        *(8 if fort == f else 0 for f in FORTS),
        n,
        8 * crew,
        band,
        army,
        workers,
    ]


def recommend(x: object, scores: object) -> bool:
    """Return True only when x is a non-empty-TC vector and scores[3] > scores[2]."""
    if x is None:
        return False
    xv = _seq(x, "x")
    sv = _seq(scores, "scores")
    if len(xv) != 12:
        raise ValueError("x must have length 12")
    for i, val in enumerate(xv):
        _int(val, f"x[{i}]")
    if (
        any(v not in (0, 8) for v in xv[:7])
        or sum(xv[:4]) != 8
        or sum(xv[4:7]) != 8
        or not 1 <= xv[7] <= 8
        or xv[8] not in (0, 8)
        or not 0 <= xv[9] <= 15
        or not 0 <= xv[10] <= 4
        or not 0 <= xv[11] <= 6
    ):
        raise ValueError("x out of range")
    if len(sv) != 4:
        raise ValueError("scores must have length 4")
    for i, val in enumerate(sv):
        _int(val, f"scores[{i}]")
    return (xv[4] == 0 or xv[8] > 0) and sv[3] > sv[2]
