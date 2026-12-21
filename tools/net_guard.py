"""Offline guard for same-range archer-to-skirmisher production switches."""

from __future__ import annotations

from tools.net_options import choices


def _int(val: object, name: str) -> int:
    if type(val) is not int:
        raise TypeError(f"{name} must be an int")
    return val


def _bool(val: object, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be a bool")
    return val


def switch(
    x: object,
    scores: object,
    *,
    row: object,
    unit: object,
    demand: object,
    archer_ready: object,
    skirm_ready: object,
    food: object,
    wood: object,
    now: object,
    next_allowed: object,
) -> bool:
    """Return whether an archery-range archer order switches to skirmisher."""
    ranked = choices(x, scores, ready=(4, 7))
    r = _int(row, "row")
    u = _int(unit, "unit")
    d = _int(demand, "demand")
    ar = _bool(archer_ready, "archer_ready")
    sr = _bool(skirm_ready, "skirm_ready")
    f = _int(food, "food")
    w = _int(wood, "wood")
    t = _int(now, "now")
    nxt = _int(next_allowed, "next_allowed")
    return (
        r == 15 and u == 4 and d >= 0 and ar and sr
        and f >= 75 and w >= 35 and t >= nxt
        and x[7] >= 2 and x[2] >= 4 and 2 * x[3] < x[2]
        and ranked == [7, 4]
    )
