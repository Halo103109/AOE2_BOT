"""Exact-integer reference for ``training.apprentice.camp_teacher.features``.

Same keys and meaning as the teacher, but every coordinate is a non-negative
int in hundredths of a tile and nothing goes through floats: centroids stay
rational, distances use ``math.isqrt`` and ``*_tenths`` round half to even
exactly.  The camp is assumed to cost wood only.

``workers``: (x, y) of own villagers confirmed in the local work area and not
inside a building; ``depots``: (x, y) of own finished drop sites accepting
``resource``; ``nodes``: visible (x, y, amount) of that resource.  Nodes with
amount 0 are dropped, as the teacher drops them.  Duplicate points are kept.
"""
from __future__ import annotations

from math import isqrt

RESOURCES = ("wood", "gold", "stone")
NEAR = 800  # depots_within_8: eight tiles in hundredths


def _int(v, name):
    if type(v) is not int or v < 0:  # rejects bool, float and negatives
        raise ValueError(f"{name} must be a non-negative int, got {v!r}")
    return v


def _points(seq, size, name):
    if not isinstance(seq, (tuple, list)):
        raise ValueError(f"{name} must be a list or tuple of {size}-tuples")
    out = []
    for p in seq:
        if not isinstance(p, (tuple, list)) or len(p) != size:
            raise ValueError(f"{name} entries must have {size} ints, got {p!r}")
        out.append(tuple(_int(v, name) for v in p))
    return out


def _round_sqrt(q: int, k: int) -> int:
    """round(sqrt(q) / k) with exact ties to even."""
    r = isqrt(q) // k
    t = 4 * q - ((2 * r + 1) * k) ** 2
    return r + (t > 0 or (t == 0 and r % 2 == 1))


def _d2(ax, ay, bx, by):
    return (ax - bx) ** 2 + (ay - by) ** 2


def features(resource, workers, depots, nodes, wood, cost) -> dict[str, int]:
    """Decision-time camp features; see the module docstring for units."""
    if type(resource) is not str or resource not in RESOURCES:
        raise ValueError(f"resource must be one of {RESOURCES}")
    workers = _points(workers, 2, "workers")
    depots = _points(depots, 2, "depots")
    patch = [n for n in _points(nodes, 3, "nodes") if n[2] > 0]
    wood, cost = _int(wood, "wood"), _int(cost, "cost")
    if not workers or not depots or not patch:
        raise ValueError("decision view lacks workers, an accepting depot or a visible patch")
    m, n = len(workers), len(patch)
    sx, sy = sum(p[0] for p in patch), sum(p[1] for p in patch)  # centroid = (sx/n, sy/n)
    wx, wy = sum(p[0] for p in workers), sum(p[1] for p in workers)
    hauls = [min(_d2(x, y, dx, dy) for dx, dy in depots) for x, y, _ in patch]
    amount = sum(p[2] for p in patch)
    x = {
        "workers": m,
        "patch_nodes": n,
        "patch_amount": amount,
        "amount_per_worker": amount // m,
        "haul_min_tenths": _round_sqrt(min(hauls), 10),
        "haul_max_tenths": _round_sqrt(max(hauls), 10),
        "accepting_depots": len(depots),
        "depots_within_8": sum(_d2(n * dx, n * dy, sx, sy) <= (NEAR * n) ** 2 for dx, dy in depots),
        "crew_to_patch_tenths": _round_sqrt(_d2(n * wx, n * wy, m * sx, m * sy), 10 * m * n),
        "spread_tenths": _round_sqrt(max(_d2(n * px, n * py, sx, sy) for px, py, _ in patch), 10 * n),
        "cost_wood": cost,
        "bank_margin": wood - cost if cost else 0,
    }
    if resource != "wood":  # E04 mining camp
        x["stone"] = int(resource == "stone")
    return x
