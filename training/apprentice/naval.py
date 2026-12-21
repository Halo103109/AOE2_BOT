"""Deterministic naval apprentice scenarios for N02, N03, and N04.

Public synthetic layouts built solely for ``sim.scenario.reset(scene, rules=Rules.load())``.
Initial orders drive environment dynamics only and are never demonstrations.
Diagnostic ``tags`` are for analysis only and must not be fed into policy features.
"""
from __future__ import annotations

from hashlib import sha256
from random import Random

WIDTH, HEIGHT, WATER_Y = 30, 18, 6
LIMIT_S, HZ = 30.0, 4
ACTOR = "actor"
SEATS = ((1, 2), (2, 1), (2, 7), (3, 6))


def _rng(i: int) -> Random:
    digest = sha256(f"apprentice.naval.v1:{i}".encode("ascii")).digest()
    return Random(int.from_bytes(digest[:8], "big"))


def _q(value: float, lo: float, hi: float) -> float:
    snapped = max(lo, min(hi, round(value * 8.0) / 8.0))
    if snapped.is_integer():
        snapped = snapped + 0.125 if snapped + 0.125 <= hi else snapped - 0.125
    return snapped


def _pt(x: float, y: float) -> tuple[float, float]:
    return (_q(x, 1.125, WIDTH - 1.125), _q(y, WATER_Y + 0.625, HEIGHT - 1.125))


def _rows(cove_left: int, cove_right: int, headland_x: int | None = None) -> list[str]:
    lo, hi = max(1, cove_left), min(WIDTH - 1, cove_right)
    shore = "".join("~" if lo <= x < hi else "." for x in range(WIDTH))
    rows = ["." * WIDTH] * (WATER_Y - 1) + [shore] + ["~" * WIDTH] * (HEIGHT - WATER_Y)
    if headland_x is not None:
        hx = max(12, min(WIDTH - 4, headland_x))
        for y in range(WATER_Y - 1, WATER_Y + 4):
            rows[y] = rows[y][:hx] + "." * (WIDTH - hx)
    return rows


def _add(units: list, orders: list, label: str, owner: int, kind: str,
         pos: tuple[float, float], verb: str = "", point: tuple[float, float] | None = None,
         hp: int | None = None) -> None:
    row = {"label": label, "owner": owner, "kind": kind, "pos": [pos[0], pos[1]]}
    if hp is not None:
        row["hp"] = hp
    units.append(row)
    if verb:
        order = {"owner": owner, "actor": label, "verb": verb}
        if point is not None:
            order["point"] = [point[0], point[1]]
        orders.append(order)


def _n02(i: int, variant: int, seat: int, foe: int, rng: Random):
    jx, jy = rng.uniform(-0.375, 0.375), rng.uniform(-0.375, 0.375)
    cx = 19 + (i // 3) % 2
    ax, ay = _pt(cx - 7.625 + rng.uniform(-0.125, 0.125), 9.125 + jy)
    home = _pt(3.625 + jx, 14.25 + jy * 0.5)
    cove_l = 2 + (i // 3) % 3
    rows = _rows(cove_l, cove_l + 4 + (i // 6) % 3, headland_x=cx - 2)

    units, orders = [], []
    _add(units, orders, ACTOR, seat, "galley", (ax, ay))
    flank_kind = "fishing_ship" if (i // 3) % 2 == 0 else "galley"
    flank_pos = _pt(ax - 5.375, ay + 3.25)
    decoy_pos = _pt(ax + (4.25 if variant == 3 else 5.875), ay + 2.875)
    decoy_dest = _pt(cx + (6.5 if variant == 2 else 3.5), 13.625 + jy * 0.5)

    if variant in (1, 3):
        _add(units, orders, "fort", foe, "castle", (float(cx), 8.0))
    elif variant == 2:
        _add(units, orders, "fort", foe, "castle", (float(cx + 4), 8.0))
        if (i // 3) % 2 == 1:
            _add(units, orders, "ambush", foe, "fire_ship", _pt(cx + 3.5, 13.5), "assault", _pt(cx + 1.5, 13.0))

    _add(units, orders, "decoy", foe, "galley", decoy_pos, "move", decoy_dest, hp=60 + (i % 4) * 5)
    _add(units, orders, "flank", foe, flank_kind, flank_pos, "move",
         _pt(flank_pos[0] - 2.25, flank_pos[1] + 2.0), hp=30 if flank_kind == "fishing_ship" else 50)
    tail = (("out_of_range", "safe_chase"), ("out_of_range", "visible_fort"),
            ("out_of_range", "hidden_fort"), ("in_range", "visible_fort"))[variant]
    return rows, units, orders, home, ["N02", "shore_lure", *tail]


def _n03(i: int, variant: int, seat: int, foe: int, rng: Random):
    jx, jy = rng.uniform(-0.625, 0.625), rng.uniform(-0.5, 0.5)
    dock_x = 6.5 + ((i // 3) % 2)
    ax, ay = _pt(13.625 + jx, 11.25 + jy)
    home = _pt(3.125 + jx * 0.4, 13.25 + jy * 0.4)
    rows = _rows(int(dock_x - 2.5), int(dock_x + 3.5) + (i // 6) % 3)

    heavy = "fire_ship" if (i // 3) % 2 else "galley"
    heavy_hp = 70 if heavy == "fire_ship" else 80
    extra = (i // 6) % 2
    patrol, rally_pt, push_out = _pt(home[0] + 4.0, home[1]), _pt(home[0] + 4.75, home[1]), _pt(ax + 7.5, ay)

    units, orders = [], []
    _add(units, orders, "dock", seat, "dock", (dock_x, 7.5))
    _add(units, orders, ACTOR, seat, "galley", (ax, ay))

    if variant == 0:
        allies = [_pt(home[0] + 1.875, home[1] - 1.5), _pt(home[0] + 1.875, home[1] + 1.5)]
        if extra or heavy == "fire_ship":
            allies.append(_pt(home[0] + 0.75, home[1] + 0.125))
        if extra:
            allies.append(_pt(home[0] + 0.75, home[1] + 2.25))
        for k, pos in enumerate(allies):
            _add(units, orders, f"ally_{k}", seat, "galley", pos, "assault", _pt(home[0] + 2.125, home[1]))
        _add(units, orders, "foe_0", foe, "galley", _pt(ax + 6.625, ay - 1.375), "assault", patrol, hp=80)
        _add(units, orders, "foe_1", foe, heavy, _pt(ax + 7.125, ay + 1.5), "assault", patrol, hp=heavy_hp)
        if extra:
            _add(units, orders, "foe_2", foe, "galley", _pt(ax + 7.5, ay + 0.125), "assault", patrol, hp=75)
        tags = ["N03", "harbor_rally", "out_of_range", "outnumbered"]
    elif variant == 1:
        allies = [_pt(ax + 1.25, ay - 1.625), _pt(ax + 1.25, ay + 1.625)]
        if extra:
            allies.append(_pt(ax - 1.375, ay + 0.25))
        for k, pos in enumerate(allies):
            _add(units, orders, f"ally_{k}", seat, "galley", pos, "assault", push_out)
        _add(units, orders, "foe_0", foe, "galley", _pt(ax + 6.375, ay - 1.25), "assault", patrol)
        _add(units, orders, "foe_1", foe, "galley", _pt(ax + 6.625, ay + 1.25), "assault", patrol)
        tags = ["N03", "harbor_rally", "out_of_range", "rallied_counter"]
    elif variant == 2:
        for k, pos in enumerate((_pt(home[0] + 2.75, home[1] - 1.375),
                                 _pt(home[0] + 2.75, home[1] + 1.5), _pt(home[0] + 1.5, home[1] + 0.125))):
            _add(units, orders, f"ally_{k}", seat, "galley", pos, "assault", rally_pt)
        _add(units, orders, "foe_0", foe, "galley", _pt(ax + 6.375, ay - 0.25), "assault", patrol)
        _add(units, orders, "foe_1", foe, "galley", _pt(ax + 9.75, ay - 1.625), "assault", patrol)
        _add(units, orders, "foe_2", foe, heavy, _pt(ax + 10.25, ay + 1.625), "assault", patrol, hp=heavy_hp)
        tags = ["N03", "harbor_rally", "out_of_range", "hidden_reinforce"]
    else:
        _add(units, orders, "ally_0", seat, "galley", _pt(ax + 0.875, ay - 1.75), "assault", _pt(ax + 5.0, ay - 1.5))
        _add(units, orders, "ally_1", seat, "galley", _pt(home[0] + 2.75, home[1] + 1.25), "assault", rally_pt)
        _add(units, orders, "foe_0", foe, "galley", _pt(ax + 4.375, ay - 1.5), "assault", patrol, hp=75)
        _add(units, orders, "foe_1", foe, heavy, _pt(ax + 6.75, ay + 2.375), "assault", patrol, hp=heavy_hp)
        tags = ["N03", "harbor_rally", "in_range", "split_flank"]
    return rows, units, orders, home, tags


def _n04(i: int, variant: int, seat: int, foe: int, rng: Random):
    jx, jy = rng.uniform(-0.5, 0.5), rng.uniform(-0.375, 0.375)
    ax, ay = _pt(10.375 + jx, 11.75 + jy)
    home = _pt(3.125 + jx * 0.4, 13.25 + jy * 0.4)
    rows = _rows(3 + (i // 3) % 3, 10 + (i // 6) % 3)

    south_open = (i // 3) % 2 == 0
    heavy = "fire_ship" if (i // 3) % 2 else "galley"
    units, orders = [], []
    _add(units, orders, "dock", seat, "dock", (6.5, 7.5))
    _add(units, orders, ACTOR, seat, "galley", (ax, ay))

    if variant == 0:
        for k, (dx, dy, ty) in enumerate(((6.625, -3.375, 3.25), (7.375, 0.0, 0.0), (6.625, 3.375, -3.25))):
            _add(units, orders, f"blk_{k}", foe, "fire_ship", _pt(ax + dx, ay + dy), "assault", _pt(ax + 9.5, ay + ty))
        tags = ["N04", "dock_blockade", "out_of_range", "sealed"]
    elif variant in (1, 2):
        s = -1.0 if south_open else 1.0
        _add(units, orders, "blk_0", foe, "fire_ship", _pt(ax + 6.625, ay + 3.625 * s), "assault", _pt(ax + 10.5, ay + 3.875 * s))
        _add(units, orders, "blk_1", foe, "fire_ship", _pt(ax + 7.25, ay + 1.625 * s), "assault", _pt(ax + 11.0, ay + 2.0 * s))
        gap_y, gap_y2, gap_tag = (16.125, 14.625, "south_gap") if south_open else (7.375, 8.875, "north_gap")
        if variant == 2:
            _add(units, orders, "amb_0", foe, "fire_ship", _pt(ax + 10.25, gap_y), "assault", _pt(ax + 14.5, gap_y))
            _add(units, orders, "amb_1", foe, heavy, _pt(ax + 11.5, gap_y2), "assault", _pt(ax + 15.5, gap_y2))
            tags = ["N04", "dock_blockade", "out_of_range", "hidden_ambush", gap_tag]
        else:
            tags = ["N04", "dock_blockade", "out_of_range", "wing_gap", gap_tag]
    else:
        push = _pt(ax + 7.5, ay)
        _add(units, orders, "ally_0", seat, "galley", _pt(ax + 0.625, ay + 2.0), "assault", push)
        _add(units, orders, "ally_1", seat, "galley", _pt(ax + 0.625, ay - 2.0), "assault", push)
        _add(units, orders, "blk_0", foe, "galley", _pt(ax + 4.375, ay + 0.125), "guard", hp=75)
        _add(units, orders, "blk_1", foe, "fire_ship", _pt(ax + 6.625, ay - 3.375), "assault", _pt(ax + 10.0, ay - 2.0))
        _add(units, orders, "blk_2", foe, "galley", _pt(ax + 6.625, ay + 3.375), "guard")
        tags = ["N04", "dock_blockade", "in_range", "allied_breakout"]
    return rows, units, orders, home, tags


def make(i: int, variant: int = 0, mirror: bool = False) -> dict:
    """Build one deterministic naval scenario (N02/N03/N04) for ``sim.scenario.reset``."""
    if type(i) is not int or i < 0:
        raise ValueError(f"i must be an integer >= 0, got {i!r}")
    if type(variant) is not int or variant not in (0, 1, 2, 3):
        raise ValueError(f"variant must be 0, 1, 2 or 3, got {variant!r}")
    if type(mirror) is not bool:
        raise ValueError(f"mirror must be a bool, got {mirror!r}")

    seat, foe = SEATS[i % len(SEATS)]
    rows, units, orders, home, tags = (_n02, _n03, _n04)[i % 3](i, variant, seat, foe, _rng(i))
    facing = -1 if mirror else 1
    if mirror:
        rows = [row[::-1] for row in rows]
        home = (WIDTH - home[0], home[1])
        for row in units:
            row["pos"] = [WIDTH - row["pos"][0], row["pos"][1]]
        for row in orders:
            if "point" in row:
                row["point"] = [WIDTH - row["point"][0], row["point"][1]]

    scene = {
        "schema": "sim.scenario.v1",
        "map": rows,
        "slots": [
            {"id": seat, "team": 1, "age": 3, "facing": facing},
            {"id": foe, "team": 2, "age": 3, "facing": -facing},
        ],
        "seed": 1000 + i * 16 + variant,
        "hz": HZ,
        "victory": "sandbox",
        "limit_s": LIMIT_S,
        "units": units,
        "orders": orders,
    }
    return {"scene": scene, "home": home, "seat": seat, "actor": ACTOR, "tags": tags}
