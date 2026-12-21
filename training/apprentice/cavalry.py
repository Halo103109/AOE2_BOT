"""Deterministic cavalry raid scenarios (L02, L03, L04) for apprentice training."""
from __future__ import annotations

from hashlib import sha256
from math import hypot
from random import Random

WIDTH = 32
HEIGHT = 20
SEAT = 1
ENEMY = 2
ACTOR = "knight"
_HALF = {"town_center": 2.0, "lumber_camp": 1.0, "mining_camp": 1.0, "house": 1.0, "tower": 1.0}

_TAGS: dict[tuple[int, int], tuple[str, ...]] = {
    (0, 0): ("L04", "infantry_screen", "militia_screen", "safe", "out_of_range", "two_sided"),
    (0, 1): ("L02", "L04", "infantry_screen", "spear_screen", "threat", "two_sided"),
    (0, 2): ("L02", "L04", "infantry_screen", "hidden_enemy", "threat", "two_sided"),
    (0, 3): ("L02", "L04", "infantry_screen", "allied_ranged", "threat", "two_sided"),
    (1, 0): ("L02", "L03", "spear_intercept", "in_range", "threat", "two_sided"),
    (1, 1): ("L02", "L03", "spear_intercept", "hidden_enemy", "threat", "two_sided"),
    (1, 2): ("L04", "spear_intercept", "safe", "out_of_range", "two_sided"),
    (1, 3): ("L02", "L03", "spear_intercept", "retreat_reengage", "threat", "two_sided"),
    (2, 0): ("L03", "L04", "tc_lure", "tc_garrisoned", "out_of_range", "hidden_enemy", "threat", "two_sided"),
    (2, 1): ("L03", "L04", "tc_lure", "tc_empty", "safe", "out_of_range", "two_sided"),
    (2, 2): ("L03", "tc_lure", "tc_garrisoned", "in_range", "retreat_reengage", "threat", "two_sided"),
    (2, 3): ("L02", "L03", "L04", "tc_lure", "tc_garrisoned", "out_of_range", "hidden_enemy", "threat", "two_sided"),
    (3, 0): ("L04", "solo_worker", "safe", "out_of_range", "two_sided"),
    (3, 1): ("L04", "L02", "solo_worker", "hidden_enemy", "retreat_reengage", "threat", "two_sided"),
    (3, 2): ("L03", "L04", "solo_worker", "tower_guard", "out_of_range", "hidden_enemy", "threat", "two_sided"),
    (3, 3): ("L04", "solo_worker", "safe", "out_of_range", "two_sided"),
    (4, 0): ("L02", "L03", "L04", "retreat_reengage", "in_range", "threat", "two_sided"),
    (4, 1): ("L02", "L03", "retreat_reengage", "hidden_enemy", "threat", "two_sided"),
    (4, 2): ("L04", "retreat_reengage", "tc_empty", "safe", "out_of_range", "two_sided"),
    (4, 3): ("L02", "L03", "retreat_reengage", "tc_garrisoned", "in_range", "allied_ranged", "threat", "two_sided"),
}


def _q(value: float) -> float:
    return round(value * 16) / 16


def _clamp(x: float, y: float) -> tuple[float, float]:
    return _q(max(1.25, min(WIDTH - 1.25, x))), _q(max(1.25, min(HEIGHT - 1.25, y)))


def _seed(key: str) -> int:
    return int.from_bytes(sha256(key.encode("utf-8")).digest()[:8], "big") & 0x7FFFFFFF


def _mx(point: tuple[float, float]) -> tuple[float, float]:
    return _q(WIDTH - point[0]), point[1]


def _mirror(scene: dict, home: tuple[float, float]) -> tuple[dict, tuple[float, float]]:
    slots = [{**s, "facing": -s["facing"]} for s in scene["slots"]]
    units = [{**u, "pos": _mx(u["pos"])} for u in scene["units"]]
    nodes = [{**n, "pos": _mx(n["pos"])} for n in scene["nodes"]]
    orders = [({**o, "point": _mx(o["point"])} if "point" in o else dict(o)) for o in scene["orders"]]
    return {**scene, "slots": slots, "units": units, "nodes": nodes, "orders": orders}, _mx(home)


def _clear(pos: tuple[float, float], boxes: list[tuple[float, float, float]],
           taken: list[tuple[float, float]], min_gap: float = 0.95) -> tuple[float, float]:
    x, y = _clamp(*pos)
    def ok(px: float, py: float) -> bool:
        return (all(abs(px - bx) >= h + 0.55 or abs(py - by) >= h + 0.55 for bx, by, h in boxes)
                and all(hypot(px - tx, py - ty) >= min_gap for tx, ty in taken))
    if ok(x, y):
        return x, y
    for step in range(1, 20):
        d = step * 0.25
        for dx, dy in ((0, d), (0, -d), (-d, 0), (d, 0), (-d, d), (-d, -d), (d, d), (d, -d)):
            cand = _clamp(x + dx, y + dy)
            if ok(*cand):
                return cand
    raise ValueError(f"cannot place entity cleanly near {pos}")


def _build(i: int, variant: int) -> tuple[dict, tuple[float, float], list[str]]:
    rng = Random(_seed(f"apprentice-cavalry-v1:{i}"))
    family, side = i % 5, (1 if (i // 5) % 2 == 0 else -1)
    sx, sy = rng.choice((-1, 0, 1)), rng.choice((-1, 0, 1))
    j = lambda span=4: rng.randint(-span, span) / 16
    y_of = lambda off, span=3: 10.0 + sy + side * off + j(span)
    buildings, mobiles, nodes, orders, boxes, taken = [], [], [], [], [], []

    def bldg(label: str, kind: str, bx: int, by: int, **extra) -> None:
        buildings.append({"label": label, "owner": ENEMY, "kind": kind, "pos": (float(bx), float(by)), **extra})
        boxes.append((float(bx), float(by), _HALF[kind]))

    def unit(label: str, owner: int, kind: str, x: float, y: float, **extra) -> tuple[float, float]:
        pos = _clear((x, y), boxes, taken)
        mobiles.append({"label": label, "owner": owner, "kind": kind, "pos": pos, **extra})
        taken.append(pos)
        return pos

    def node(label: str, kind: str, x: float, y: float) -> None:
        pos = _clear((x, y), boxes, taken, min_gap=0.8)
        nodes.append({"label": label, "kind": kind, "pos": pos, "amount": 350})
        taken.append(pos)

    def act(label: str, owner: int, kind: str, x: float, y: float, verb: str, **order_extra) -> None:
        unit(label, owner, kind, x, y)
        if "point" in order_extra:
            order_extra["point"] = _clear(order_extra["point"], boxes, [], min_gap=0.0)
        orders.append({"owner": owner, "actor": label, "verb": verb, **order_extra})

    def pair(prefix: str, owner: int, kind: str, pts: tuple[tuple[float, float], ...],
             verb: str, dst=None) -> None:
        for n, (px, py) in enumerate(pts, 1):
            extra = {"point": dst(n, py)} if dst else {}
            act(f"{prefix}_{n}", owner, kind, px + j(3), y_of(py), verb, **extra)

    home = _clamp(1.375 + j(2), 10.0 + sy - side * (1.8 if family in (0, 1, 3) else 0.8) + j(3))

    if family == 0:  # Infantry-screened workers (L02, L04)
        ck = "mining_camp" if i % 2 == 0 else "lumber_camp"
        bldg("camp", ck, 24 + sx, 10 + sy + side * 3)
        kp = unit(ACTOR, SEAT, "knight", 12.6 + sx + j(3), y_of(0.0))
        node("site", "gold" if ck == "mining_camp" else "wood", 21.0 + sx + j(3), y_of(2.4))
        act("worker_a", ENEMY, "villager", 18.6 + sx + j(3), y_of(1.8), "gather", target="site")
        act("worker_b", ENEMY, "villager", 16.4 + sx + j(3), y_of(-3.0), "move", point=(23.6 + sx + j(5), y_of(-2.8)))
        if variant == 0:
            pair("guard", ENEMY, "militia", ((17.0 + sx, 1.0), (17.4 + sx, 2.2)),
                 "assault", lambda _, dy: (kp[0] + 1.8, y_of(dy)))
        elif variant == 1:
            pair("spear", ENEMY, "spearman", ((17.4 + sx, 0.9), (17.6 + sx, 2.2)),
                 "assault", lambda _, dy: (kp[0] + 1.0, y_of(dy)))
        elif variant == 2:
            act("spear_1", ENEMY, "spearman", 17.6 + sx + j(3), y_of(1.4), "assault", point=(kp[0] + 1.4, y_of(1.4)))
            pair("pike_h", ENEMY, "pikeman", ((21.8 + sx, 1.0), (22.4 + sx, 2.2)),
                 "assault", lambda _, dy: (kp[0] + 2.2, y_of(dy)))
        else:
            pair("ally_xbow", SEAT, "crossbowman", ((7.8 + sx, -0.8), (7.8 + sx, 0.4), (7.8 + sx, 1.6)), "guard")
            pair("pike", ENEMY, "pikeman", ((17.4 + sx, 0.9), (17.6 + sx, 2.2)),
                 "assault", lambda _, dy: (kp[0] - 0.8, y_of(dy)))

    elif family == 1:  # Spear intercept & kite/re-engage (L02, L03, L04)
        bldg("house", "house", 26 + sx, 10 + sy + side * 2)
        kp = unit(ACTOR, SEAT, "knight", 12.6 + sx + j(3), y_of(0.4))
        act("worker_near", ENEMY, "villager", 16.8 + sx + j(3), y_of(1.8), "move", point=(24.2 + sx + j(5), y_of(2.0)))
        act("worker_flank", ENEMY, "villager", 16.0 + sx + j(3), y_of(-3.0), "move", point=(24.2 + sx + j(5), y_of(-3.0)))
        if variant == 0:
            pair("spear", ENEMY, "spearman", ((17.2 + sx, 2.8), (18.0 + sx, 3.6)),
                 "assault", lambda _, __: (kp[0] + 1.4, y_of(1.0)))
        elif variant == 1:
            act("spear_1", ENEMY, "spearman", 17.4 + sx + j(3), y_of(3.0), "assault", point=(kp[0] + 1.6, y_of(1.2)))
            act("pike_h", ENEMY, "pikeman", 21.4 + sx + j(3), y_of(-1.8), "assault", point=(kp[0] + 2.4, y_of(-1.6)))
        elif variant == 2:
            act("archer_1", ENEMY, "archer", 17.8 + sx + j(3), y_of(1.2), "guard")
        else:
            pair("pike", ENEMY, "pikeman", ((17.3 + sx, 2.6), (18.1 + sx, 3.4)),
                 "assault", lambda _, __: (11.2 + sx + j(3), y_of(3.4)))

    elif family == 2:  # Town center lure & chase stop (L03, L04)
        tc_x, tc_y = 22 + sx, 10 + sy + side * 4
        bldg("tc", "town_center", tc_x, tc_y, garrison=0 if variant == 1 else 6 + (i % 5))
        kp = unit(ACTOR, SEAT, "knight", (16.8 if variant == 2 else 12.2) + sx + j(3), y_of(1.4 if variant == 2 else 0.0, 2))
        act("worker_bait", ENEMY, "villager", (18.8 if variant == 2 else 16.0) + sx + j(3), y_of(1.2, 2),
            "move", point=(tc_x + 3.5, y_of(1.2, 2)))
        node("outer_gold", "gold", 16.8 + sx + j(3), y_of(-5.2, 2))
        act("worker_outer", ENEMY, "villager", 15.2 + sx + j(3), y_of(-4.4, 2), "gather", target="outer_gold")
        if variant == 3:
            act("spear_h", ENEMY, "spearman", tc_x + 2.6 + j(3), y_of(0.6), "assault", point=(15.4 + sx, y_of(-4.2)))

    elif family == 3:  # Solo killable worker & outer camp raid (L04, L02, L03)
        ck = "lumber_camp" if i % 2 == 0 else "mining_camp"
        bldg("camp", ck, 20 + sx, 10 + sy + side * 2)
        if variant == 2:
            bldg("tower", "tower", 21 + sx, 10 + sy + side * 5)
        unit(ACTOR, SEAT, "knight", 11.0 + sx + j(3), y_of(0.0))
        node("site", "wood" if ck == "lumber_camp" else "gold", 17.0 + sx + j(3), y_of(2.6, 2))
        act("worker_solo", ENEMY, "villager", 15.4 + sx + j(3), y_of(2.0, 2), "gather", target="site")
        if variant == 3:
            act("archer_1", ENEMY, "archer", 16.0 + sx + j(3), y_of(-1.8, 2), "guard")
        else:
            act("worker_far", ENEMY, "villager", 14.4 + sx + j(3), y_of(-4.2, 2), "move", point=(20.8 + sx + j(5), y_of(-4.6, 2)))
            if variant == 1:
                pair("spear_h", ENEMY, "spearman", ((20.2 + sx, -0.4), (20.9 + sx, 0.8)),
                     "assault", lambda n, _: (15.6 + sx, y_of(1.8 - n * 0.4)))

    else:  # Retreat & re-engage under pressure (L03, L02, L04)
        tc_x, tc_y = 23 + sx, 10 + sy + side * 4
        bldg("tc", "town_center", tc_x, tc_y, garrison=0 if variant == 2 else 6 + (i % 4))
        kp = unit(ACTOR, SEAT, "knight", (17.2 if variant == 3 else 13.8) + sx + j(3),
                  y_of(1.4 if variant == 3 else 0.0, 2), **({"hp": 70} if variant == 3 else {}))
        act("worker_north", ENEMY, "villager", 18.2 + sx + j(3), y_of(1.2, 2), "move", point=(tc_x + 3.2, y_of(1.2, 2)))
        act("worker_south", ENEMY, "villager", 15.8 + sx + j(3), y_of(-4.2, 2), "move", point=(22.5 + sx + j(5), y_of(-4.6, 2)))
        if variant == 0:
            pair("spear", ENEMY, "spearman", ((18.8 + sx, 0.4), (19.4 + sx, 1.8)),
                 "assault", lambda _, dy: (kp[0] + 1.0, y_of(dy)))
        elif variant == 1:
            pair("pike_h", ENEMY, "pikeman", ((22.2 + sx, -0.8), (23.0 + sx, -2.0)),
                 "assault", lambda n, _: (kp[0] - 0.5, y_of(1.2 - n * 1.4)))
        elif variant == 2:
            act("militia_1", ENEMY, "militia", 17.0 + sx + j(3), y_of(2.2, 2), "guard")
        else:
            pair("ally_xbow", SEAT, "crossbowman", ((6.6 + sx, -2.0), (6.6 + sx, -0.8)), "guard")
            act("spear_1", ENEMY, "spearman", 19.6 + sx + j(3), y_of(0.4, 2), "assault", point=(kp[0] - 0.8, y_of(0.4)))

    scene = {
        "schema": "sim.scenario.v1", "map": {"width": WIDTH, "height": HEIGHT},
        "slots": [{"id": SEAT, "age": 3, "facing": 1}, {"id": ENEMY, "age": 3, "facing": -1}],
        "seed": _seed(f"apprentice-cavalry-v1-sim:{i}:{variant}"), "hz": 4, "limit_s": 30,
        "units": buildings + mobiles, "nodes": nodes, "orders": orders,
    }
    return scene, home, list(_TAGS[family, variant])


def make(i: int, variant: int = 0, mirror: bool = False) -> dict:
    """Build a deterministic sim.scenario.v1 cavalry raid task for (i, variant, mirror)."""
    if type(i) is not int or i < 0:
        raise ValueError(f"i must be an int >= 0, got {i!r}")
    if type(variant) is not int or variant not in (0, 1, 2, 3):
        raise ValueError(f"variant must be in 0..3, got {variant!r}")
    if type(mirror) is not bool:
        raise ValueError(f"mirror must be a bool, got {mirror!r}")
    scene, home, tags = _build(i, variant)
    if mirror:
        scene, home = _mirror(scene, home)
    return {"scene": scene, "home": home, "seat": SEAT, "actor": ACTOR, "tags": tags}
