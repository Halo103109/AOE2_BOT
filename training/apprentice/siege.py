"""Public training scenes for B01-B03: a ram following its army, its escort and its target.

``make(i, variant=0, mirror=False)`` returns ``{"scene", "home", "seat", "actor", "tags"}``.
``scene`` is a ``sim.scenario.v1`` dict for ``sim.scenario.reset(scene, rules=Rules.load())``:
30 s at 4 Hz on a 32x20 land map.  ``actor`` labels the one ram the learner controls; it
gets no starting order (its engine default is ``idle``).  Other starting orders only move
background units; they are never demonstrations.  ``tags`` are diagnostic names and must
not become features, nor may ``i``, ``variant`` or any parameter drawn here.

Layout comes from ``i`` alone, so the four variants share it: two military production
buildings in opposite lanes (``primary`` near the ram, ``other`` watched by a forward
villager), a market behind them, an optional short wall with an optional gap in front of
one of them, tree clumps in midfield, a start band for the ram (``reach`` / ``sight`` /
``out`` / ``far`` from the primary) and an optional hidden group behind the market.
Variants change the tactical conditions: 0 production and market (no garrison), 1 garrison
and friendly escort, 2 detached danger (escort withdraws, hidden knights come for the
ram), 3 advance to contact (both armies push).  ``mirror`` reflects every x about the map
centre (``x -> 32 - x``) and keeps seat numbers.
"""
from __future__ import annotations

from random import Random

W, H = 32, 20
SEAT, ENEMY = 1, 2
ACTOR = "ram"
VARIANTS = ("production_market", "garrison_escort", "detached_danger", "advance_contact")
BANDS = ("reach", "sight", "out", "far")
PRODUCTION = ("barracks", "range", "stable")


def _layout(i):
    """Variant-independent geometry for layout ``i`` (unmirrored, ours on the west)."""
    r = Random(f"apprentice.siege/{i}")
    north = r.random() < 0.5  # lane of the primary building
    cy = {True: r.choice((4.5, 5.5)), False: r.choice((14.5, 15.5))}
    kinds = r.sample(PRODUCTION, 2)
    bld = {"primary": (kinds[0], r.choice((23.5, 24.5, 25.5)), cy[north]),
           "other": (kinds[1], r.choice((23.5, 24.5, 25.5)), cy[not north])}
    band = BANDS[i % 4]
    _, px, py = bld["primary"]
    gap = {"reach": 2.05, "sight": r.uniform(5.0, 6.6), "out": r.uniform(8.0, 10.0),
           "far": r.uniform(11.0, 13.0)}[band]
    ram = (px - gap, py + r.uniform(-0.6, 0.6) if band == "reach" else py + r.uniform(-1, 1))
    wall = r.choice((None, "primary", "other"))
    trees = [(r.randint(10, 14), r.choice((9, 10))) for _ in range(r.randint(0, 2))]
    return dict(bld=bld, band=band, ram=ram, wall=wall, hole=r.randint(-1, 4), trees=trees,
                hidden=r.random() < 0.5, home=(2.5, 10 + r.uniform(-1.5, 1.5)),
                to_mid=-1 if north else 1)  # from the other lane toward y=10


def _rows(trees, mirror):
    grid = [["."] * W for _ in range(H)]
    for x, y in trees:  # 2x2 clumps on rows 9-10 only: lanes and the home column stay clear
        for dx in (0, 1):
            grid[y][x + dx] = "#"
    rows = ["".join(row) for row in grid]
    return [row[::-1] for row in rows] if mirror else rows


def make(i: int, variant: int = 0, mirror: bool = False) -> dict:
    if type(i) is not int or i < 0:
        raise ValueError("i must be a non-negative int")
    if type(mirror) is not bool:
        raise ValueError("mirror must be a bool")
    if type(variant) is not int or variant not in (0, 1, 2, 3):
        raise ValueError("variant must be 0, 1, 2 or 3")
    L = _layout(i)
    v = Random(f"apprentice.siege/{i}/{variant}")
    units, orders = [], []
    sx = (lambda x: W - x) if mirror else (lambda x: x)

    def put(label, owner, kind, x, y):
        units.append({"label": label, "owner": owner, "kind": kind, "pos": [sx(x), y]})

    def order(owner, actor, verb, x, y):
        orders.append({"owner": owner, "actor": actor, "verb": verb, "point": [sx(x), y]})

    for kind, cx, cy in L["bld"].values():  # labels name kinds only, never roles
        put(kind, ENEMY, kind, cx, cy)
    put("market", ENEMY, "market", 28.0, 10.0)
    if L["wall"]:  # five tiles across the west face, sometimes with a one-tile gap
        _, cx, cy = L["bld"][L["wall"]]
        for k in range(5):
            if k != L["hole"]:
                put(f"wall_{k}", ENEMY, "wall", cx - 3, cy - 2 + k)
    rx, ry = L["ram"]
    put(ACTOR, SEAT, "ram", rx, ry)
    _, ox, oy = L["bld"]["other"]
    put("spotter", SEAT, "villager", ox - 4.3, oy + L["to_mid"] * 1.9)
    _, px, py = L["bld"]["primary"]

    if variant in (1, 2, 3):  # escort trio behind the ram, defenders beside both buildings
        for k, kind in enumerate(v.choices(("militia", "spearman", "knight"), k=3)):
            put(f"escort_{k}", SEAT, kind, rx - 2.6 - v.uniform(0, 0.3), ry + 1.1 * (k - 1))
        for site, cx, cy in L["bld"].values():
            for k, side in enumerate((-1, 1)[: v.randint(1, 2)]):
                kind = v.choice(("militia", "spearman"))
                put(f"guard_{site}_{k}", ENEMY, kind, cx + v.uniform(-1, 1), cy + side * 2.2)
    else:
        for k in range(v.randint(1, 2)):
            put(f"trader_{k}", ENEMY, "villager", 25.4, 8.9 + 2.2 * k + v.uniform(0, 0.3))

    hidden = L["hidden"] or variant == 2
    gx = 31.2 if hidden else 25.2  # behind the market (out of our sight) or west of it
    group = {0: ("militia", "militia"), 1: ("spearman", "militia"), 2: ("knight", "knight"),
             3: ("militia", "spearman", "spearman")}[variant]
    if hidden or variant == 3:
        for k, kind in enumerate(group):
            put(f"group_{k}", ENEMY, kind, gx, 8.8 + 1.2 * k + v.uniform(0, 0.2))
    if variant == 1:
        for k in range(3):
            order(SEAT, f"escort_{k}", "assault", px - 1.8, py + 1.1 * (k - 1))
    elif variant == 2:
        for k in range(3):
            order(SEAT, f"escort_{k}", "move", L["home"][0] + 1.2, L["home"][1] + 1.1 * (k - 1))
        for k in range(len(group)):
            order(ENEMY, f"group_{k}", "assault", rx + 0.8 * k, ry)
    elif variant == 3:
        for k in range(3):
            order(SEAT, f"escort_{k}", "assault", 26.0, py + (1 if py < 10 else -1) * 1.1 * k)
        for k in range(len(group)):
            order(ENEMY, f"group_{k}", "assault", 13.0, py + 1.0 * (k - 1))

    tags = [f"variant:{VARIANTS[variant]}", f"band:{L['band']}",
            f"wall:{L['wall'] or 'none'}" + (f"/gap{L['hole']}" if L["wall"] and L["hole"] >= 0 else ""),
            "threat" if variant or hidden else "safe"] + ["hidden_group"] * hidden + ["mirror"] * mirror
    scene = {"schema": "sim.scenario.v1", "map": _rows(L["trees"], mirror),
             "slots": [{"id": SEAT, "team": 1, "age": 3, "facing": -1 if mirror else 1},
                       {"id": ENEMY, "team": 2, "age": 3, "facing": 1 if mirror else -1}],
             "seed": 4 * i + variant, "hz": 4, "limit_s": 30, "units": units, "orders": orders}
    home = (float(sx(L["home"][0])), float(L["home"][1]))
    return {"scene": scene, "home": home, "seat": SEAT, "actor": ACTOR, "tags": tags}
