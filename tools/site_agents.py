"""Small, independently implemented, observation-only policies for paid projects."""
from math import dist

from sim import Order


def enemies(view):
    return [u for u in view.visible if u.owner not in view.allies]


def distance(a, b):
    return round(dist(a.pos, b.pos), 6)


def woodcutters(view):
    wood = {i for i, kind, *_ in view.resources if kind == "wood"}
    return {
        u.id: u.order.target
        for u in view.own
        if u.kind == "villager" and not u.inside and u.order.verb == "gather" and u.order.target in wood
    }


def dispatch(view, kind, policy):
    """One same-kind decision. HP is observable. Neither build ticks nor opponent orders are."""
    if policy not in ("keep", "lower_hp", "higher_hp", "pressure"):
        raise ValueError("unknown construction controller")
    sites = [s for s in view.own if s.kind == kind and not s.finished]
    if not sites or policy == "keep":
        return ()
    danger = [u for u in enemies(view) if u.kind == "knight"]

    def rank(s):
        threat = policy == "pressure" and any(distance(u, s) <= 7 for u in danger)
        return (not threat, s.hp if policy == "lower_hp" else -s.hp, s.id)

    site = min(sites, key=rank)
    reserve = woodcutters(view)
    return tuple(
        Order(u.id, "finish", site.id) for u in view.own if u.id in reserve and distance(u, site) <= 20
    )


def resume(view, previous):
    return tuple(
        Order(u.id, "gather", previous[u.id])
        for u in view.own
        if u.id in previous and u.order.verb == "idle" and not u.inside
    )


def defend(view, kind, leads):
    """Each surviving lead can enter its own completed base. Pikes cover nearby ground."""
    homes = {u.id: u for u in view.own if u.kind == kind}
    opponents = [
        c
        for c in enemies(view)
        if c.kind == "knight" and any(distance(c, h) <= 8 for h in homes.values())
    ]
    moves = []
    for u in view.own:
        if u.inside:
            continue
        order = None
        if u.kind == "pikeman":
            if opponents:
                target = min(opponents, key=lambda e: (distance(u, e), e.id))
                order = Order(u.id, "attack", target.id)
            else:
                order = Order(u.id, "guard")
        if kind == "town_center" and u.id in leads:
            home = homes.get(leads[u.id])
            if home and home.finished and home.capacity_used < 15:
                order = Order(u.id, "board", home.id)
        if order and u.order != order:
            moves.append(order)
    return tuple(moves)


def raid(view, kind, policy, fallback, limit):
    if policy not in (
        "leave",
        "structure",
        "nearest",
        "near_site",
        "working",
        "working_near",
        "guarded",
    ):
        raise ValueError("unknown raiding controller")
    seen = enemies(view)
    workers = [u for u in seen if u.kind == "villager"]
    sites = [s for s in seen if s.kind == kind]
    if policy in ("near_site", "working_near", "guarded"):
        workers = [
            u
            for u in workers
            if any(s.owner == u.owner and not s.finished and distance(s, u) <= limit for s in sites)
        ]
    if policy in ("working", "working_near", "guarded"):
        workers = [u for u in workers if u.id in view.building_workers]
    if policy == "leave" or (policy == "guarded" and any(u.kind == "pikeman" for u in seen)):
        workers = []
    targets = sites if policy == "structure" else workers
    orders = []
    for u in view.own:
        if u.kind != "knight" or u.inside:
            continue
        if targets:
            chosen = min(targets, key=lambda t: (distance(u, t), t.id))
            o = Order(u.id, "attack", chosen.id)
        elif abs(u.pos[0] - fallback) > 1e-5:
            if u.order.verb == "move" and u.order.point[0] == fallback:
                continue
            o = Order(u.id, "move", point=(fallback, u.pos[1]))
        else:
            o = Order(u.id, "idle")
        if o != u.order:
            orders.append(o)
    return tuple(orders)


def pressure(view, objective, kind):
    """Exercise a specified public location, using only targets seen by this side."""
    targets = [u for u in enemies(view) if u.kind in ("villager", kind) and dist(u.pos, objective) <= 5]
    orders = []
    for u in view.own:
        if u.kind != "knight":
            continue
        if targets:
            chosen = min(targets, key=lambda t: (t.kind != "villager", distance(u, t), t.id))
            o = Order(u.id, "attack", chosen.id)
        elif dist(u.pos, objective) > 3.3:
            o = Order(u.id, "move", point=objective)
        else:
            o = Order(u.id, "idle")
        if o != u.order:
            orders.append(o)
    return tuple(orders)
