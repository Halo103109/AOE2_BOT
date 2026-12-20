"""The on-line controllers take one seat's immutable View and public geometry."""
from __future__ import annotations

from math import dist

from sim import Order
from .learner import predict


def visible(v):
    return [u for u in v.visible if u.owner not in v.allies]


def actors(v, roles):
    return [u for u in v.own if u.kind == roles["mounted"] and not u.inside]


def vector(v, previous_hp, roles):
    """Distances in quarter tiles. No seed, slot, hidden crew, world state or labels."""
    ours = actors(v, roles)
    seen = visible(v)
    workers = [u for u in seen if u.kind == roles["target"]]
    guards = [u for u in seen if u.kind in (roles["light"], roles["heavy"])]
    forts = [u for u in (*seen, *v.memory) if u.kind == roles["fort"] and u.owner not in v.allies]
    count = len(ours)
    hp = sum(u.hp for u in ours)

    def near(targets):
        values = (dist(a.pos, b.pos) for a in ours for b in targets)
        return round(4 * min(values, default=128))

    return dict(
        riders=count, workers=len(workers), spears=len(guards),
        pikes=sum(u.kind == roles["heavy"] for u in guards),
        spears_per_rider=round(len(guards) / max(1, count), 4),
        worker_range=near(workers),
        worker_hp=min((u.hp for u in workers), default=0),
        spear_range=near(guards), tc_range=near(forts),
        mean_hp=round(hp / max(1, count), 4),
        recent_loss=max(0, previous_hp - hp) if previous_hp is not None else 0,
    )


def decide(policy, x, model=None):
    if policy in ("clone", "shuffled"):
        return predict(model, x)
    if policy == "manual":
        return "withdraw" if x["spears"] or x["tc_range"] < 512 else "raid"
    if policy == "blind":
        return "front"
    if policy == "withdraw":
        return policy
    raise ValueError("unknown policy")


def orders(v, action, roles, width, margin, axis):
    """All actions use the same low-level targeting and move primitives."""
    if action not in ("front", "raid", "withdraw") or axis not in (-1, 1):
        raise ValueError("unexpected action or orientation")
    contacts = visible(v)
    returning = action == "withdraw"
    group = []
    for unit in actors(v, roles):
        if contacts and not returning:
            def key(u):
                return (action == "raid" and u.kind != roles["target"], u.kind == roles["fort"],
                        round(dist(unit.pos, u.pos), 6), u.id)
            order = Order(unit.id, "attack", min(contacts, key=key).id)
        else:
            x = margin if (axis == 1) == returning else width - margin
            order = Order(unit.id, "move", point=(x, unit.pos[1]))
        if order != unit.order:
            group.append(order)
    return tuple(group)


def defend(v, roles, flee_at, destination):
    """Defender knows its own fallback point and targets only current contacts."""
    seen = visible(v)
    group = []
    for u in v.own:
        order = None
        if u.kind == roles["target"] and v.tick >= v.hz * flee_at:
            if dist(u.pos, destination) > 1e-4:
                order = Order(u.id, "move", point=destination)
        if u.kind in (roles["light"], roles["heavy"]) and seen:
            enemy = min(seen, key=lambda e: (round(dist(u.pos, e.pos), 6), e.id))
            order = Order(u.id, "attack", enemy.id)
        if order and order != u.order:
            group.append(order)
    return tuple(group)


def legal(v, groups, width, height):
    own = {u.id for u in v.own if not u.inside}
    contacts = {e.id for e in visible(v)}
    used = set()
    for order in groups:
        if order.actor in used or order.actor not in own:
            raise ValueError("foreign, unavailable or duplicate actor")
        used.add(order.actor)
        if order.verb == "attack":
            if order.target not in contacts:
                raise ValueError("non-visible or allied target")
        elif order.verb == "move":
            x, y = order.point
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError("out-of-bounds intent")
        else:
            raise ValueError("unexpected tactical command")
