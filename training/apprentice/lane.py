"""Isolated escort intervention for paired short ram battles: clear the ram's attack lane.

``orders(view, actor, rules, home)`` takes the seat's ``w.observe(seat)``, the ram id,
``w.rules`` and ``home`` from ``battle.prepare``.  Only when ``actor`` is this seat's live,
finished, ungarrisoned ram whose current verb is ``attack`` does it send every own finished,
ungarrisoned, armed, land melee escort (spearman / militia / knight, no building footprint)
within 1.3 tiles of the ram's centre one ``move`` to ``home``, in id order.  It reads only
``view.own`` (never enemy contacts, memory, labels, events or outcomes), never orders the ram
and never mutates its inputs.  It merely isolates this one intervention: no claim is made of
safety or strategic benefit in a real match.
"""
from __future__ import annotations

from math import dist

from sim.model import Order

ESCORTS = ("spearman", "militia", "knight")
RADIUS = 1.3
SLACK = 1e-9  # float noise only, so x -> W - x mirrors pick the same escorts


def _escort(u, ram, types):
    spec = types.get(u.kind)
    return (u.kind in ESCORTS and spec is not None and u.finished and not u.inside and u.hp > 0
            and spec.attack > 0 and not spec.footprint and spec.medium == "land"
            and not spec.pierce and not spec.projectile and dist(u.pos, ram.pos) <= RADIUS + SLACK)


def orders(view, actor, rules, home) -> list[Order]:
    ram = next((u for u in view.own if u.id == actor), None)
    if (ram is None or ram.kind != "ram" or ram.hp <= 0 or not ram.finished or ram.inside
            or ram.order.verb != "attack"):
        return []
    point = (float(home[0]), float(home[1]))
    ids = sorted({u.id for u in view.own if _escort(u, ram, rules.types)})
    return [Order(i, "move", point=point) for i in ids]
