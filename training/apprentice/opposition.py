"""Stateless, view-only synthetic opposition policies for apprentice sparring.

Exposes ``policy(rules, home, mode='hold') -> callable(view) -> tuple[Order, ...]``.
Uses only the seat's own ``sim.View`` visible contacts, own unit state, and
public ``sim.Rules`` (never scenario tags, unit ID conventions, map ground truth,
or hidden coordinates). Synthetic offline sparring opponent only; makes no claim
about official or third-party AI behavior.
"""
from __future__ import annotations

from math import dist, isfinite

from sim import Order, Rules, View
from sim.combat import can_target

MODES = ("hold", "press", "bait")
SAFE_HOME_RADIUS = 2.5
RETREAT_STEP = 3.5
POUNCE_RANGE = 6.5
HOME_DEFENSE_RANGE = 7.5
BASE_THREAT_RANGE = 6.0


def _valid_point(point) -> tuple[float, float]:
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise ValueError("home must be a 2D (x, y) point")
    x, y = point
    if (type(x) not in (int, float) or type(y) not in (int, float)
            or not (isfinite(x) and isfinite(y) and x >= 0 and y >= 0)):
        raise ValueError("home coordinates must be finite non-negative numbers")
    return float(x), float(y)


def _is_mobile(spec) -> bool:
    return not spec.footprint and spec.speed > 0


def _is_combat(spec) -> bool:
    return _is_mobile(spec) and not spec.gathers and not spec.transport and spec.attack > 0


def _is_threat(enemy, espec, uspec) -> bool:
    return espec.attack > 0 and (not espec.footprint or enemy.finished) and can_target(espec, uspec)


def _is_threatened(unit, uspec, enemies, pub) -> bool:
    return any(
        _is_threat(e, pub[e.kind], uspec) and dist(unit.pos, e.pos) <= max(BASE_THREAT_RANGE, pub[e.kind].reach + 2.0)
        for e in enemies
    )


def _short_retreat(pos: tuple[float, float], home: tuple[float, float]) -> tuple[float, float]:
    d = dist(pos, home)
    if d <= RETREAT_STEP:
        return home
    t = RETREAT_STEP / d
    x, y = pos[0] + (home[0] - pos[0]) * t, pos[1] + (home[1] - pos[1]) * t
    return (min(max(x, min(pos[0], home[0])), max(pos[0], home[0])),
            min(max(y, min(pos[1], home[1])), max(pos[1], home[1])))


def _retreating_home(unit, home: tuple[float, float]) -> bool:
    pt = unit.order.point
    return (unit.order.verb == "move" and pt is not None
            and dist(pt, home) < dist(unit.pos, home) - 1e-6 and dist(unit.pos, pt) <= RETREAT_STEP + 0.5)


def policy(rules: Rules, home: tuple[float, float], mode: str = "hold"):
    """Return a stateless ``callable(view) -> tuple[Order, ...]`` for one seat."""
    if not isinstance(rules, Rules):
        raise TypeError("rules must be a sim.Rules instance")
    anchor = _valid_point(home)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    def decide(view: View) -> tuple[Order, ...]:
        if not isinstance(view, View):
            raise TypeError("view must be a sim.View instance")
        own = rules.profile(view.civ, view.techs)[0] if (view.civ or view.techs) else rules.types
        pub = rules.types
        allies = frozenset(view.allies) | {view.owner}
        enemies = tuple(c for c in view.visible if c.owner not in allies)
        active = tuple(u for u in view.own if not u.inside and u.finished)
        orders: list[Order] = []

        def emit(unit, order: Order) -> None:
            if order != unit.order:
                orders.append(order)

        if mode == "hold":
            for u in active:
                if _is_combat(own[u.kind]):
                    emit(u, Order(u.id, "guard"))
            return tuple(orders)
        if not enemies:
            return ()

        if mode == "press":
            civs = tuple(u for u in active if _is_mobile(own[u.kind]) and (own[u.kind].gathers or own[u.kind].transport))
            threats = {
                e.id for e in enemies
                if any(_is_threat(e, pub[e.kind], own[c.kind])
                       and dist(e.pos, c.pos) <= max(BASE_THREAT_RANGE, pub[e.kind].reach + 2.0) for c in civs)
            }
            for u in active:
                uspec = own[u.kind]
                if not _is_combat(uspec):
                    continue
                targets = [e for e in enemies if can_target(uspec, pub[e.kind])]
                if not targets:
                    continue
                siege = uspec.group == "siege"
                pick = min(targets, key=lambda e: (
                    0 if (not siege and e.id in threats) else 1,
                    bool(pub[e.kind].footprint) != siege,
                    round(dist(u.pos, e.pos), 9), e.hp, e.id,
                ))
                emit(u, Order(u.id, "attack", target=pick.id))
            return tuple(orders)

        ship_threats = [
            (round(min(near), 9), round(-dist(s.pos, anchor), 9), s.hp, s.id)
            for s in active
            if _is_combat(own[s.kind]) and own[s.kind].medium == "water"
            and (near := [dist(s.pos, e.pos) for e in enemies if _is_threat(e, pub[e.kind], own[s.kind])])
        ]
        bait_ship = min(ship_threats)[3] if ship_threats else None

        for u in active:
            uspec = own[u.kind]
            if _is_mobile(uspec) and uspec.medium == "land" and uspec.gathers:
                if _is_threatened(u, uspec, enemies, pub) and dist(u.pos, anchor) > SAFE_HOME_RADIUS and not _retreating_home(u, anchor):
                    emit(u, Order(u.id, "move", point=_short_retreat(u.pos, anchor)))
            elif u.id == bait_ship:
                if _is_threatened(u, uspec, enemies, pub) and dist(u.pos, anchor) > SAFE_HOME_RADIUS:
                    if not _retreating_home(u, anchor):
                        emit(u, Order(u.id, "move", point=_short_retreat(u.pos, anchor)))
                else:
                    emit(u, Order(u.id, "guard"))
            elif _is_combat(uspec) and uspec.medium == "land" and uspec.reach < 1 and uspec.group != "siege":
                pounce = [e for e in enemies if not pub[e.kind].footprint and can_target(uspec, pub[e.kind])
                          and (dist(u.pos, e.pos) <= POUNCE_RANGE or dist(anchor, e.pos) <= HOME_DEFENSE_RANGE)]
                if pounce:
                    pick = min(pounce, key=lambda e: (round(dist(u.pos, e.pos), 9), e.hp, e.id))
                    emit(u, Order(u.id, "attack", target=pick.id))
                else:
                    emit(u, Order(u.id, "guard"))
            elif _is_combat(uspec):
                emit(u, Order(u.id, "guard"))
        return tuple(orders)

    return decide
