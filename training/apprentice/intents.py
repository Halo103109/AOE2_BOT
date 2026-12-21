"""Finite, seat-local military action vocabulary for apprentice imitation.

Maps one seat's public ``sim.model.View`` and ``sim.rules.Rules`` into a fixed-order,
deduplicated menu of executable ``sim.model.Order | None`` candidates for one eligible
mobile combat unit, plus strict reverse encoding from an ``Order | None`` back to its
action key. Uses only seat-visible facts and never inspects demonstrator decisions.
"""
from __future__ import annotations

from collections.abc import Mapping
from math import hypot, isfinite

from sim.combat import can_target
from sim.model import Order, Point, View
from sim.rules import Rules, Spec

__all__ = (
    "KEEP",
    "GUARD",
    "WITHDRAW",
    "menu",
    "encode",
)

KEEP = "keep"
GUARD = "guard"
WITHDRAW = "withdraw"

_MOBILE_GROUPS = (
    "infantry",
    "cavalry",
    "archer",
    "skirmisher",
    "siege",
    "ship",
    "support",
)
_ECONOMY_GROUPS = frozenset(("worker", "merchant"))
_RESERVED_KEYS = frozenset((
    KEEP,
    GUARD,
    WITHDRAW,
    "attack_threat",
    "attack_economy",
    "attack_building",
    "attack_defense",
    "attack_production",
    "attack_eco_building",
    "attack_other",
    *(f"attack_{group}" for group in _MOBILE_GROUPS),
))
_QUANT = 1_000_000


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _check_bounds(bounds: object) -> tuple[int, int]:
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("bounds must be a (width, height) pair of positive integers")
    width, height = bounds
    if not (_is_int(width) and _is_int(height) and width >= 1 and height >= 1):
        raise ValueError("bounds must contain positive integers >= 1")
    return width, height


def _check_home(home: object, bounds: tuple[int, int]) -> Point:
    if not isinstance(home, (tuple, list)) or len(home) != 2:
        raise ValueError("home must be a (x, y) coordinate pair")
    hx, hy = home
    if not (_is_finite_number(hx) and _is_finite_number(hy)):
        raise ValueError("home coordinates must be finite numbers")
    width, height = bounds
    if not (0 <= hx < width and 0 <= hy < height):
        raise ValueError("home must lie inside bounds [0, width) x [0, height)")
    return float(hx), float(hy)


def _q(value: float) -> int:
    return round(value * _QUANT)


def _separation(pos_a: Point, pos_b: Point, sa: Spec, sb: Spec) -> float:
    dx = abs(pos_a[0] - pos_b[0])
    dy = abs(pos_a[1] - pos_b[1])
    width = (sa.footprint + sb.footprint) / 2.0
    radius = (0.0 if sa.footprint else sa.radius) + (0.0 if sb.footprint else sb.radius)
    return max(0.0, hypot(max(0.0, dx - width), max(0.0, dy - width)) - radius)


def _local_frame(unit_pos: Point, home: Point, bounds: tuple[int, int]) -> tuple[int, int]:
    """Mirror-covariant local frame derived solely from public home, actor pos and bounds."""
    width, height = bounds
    hx, hy = home
    ux, uy = unit_pos
    cx, cy = width / 2.0, height / 2.0

    if hx < cx:
        fx = 1
    elif hx > cx:
        fx = -1
    elif ux > hx:
        fx = 1
    elif ux < hx:
        fx = -1
    else:
        fx = 0

    if hy < cy:
        fy = 1
    elif hy > cy:
        fy = -1
    elif uy > hy:
        fy = 1
    elif uy < hy:
        fy = -1
    else:
        fy = 0
    return fx, fy


def _is_mobile_economy(spec: Spec) -> bool:
    return not spec.footprint and (bool(spec.gathers) or spec.group in _ECONOMY_GROUPS)


def _is_threat(finished: bool, target_spec: Spec, actor_spec: Spec) -> bool:
    """Visible enemy capable of actively engaging this actor under public base rules."""
    return (
        finished
        and target_spec.attack > 0
        and not target_spec.gathers
        and target_spec.group != "worker"
        and can_target(target_spec, actor_spec)
    )


def _unit_producers(rules: Rules) -> frozenset[str]:
    return frozenset(
        name
        for spec in rules.types.values()
        if not spec.footprint
        for name in (spec.producer, *spec.producers)
        if name
    )


def _is_eco_building(kind: str, spec: Spec, rules: Rules) -> bool:
    return bool(spec.footprint) and (
        kind in rules.supplies or bool(spec.accepts) or spec.housing > 0
    )


def _custom_group_key(group: str) -> str:
    if not group:
        return "attack_other"
    candidate = f"attack_{group}"
    if candidate not in _RESERVED_KEYS:
        return candidate
    return f"attack_group_{group}"


def _valid_order_fields(order: Order) -> bool:
    if not (_is_int(order.actor) and _is_int(order.target)):
        return False
    if type(order.verb) is not str or type(order.item) is not str:
        return False
    if order.point is not None:
        if not isinstance(order.point, tuple) or len(order.point) != 2:
            return False
        if not all(_is_finite_number(v) for v in order.point):
            return False
    return True


def menu(
    view: View,
    actor_id: int,
    rules: Rules,
    home: Point,
    bounds: tuple[int, int],
) -> dict[str, Order | None]:
    """Return an ordered, deduplicated legal action menu for one eligible combat unit.

    Only supports an own, finished, non-garrisoned, mobile, armed non-worker combat unit.
    The first key is always ``"keep"`` mapped to ``None`` (issue no new order).
    """
    if not isinstance(view, View):
        raise TypeError("view must be a sim.model.View")
    if not _is_int(actor_id):
        raise TypeError("actor_id must be an int")
    if not isinstance(rules, Rules):
        raise TypeError("rules must be a sim.rules.Rules")

    checked_bounds = _check_bounds(bounds)
    home_point = _check_home(home, checked_bounds)

    if view.active_players and view.owner not in view.active_players:
        raise ValueError(f"owner seat {view.owner} is inactive/defeated")

    unit = next((u for u in view.own if u.id == actor_id), None)
    if unit is None:
        raise ValueError(f"actor {actor_id} not found in view.own")
    if not unit.finished:
        raise ValueError(f"actor {actor_id} must be finished")
    if unit.inside:
        raise ValueError(f"actor {actor_id} must not be garrisoned")

    try:
        own_types, *_ = rules.profile(view.civ, view.techs)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"cannot resolve seat profile for view: {exc}") from exc

    actor_spec = own_types.get(unit.kind)
    if actor_spec is None:
        raise ValueError(f"unknown actor kind: {unit.kind}")
    if actor_spec.footprint or actor_spec.speed <= 0:
        raise ValueError(f"actor {actor_id} ({unit.kind}) must be mobile")
    if actor_spec.gathers or actor_spec.group == "worker":
        raise ValueError(f"actor {actor_id} ({unit.kind}) must be a combat unit, not a worker")
    if actor_spec.attack <= 0 or (actor_spec.needs_crew and unit.capacity_used <= 0):
        raise ValueError(f"actor {actor_id} ({unit.kind}) must have an active weapon")

    actions: dict[str, Order | None] = {
        KEEP: None,
        GUARD: Order(actor_id, "guard"),
        WITHDRAW: Order(actor_id, "move", point=home_point),
    }

    allies = frozenset((*view.allies, view.owner))
    current_target = unit.order.target if unit.order.verb == "attack" else 0
    fx, fy = _local_frame(unit.pos, home_point, checked_bounds)
    sx, sy = fx or 1, fy or 1

    ranked: list[tuple[tuple, int, str, Spec, bool]] = []
    for contact in view.visible:
        if contact.owner in allies:
            continue
        target_spec = rules.types.get(contact.kind)
        if target_spec is None:
            raise ValueError(f"unknown visible contact kind: {contact.kind}")
        if not can_target(actor_spec, target_spec):
            continue
        sep = _separation(unit.pos, contact.pos, actor_spec, target_spec)
        center = hypot(contact.pos[0] - unit.pos[0], contact.pos[1] - unit.pos[1])
        home_dist = hypot(contact.pos[0] - home_point[0], contact.pos[1] - home_point[1])
        not_current = 0 if (current_target and contact.id == current_target) else 1
        local_x = (contact.pos[0] - unit.pos[0]) * sx
        local_y = (contact.pos[1] - unit.pos[1]) * sy
        key = (
            _q(sep),
            _q(center),
            not_current,
            _q(contact.hp),
            _q(home_dist),
            not contact.finished,
            contact.kind,
            _q(local_x),
            _q(local_y),
            contact.id,
        )
        ranked.append((key, contact.id, contact.kind, target_spec, contact.finished))

    if not ranked:
        return actions

    ranked.sort(key=lambda row: row[0])
    producers = _unit_producers(rules)
    used_orders: set[Order] = {o for o in actions.values() if o is not None}

    def _add_nearest(action_key: str, predicate) -> None:
        for _, target_id, kind, spec, finished in ranked:
            if predicate(kind, spec, finished):
                order = Order(actor_id, "attack", target_id)
                if order not in used_orders:
                    actions[action_key] = order
                    used_orders.add(order)
                return

    _add_nearest("attack_threat", lambda _k, spec, fin: _is_threat(fin, spec, actor_spec))
    _add_nearest("attack_economy", lambda _k, spec, _fin: _is_mobile_economy(spec))

    for group in _MOBILE_GROUPS:
        _add_nearest(
            f"attack_{group}",
            lambda _k, spec, _fin, g=group: (
                not spec.footprint and not _is_mobile_economy(spec) and spec.group == g
            ),
        )

    extra_groups = sorted({
        spec.group
        for _, _, _, spec, _ in ranked
        if not spec.footprint and not _is_mobile_economy(spec) and spec.group not in _MOBILE_GROUPS
    })
    for group in extra_groups:
        action_key = _custom_group_key(group)
        if action_key not in actions:
            _add_nearest(
                action_key,
                lambda _k, spec, _fin, g=group: (
                    not spec.footprint and not _is_mobile_economy(spec) and spec.group == g
                ),
            )

    _add_nearest("attack_building", lambda _k, spec, _fin: bool(spec.footprint))
    _add_nearest("attack_defense", lambda _k, spec, _fin: bool(spec.footprint) and spec.attack > 0)
    _add_nearest(
        "attack_production",
        lambda kind, spec, _fin: bool(spec.footprint) and kind in producers,
    )
    _add_nearest(
        "attack_eco_building",
        lambda kind, spec, _fin: _is_eco_building(kind, spec, rules),
    )

    return actions


def encode(menu: Mapping[str, Order | None], order: Order | None) -> str | None:
    """Strictly map an ``Order | None`` to its matching key in ``menu``, or ``None``."""
    if not isinstance(menu, Mapping):
        raise TypeError("menu must be a mapping of action key to Order | None")
    if order is not None and type(order) is not Order:
        raise TypeError("order must be a sim.model.Order or None")

    seen_values: set[Order | None] = set()
    matched: str | None = None
    order_valid = order is None or _valid_order_fields(order)

    for key, candidate in menu.items():
        if type(key) is not str or not key:
            raise ValueError("menu keys must be non-empty strings")
        if candidate is not None:
            if type(candidate) is not Order or not _valid_order_fields(candidate):
                raise ValueError(f"menu value for {key!r} must be a valid sim.model.Order or None")
        if candidate in seen_values:
            raise ValueError(f"duplicate candidate order in menu at {key!r}")
        seen_values.add(candidate)

        if matched is None and order_valid:
            if order is None and candidate is None:
                matched = key
            elif order is not None and candidate is not None and candidate == order:
                matched = key

    return matched
