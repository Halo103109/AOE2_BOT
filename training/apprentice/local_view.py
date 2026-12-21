"""Seat-local visible geometric features for single-unit apprentice imitation.

Maps one seat's public ``sim.model.View`` and ``sim.rules.Rules`` into a fixed-order
``dict[str, int]`` shared across cavalry, siege rams, warships, and other mobile combat
units. Reads only current visible entities and own unit facts: never ``view.memory``,
``view.tick``, current orders, opponent hidden state, or demonstrator labels.
"""
from __future__ import annotations

from math import hypot, isfinite

from sim.combat import can_target
from sim.model import Point, View
from sim.rules import Rules, Spec

__all__ = (
    "MISSING_DIST", "MISSING_MARGIN", "MISSING_FLAG",
    "NEAR_RADIUS", "SUPPORT_RADIUS", "FEATURE_NAMES", "features",
)
MISSING_DIST = MISSING_MARGIN = 99_999
MISSING_FLAG = -1
_MAX_CT, _QUANT = 99_998, 1_000_000
NEAR_RADIUS, SUPPORT_RADIUS = 10.0, 8.0
_NEAR_Q, _SUPPORT_Q = round(NEAR_RADIUS * _QUANT), round(SUPPORT_RADIUS * _QUANT)
_ECONOMY_GROUPS = frozenset(("worker", "merchant"))
_BUCKETS = (
    "threat", "spear", "melee_threat", "ranged_threat", "eco", "defense",
    "building", "prod_bldg", "eco_bldg", "warship", "siege",
)
FEATURE_NAMES: tuple[str, ...] = (
    "self_hp", "self_hp_pct", "self_is_water", "self_is_ranged",
    "self_is_cavalry", "self_is_siege", "self_speed_ct", "self_reach_ct",
    "self_sight_ct", "home_dist_ct", "ally_support_near", "ally_same_medium_near",
    "ally_ranged_near", "ally_support_hp_near", "ally_support_dist_ct",
    "ally_same_medium_dist_ct", "ally_defense_dist_ct",
    *(name for b in _BUCKETS for name in (f"enemy_{b}_near", f"enemy_{b}_dist_ct")),
    "enemy_in_reach", "enemy_threatening_here", "local_force_diff",
    "enemy_mobile_threat_hp_near", "defense_fire_margin_ct",
    "garrison_fire_margin_ct", "fixed_fire_margin_ct", "in_defense_fire_count",
    "eco_path_in_fire", "eco_path_fire_margin_ct",
)


def _q(value: float) -> int:
    return round(value * _QUANT)


def _q_to_ct(value_q: int, lo: int = 0, hi: int = _MAX_CT) -> int:
    return max(lo, min(hi, int(round(value_q / 10_000))))


def _check_home_bounds(home: object, bounds: object) -> Point:
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("bounds must be a (width, height) pair of positive integers")
    w, h = bounds
    if not (type(w) is int and type(h) is int and w >= 1 and h >= 1):
        raise ValueError("bounds must contain positive integers >= 1")
    if not isinstance(home, (tuple, list)) or len(home) != 2:
        raise ValueError("home must be a (x, y) coordinate pair")
    hx, hy = home
    if not (type(hx) in (int, float) and isfinite(hx) and type(hy) in (int, float) and isfinite(hy)):
        raise ValueError("home coordinates must be finite numbers")
    if not (0 <= hx < w and 0 <= hy < h):
        raise ValueError("home must lie inside bounds [0, width) x [0, height)")
    return float(hx), float(hy)


def _sep(a: Point, b: Point, sa: Spec, sb: Spec) -> float:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    w = (sa.footprint + sb.footprint) / 2.0
    r = (0.0 if sa.footprint else sa.radius) + (0.0 if sb.footprint else sb.radius)
    return max(0.0, hypot(max(0.0, dx - w), max(0.0, dy - w)) - r)


def _seg_sep(a: Point, b: Point, bldg: Point, sa: Spec, sb: Spec) -> float:
    """Exact minimum separation along straight segment a->b to square building bldg."""
    half = sb.footprint / 2.0
    x0, x1, y0, y1 = bldg[0] - half, bldg[0] + half, bldg[1] - half, bldg[1] + half
    dx, dy = b[0] - a[0], b[1] - a[1]
    len2 = dx * dx + dy * dy
    ts = [0.0, 1.0]
    if dx:
        ts.extend(t for e in (x0, x1) if 0.0 < (t := (e - a[0]) / dx) < 1.0)
    if dy:
        ts.extend(t for e in (y0, y1) if 0.0 < (t := (e - a[1]) / dy) < 1.0)
    if len2:
        ts.extend(t for cx in (x0, x1) for cy in (y0, y1)
                  if 0.0 < (t := ((cx - a[0]) * dx + (cy - a[1]) * dy) / len2) < 1.0)
    return min(_sep((a[0] + t * dx, a[1] + t * dy), bldg, sa, sb) for t in ts)


def _is_eco(spec: Spec) -> bool:
    return not spec.footprint and (bool(spec.gathers) or spec.group in _ECONOMY_GROUPS)


def features(
    view: View, actor_id: int, rules: Rules, home: Point, bounds: tuple[int, int],
) -> dict[str, int]:
    """Extract 49 seat-local visible integer features for one eligible combat unit."""
    if not isinstance(view, View) or type(actor_id) is not int or not isinstance(rules, Rules):
        raise TypeError("expected (sim.model.View, int, sim.rules.Rules, home, bounds)")
    home_pt = _check_home_bounds(home, bounds)
    if view.active_players and view.owner not in view.active_players:
        raise ValueError(f"owner seat {view.owner} is inactive/defeated")
    unit = next((u for u in view.own if u.id == actor_id), None)
    if unit is None or not unit.finished or unit.inside:
        raise ValueError(f"actor {actor_id} must be an own, finished, non-garrisoned unit")
    try:
        own_types, *_ = rules.profile(view.civ, view.techs)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"cannot resolve seat profile for view: {exc}") from exc
    actor = own_types.get(unit.kind)
    if actor is None or (
        actor.footprint or actor.speed <= 0 or actor.gathers or actor.group == "worker"
        or actor.attack <= 0 or (actor.needs_crew and unit.capacity_used <= 0)
    ):
        raise ValueError(f"actor {actor_id} ({unit.kind}) must be an active mobile combat unit")
    allies = frozenset((*view.allies, view.owner))
    producers = frozenset(n for s in rules.types.values() if not s.footprint
                          for n in (s.producer, *s.producers) if n)
    pos, reach_q, min_reach_q = unit.pos, _q(actor.reach), _q(actor.minimum)
    ally_sup_q, ally_same_q, ally_def_q = [], [], []
    ally_ranged_near = ally_hp_q = 0

    def _add_ally(opos: Point, ohp: float, spec: Spec, crewed: bool) -> None:
        nonlocal ally_ranged_near, ally_hp_q
        if not (crewed and spec.attack > 0 and can_target(spec, actor)):
            return
        sq = _q(_sep(pos, opos, actor, spec))
        if spec.footprint:
            ally_def_q.append(sq)
        elif spec.speed > 0 and not _is_eco(spec):
            ally_sup_q.append(sq)
            if spec.medium == actor.medium:
                ally_same_q.append(sq)
            if sq <= _SUPPORT_Q:
                ally_hp_q += _q(ohp)
                ally_ranged_near += 1 if spec.reach >= 1.0 else 0

    for own_u in view.own:
        spec = own_types.get(own_u.kind)
        if spec is None:
            raise ValueError(f"unknown own unit kind: {own_u.kind}")
        if own_u.id != actor_id and own_u.finished and not own_u.inside:
            _add_ally(own_u.pos, own_u.hp, spec, not spec.needs_crew or own_u.capacity_used > 0)

    buckets: dict[str, list[int]] = {k: [] for k in _BUCKETS}
    def_m, gar_m, fix_m, fire_bldgs, eco_targets = [], [], [], [], []
    in_reach = threat_here = mob_near = mob_hp_q = in_def_fire = 0
    for c in view.visible:
        spec = rules.types.get(c.kind)
        if spec is None:
            raise ValueError(f"unknown visible contact kind: {c.kind}")
        if c.owner in allies:
            if c.owner != view.owner and c.finished:
                _add_ally(c.pos, c.hp, spec, not spec.needs_crew)
            continue
        sq = _q(_sep(pos, c.pos, actor, spec))
        hit_them, hit_me, is_eco = can_target(actor, spec), can_target(spec, actor), _is_eco(spec)
        can_fire_pot = not (spec.needs_crew and spec.garrison <= 0)
        is_threat = c.finished and spec.attack > 0 and can_fire_pot and not is_eco and hit_me
        in_reach += 1 if hit_them and min_reach_q <= sq <= reach_q else 0
        if is_threat:
            buckets["threat"].append(sq)
            er_q = _q(spec.reach)
            threat_here += 1 if _q(spec.minimum) <= sq <= er_q else 0
            if not spec.footprint:
                if sq <= _NEAR_Q:
                    mob_near += 1
                    mob_hp_q += _q(c.hp)
                if any(k == "cavalry" and v > 0 for k, v in spec.bonus):
                    buckets["spear"].append(sq)
                buckets["ranged_threat" if spec.reach >= 1.0 else "melee_threat"].append(sq)
            else:
                mq = sq - er_q
                def_m.append(mq)
                fire_bldgs.append((c.pos, spec))
                in_def_fire += 1 if mq <= 0 else 0
                (gar_m if spec.needs_crew else fix_m).append(mq)
        if is_eco and hit_them:
            buckets["eco"].append(sq)
            eco_targets.append((sq, c.pos))
        if spec.footprint:
            if hit_them:
                buckets["building"].append(sq)
                if c.kind in producers:
                    buckets["prod_bldg"].append(sq)
                if c.kind in rules.supplies or spec.accepts or spec.housing > 0:
                    buckets["eco_bldg"].append(sq)
            if spec.attack > 0 and can_fire_pot and hit_me:
                buckets["defense"].append(sq)
        elif c.finished and spec.attack > 0 and can_fire_pot and not is_eco and (hit_them or hit_me):
            if spec.medium == "water":
                buckets["warship"].append(sq)
            if spec.group == "siege":
                buckets["siege"].append(sq)

    if not eco_targets:
        eco_path_fire, eco_path_margin = MISSING_FLAG, MISSING_MARGIN
    elif not fire_bldgs:
        eco_path_fire, eco_path_margin = 0, MISSING_MARGIN
    else:
        min_eco = min(sq for sq, _ in eco_targets)
        worst_q = min(
            _q(_seg_sep(pos, ep, bp, actor, bs)) - _q(bs.reach)
            for sq, ep in eco_targets if sq == min_eco for bp, bs in fire_bldgs
        )
        eco_path_fire, eco_path_margin = (1 if worst_q <= 0 else 0), _q_to_ct(worst_q, -_MAX_CT, _MAX_CT)

    sup_near = sum(1 for d in ally_sup_q if d <= _SUPPORT_Q)
    dist = lambda vs: _q_to_ct(min(vs)) if vs else MISSING_DIST
    margin = lambda vs: _q_to_ct(min(vs), -_MAX_CT, _MAX_CT) if vs else MISSING_MARGIN
    vals: list[int] = [
        max(0, int(round(_q(unit.hp) / _QUANT))),
        max(0, min(100, int(round(_q(unit.hp) * 100 / (actor.hp * _QUANT))))),
        1 if actor.medium == "water" else 0, 1 if actor.reach >= 1.0 else 0,
        1 if actor.group == "cavalry" else 0, 1 if actor.group == "siege" else 0,
        _q_to_ct(_q(actor.speed)), _q_to_ct(reach_q), _q_to_ct(_q(actor.sight)),
        _q_to_ct(_q(hypot(pos[0] - home_pt[0], pos[1] - home_pt[1]))),
        sup_near, sum(1 for d in ally_same_q if d <= _SUPPORT_Q), ally_ranged_near,
        max(0, int(round(ally_hp_q / _QUANT))),
        dist(ally_sup_q), dist(ally_same_q), dist(ally_def_q),
        *(v for k in _BUCKETS for v in (sum(1 for d in buckets[k] if d <= _NEAR_Q), dist(buckets[k]))),
        in_reach, threat_here, sup_near + 1 - mob_near, max(0, int(round(mob_hp_q / _QUANT))),
        margin(def_m), margin(gar_m), margin(fix_m), in_def_fire, eco_path_fire, eco_path_margin,
    ]
    return dict(zip(FEATURE_NAMES, vals, strict=True))
