"""Toggleable tactical safe-pursuit and spear-bypass controller for AOE2 Sim.

Wraps or filters orders from ``sim.settlement.Governor`` (or any compatible
seat controller) using only the seat's current ``View``, own observation
history, public ``Rules``, and public terrain.

Scope guarantees:
- Only revises movement/combat orders (``attack``, ``assault``, ``move``,
  ``guard``, ``idle``) for own deployed melee land cavalry.
- Never modifies training/research queues, building/gathering/garrisoning,
  worker or non-cavalry military orders, or non-combat verbs; all other
  orders pass through untouched.
- Never accesses ``World``, opponent state, referee helpers, or private
  attributes of external objects.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from math import ceil, cos, dist, floor, hypot, sin, tau
from typing import Iterable, Sequence

from sim import Grid, Order, Rules, Slot, View, World
from sim.combat import can_fire, damage as combat_damage
from sim.economy import audit
from sim.match import Match, setup as match_setup
from sim.run import run as run_world

Point = tuple[float, float]
COMBAT_VERBS = frozenset(("attack", "assault", "move", "guard", "idle"))
CANDIDATE_ANGLES = tuple(i * tau / 16.0 for i in range(16))


def _edge_dist(pa: Point, sa, pb: Point, sb) -> float:
    """Shortest edge-to-edge distance matching ``sim.combat.separation``."""
    dx = abs(pa[0] - pb[0])
    dy = abs(pa[1] - pb[1])
    width = (sa.footprint + sb.footprint) / 2.0
    radius = (0.0 if sa.footprint else sa.radius) + (0.0 if sb.footprint else sb.radius)
    return max(0.0, hypot(max(0.0, dx - width), max(0.0, dy - width)) - radius)


def _advance(origin: Point, goal: Point, step: float) -> Point:
    dx, dy = goal[0] - origin[0], goal[1] - origin[1]
    length = hypot(dx, dy)
    if length <= step or length <= 1e-9:
        return goal
    ratio = step / length
    return (origin[0] + dx * ratio, origin[1] + dy * ratio)


def _strike_point(u_pos: Point, u_spec, t_pos: Point, t_spec) -> Point:
    """Approximate position where melee unit ``u`` stops to strike ``t``."""
    stop = u_spec.reach + u_spec.radius + (t_spec.footprint / 2.0 if t_spec.footprint else t_spec.radius)
    dx, dy = u_pos[0] - t_pos[0], u_pos[1] - t_pos[1]
    length = hypot(dx, dy)
    if length <= stop or length <= 1e-9:
        return u_pos
    ratio = stop / length
    return (t_pos[0] + dx * ratio, t_pos[1] + dy * ratio)


def _segment_samples(a: Point, b: Point, count: int = 4) -> tuple[Point, ...]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    return tuple((a[0] + dx * i / count, a[1] + dy * i / count) for i in range(1, count + 1))


def _is_melee_cavalry(unit, spec) -> bool:
    return bool(
        not unit.inside
        and unit.finished
        and spec is not None
        and spec.group == "cavalry"
        and spec.medium == "land"
        and not spec.footprint
        and not spec.gathers
        and spec.speed > 0
        and spec.attack > 0
        and spec.reach < 1.0
    )


def _is_defense_building(spec) -> bool:
    return bool(
        spec is not None
        and spec.footprint > 0
        and spec.attack > 0
        and spec.reach >= 1.0
        and (not spec.needs_crew or spec.medium == "land")
    )


def _is_anti_cav(enemy_spec, cav_spec) -> bool:
    if enemy_spec is None or enemy_spec.footprint or enemy_spec.medium != "land" or enemy_spec.attack <= 0:
        return False
    bonus = sum(v for k, v in enemy_spec.bonus if k in ("cavalry", cav_spec.group, cav_spec.name))
    if bonus >= 8.0:
        return True
    if enemy_spec.reach < 1.5:
        dmg = combat_damage(enemy_spec, cav_spec)
        if dmg >= max(12.0, enemy_spec.attack * 2.5):
            return True
    return False


@dataclass(frozen=True)
class SafePursuitConfig:
    """Independent tactical switches and geometric thresholds."""

    enabled: bool = True
    avoid_fire: bool = True
    bypass_spears: bool = True
    retreat_low_hp: bool = True
    fire_buffer: float = 0.85
    castle_extra_buffer: float = 0.5
    spear_danger: float = 2.6
    spear_clearance: float = 3.2
    spear_memory_s: float = 6.0
    low_hp_ratio: float = 0.35
    reengage_hp_ratio: float = 0.55
    critical_hp_ratio: float = 0.22
    ambush_memory_s: float = 16.0
    ambush_radius: float = 4.5
    disengage_cooldown_s: float = 1.5


@dataclass
class _UnitTrack:
    last_hp: float
    last_pos: Point
    last_tick: int
    last_damage_tick: int = -10_000
    last_damage_amount: float = 0.0
    disengage_until: int = -10_000
    low_hp_locked: bool = False
    flank_side: int = 0
    ambush_pos: Point | None = None
    ambush_until: int = -10_000
    last_objective: Point | None = None
    was_disengaged: bool = False


class SafePursuitController:
    """Standalone order filter for deployed melee cavalry.

    Construct with public ``Rules`` and optional public ``terrain`` (``Grid``
    or sequence of terrain row strings), then call ``apply(view, orders)`` on
    each policy decision tick to receive revised executable orders.
    """

    def __init__(
        self,
        rules: Rules | None = None,
        terrain: Grid | Sequence[str] | None = None,
        *,
        home: Point | None = None,
        facing: int = 1,
        config: SafePursuitConfig | None = None,
        enabled: bool | None = None,
        avoid_fire: bool | None = None,
        bypass_spears: bool | None = None,
        retreat_low_hp: bool | None = None,
    ):
        self.rules = rules if rules is not None else Rules.load()
        if terrain is None:
            self.grid: Grid | None = None
        elif isinstance(terrain, Grid):
            self.grid = Grid(terrain.rows, terrain.heights)
        else:
            self.grid = Grid(terrain)
        if facing not in (-1, 0, 1):
            raise ValueError("facing must be -1, 0, or 1")
        self.facing = -1 if facing == -1 else 1
        base = config if config is not None else SafePursuitConfig()
        self.config = SafePursuitConfig(
            enabled=base.enabled if enabled is None else bool(enabled),
            avoid_fire=base.avoid_fire if avoid_fire is None else bool(avoid_fire),
            bypass_spears=base.bypass_spears if bypass_spears is None else bool(bypass_spears),
            retreat_low_hp=base.retreat_low_hp if retreat_low_hp is None else bool(retreat_low_hp),
            fire_buffer=base.fire_buffer,
            castle_extra_buffer=base.castle_extra_buffer,
            spear_danger=base.spear_danger,
            spear_clearance=base.spear_clearance,
            spear_memory_s=base.spear_memory_s,
            low_hp_ratio=base.low_hp_ratio,
            reengage_hp_ratio=base.reengage_hp_ratio,
            critical_hp_ratio=base.critical_hp_ratio,
            ambush_memory_s=base.ambush_memory_s,
            ambush_radius=base.ambush_radius,
            disengage_cooldown_s=base.disengage_cooldown_s,
        )
        self._home: Point | None = tuple(home) if home is not None else None
        self._seat_key: tuple[str, tuple[str, ...]] | None = None
        self._own_types: dict = dict(self.rules.types)
        self._last_tick: int | None = None
        self._dt_s: float = 0.5
        self._tracks: dict[int, _UnitTrack] = {}
        self._prev_contacts: dict[int, tuple[Point, int]] = {}
        self.stats: Counter[str] = Counter()

    def _sync_profile(self, view: View) -> dict:
        key = (view.civ, view.techs)
        if key != self._seat_key:
            self._own_types = self.rules.profile(*key)[0]
            self._seat_key = key
        return self._own_types

    def _update_clock(self, view: View) -> float:
        if self._last_tick is not None and view.tick > self._last_tick:
            self._dt_s = min(3.5, (view.tick - self._last_tick) / view.hz)
        elif self._last_tick is None:
            self._dt_s = max(1.0 / view.hz, 0.25)
        self._last_tick = view.tick
        return self._dt_s

    def _ensure_home(self, view: View, own_types: dict) -> Point:
        if self._home is not None:
            return self._home
        for u in view.own:
            if u.finished and u.kind == "town_center":
                self._home = u.pos
                return self._home
        for u in view.own:
            spec = own_types.get(u.kind)
            if spec is not None and spec.footprint:
                self._home = u.pos
                return self._home
        if view.own:
            xs = [u.pos[0] for u in view.own]
            ys = [u.pos[1] for u in view.own]
            self._home = (sum(xs) / len(xs), sum(ys) / len(ys))
            return self._home
        return (1.0, 1.0)

    def _defense_radius(self, d_spec) -> float:
        extra = self.config.castle_extra_buffer if not d_spec.needs_crew else 0.0
        return d_spec.reach + self.config.fire_buffer + extra

    def _record_passive(self, view: View) -> None:
        own_types = self._sync_profile(view)
        self._update_clock(view)
        self._ensure_home(view, own_types)
        alive = {u.id for u in view.own}
        for uid in tuple(self._tracks):
            if uid not in alive:
                del self._tracks[uid]
        for u in view.own:
            if _is_melee_cavalry(u, own_types.get(u.kind)):
                tr = self._tracks.get(u.id)
                if tr is None:
                    self._tracks[u.id] = _UnitTrack(u.hp, u.pos, view.tick)
                else:
                    if u.hp < tr.last_hp:
                        tr.last_damage_tick = view.tick
                        tr.last_damage_amount = tr.last_hp - u.hp
                    tr.last_hp = u.hp
                    tr.last_pos = u.pos
                    tr.last_tick = view.tick
        allies = set(view.allies) | {view.owner}
        self._prev_contacts = {
            c.id: (c.pos, view.tick) for c in view.visible if c.owner not in allies
        }

    def _point_passable(self, pt: Point, solid_cells: set[tuple[int, int]]) -> bool:
        if self.grid is not None:
            if not (0.2 <= pt[0] <= self.grid.width - 0.2 and 0.2 <= pt[1] <= self.grid.height - 0.2):
                return False
            cx, cy = floor(pt[0]), floor(pt[1])
            if (cx, cy) in solid_cells:
                return False
            return self.grid.open(cx, cy, "land")
        return pt[0] >= 0.2 and pt[1] >= 0.2

    def _segment_passable(self, a: Point, b: Point, solid_cells: set[tuple[int, int]]) -> bool:
        if not self._point_passable(b, solid_cells):
            return False
        if self.grid is not None:
            if not self.grid.straight(a, b, "land"):
                return False
            if solid_cells:
                for p in _segment_samples(a, b, 4):
                    if (floor(p[0]), floor(p[1])) in solid_cells:
                        return False
        return True

    def _point_defense_margin(self, pt: Point, u_spec, defenses: list) -> float:
        """Signed clearance outside known defense danger radii (negative = inside danger)."""
        if not defenses:
            return 100.0
        return min(_edge_dist(pt, u_spec, d.pos, ds) - self._defense_radius(ds) for d, ds in defenses)

    def _point_spear_dist(self, pt: Point, u_spec, spears: list) -> float:
        if not spears:
            return 100.0
        return min(_edge_dist(pt, u_spec, s.pos, ss) for s, ss in spears)

    def _point_ambush_margin(self, pt: Point, track: _UnitTrack, tick: int) -> float:
        if track.ambush_pos is None or tick >= track.ambush_until:
            return 100.0
        return dist(pt, track.ambush_pos) - self.config.ambush_radius

    def _segment_clear_of_defenses(self, a: Point, b: Point, u_spec, defenses: list, pad: float = 0.0) -> bool:
        if not defenses:
            return True
        for p in _segment_samples(a, b, 4):
            if self._point_defense_margin(p, u_spec, defenses) < pad:
                return False
        return True

    def _segment_clear_of_spears(self, a: Point, b: Point, u_spec, spears: list, clearance: float) -> bool:
        if not spears:
            return True
        for p in _segment_samples(a, b, 4):
            if self._point_spear_dist(p, u_spec, spears) < clearance:
                return False
        return True

    def _predict_contact(self, contact, t_spec, dt_s: float, view: View) -> Point:
        """Predict next position strictly from own observed contact history."""
        if t_spec.footprint or not t_spec.speed:
            return contact.pos
        prev = self._prev_contacts.get(contact.id)
        if prev is None:
            return contact.pos
        prev_pos, prev_tick = prev
        if view.tick <= prev_tick:
            return contact.pos
        elapsed = (view.tick - prev_tick) / view.hz
        if elapsed <= 0 or elapsed > 4.5:
            return contact.pos
        dx = contact.pos[0] - prev_pos[0]
        dy = contact.pos[1] - prev_pos[1]
        moved = hypot(dx, dy)
        if moved < 1e-4:
            return contact.pos
        speed = min(t_spec.speed, moved / elapsed)
        proj = speed * min(dt_s, 1.5)
        nx = contact.pos[0] + (dx / moved) * proj
        ny = contact.pos[1] + (dy / moved) * proj
        if self.grid is not None:
            nx = max(0.2, min(self.grid.width - 0.2, nx))
            ny = max(0.2, min(self.grid.height - 0.2, ny))
        return (nx, ny)

    def _target_safe(
        self,
        u,
        u_spec,
        contact,
        t_spec,
        defenses: list,
        spears: list,
        track: _UnitTrack,
        view: View,
        dt_s: float,
        *,
        check_fire: bool,
        check_spears: bool,
    ) -> tuple[bool, bool]:
        """Return ``(safe_to_attack_now, safe_if_flanked)`` for an enemy contact."""
        if check_fire and _is_defense_building(t_spec) and contact.finished:
            return False, False
        if check_spears and _is_anti_cav(t_spec, u_spec):
            return False, False

        pred_t = self._predict_contact(contact, t_spec, dt_s, view)
        hit_now = _strike_point(u.pos, u_spec, contact.pos, t_spec)
        hit_pred = _strike_point(u.pos, u_spec, pred_t, t_spec)
        step = max(0.8, u_spec.speed * min(dt_s, 1.8))
        next_pos = _advance(u.pos, hit_pred, step)

        fire_ok_now = True
        fire_ok_flank = True
        if check_fire:
            # Check if striking target enters defense fire or active unseen-ambush zone.
            for pt in (hit_now, hit_pred):
                if self._point_defense_margin(pt, u_spec, defenses) < 0.0:
                    fire_ok_now = False
                    fire_ok_flank = False
                    break
                if self._point_ambush_margin(pt, track, view.tick) < 0.0:
                    fire_ok_now = False
                    fire_ok_flank = False
                    break
            if fire_ok_now and not self._segment_clear_of_defenses(u.pos, next_pos, u_spec, defenses):
                fire_ok_now = False

        spear_ok_now = True
        spear_ok_flank = True
        if check_spears and spears:
            guard_r = self.config.spear_danger
            if (
                self._point_spear_dist(hit_now, u_spec, spears) < guard_r
                or self._point_spear_dist(hit_pred, u_spec, spears) < guard_r
            ):
                spear_ok_now = False
                spear_ok_flank = False
            else:
                # Check if direct path to the target crosses a spear screen.
                probe = _advance(u.pos, hit_now, min(dist(u.pos, hit_now), max(step + 1.5, 6.0)))
                if not self._segment_clear_of_spears(u.pos, probe, u_spec, spears, self.config.spear_clearance):
                    spear_ok_now = False

        return (fire_ok_now and spear_ok_now), (fire_ok_flank and spear_ok_flank)

    def _pick_safe_target(
        self,
        u,
        u_spec,
        visible_enemies: dict,
        defenses: list,
        spears: list,
        track: _UnitTrack,
        view: View,
        dt_s: float,
        *,
        check_fire: bool,
        check_spears: bool,
        allow_flank: bool = True,
    ):
        """Find best safe enemy target; returns ``(contact, direct_clear)`` or ``(None, False)``."""
        best = None
        best_rank = None
        for c in visible_enemies.values():
            t_spec = self.rules.types.get(c.kind)
            if t_spec is None:
                continue
            if t_spec.medium != u_spec.medium and not t_spec.footprint:
                continue
            direct_ok, flank_ok = self._target_safe(
                u,
                u_spec,
                c,
                t_spec,
                defenses,
                spears,
                track,
                view,
                dt_s,
                check_fire=check_fire,
                check_spears=check_spears,
            )
            if not direct_ok and not (allow_flank and flank_ok):
                continue
            # Prefer directly reachable soft targets (workers, archers, siege) over structures.
            soft_tier = (
                0 if t_spec.gathers
                else 1 if (not t_spec.footprint and t_spec.reach >= 1.5)
                else 2 if not t_spec.footprint
                else 3
            )
            d = round(dist(u.pos, c.pos), 6)
            rank = (not direct_ok, soft_tier, d, c.hp, round(c.pos[0] * self.facing, 6), c.pos[1], c.id)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best = (c, direct_ok)
        return best if best is not None else (None, False)

    def _choose_waypoint(
        self,
        u,
        u_spec,
        goal: Point | None,
        defenses: list,
        spears: list,
        combat_foes: list,
        track: _UnitTrack,
        view: View,
        dt_s: float,
        solid_cells: set[tuple[int, int]],
        *,
        mode: str,
        home: Point,
    ) -> Point | None:
        """Select a passable flanking or escape waypoint with full-segment clearance."""
        step1 = max(2.8, u_spec.speed * max(dt_s, 0.75) * 1.45)
        radii = (step1, step1 * 1.75) if mode == "flank" else (step1 * 1.3, step1 * 2.2)

        # Include predicted spear positions (from own contact velocity history) so flanking
        # swings wide around intercepting spears instead of cutting across their nose.
        spear_eval: list = list(spears)
        for s, ss in spears:
            pred = self._predict_contact(s, ss, max(dt_s, 1.0), view)
            if dist(pred, s.pos) > 0.15:
                spear_eval.append((type(s)(s.id, s.owner, s.kind, pred, s.hp, s.tick, s.finished), ss))

        # Compute threat centroid for consistent mirror-invariant flank-side commitment.
        threat_pts = [d.pos for d, _ in defenses] + [s.pos for s, _ in spears]
        if track.ambush_pos is not None and view.tick < track.ambush_until:
            threat_pts.append(track.ambush_pos)
        if not threat_pts and combat_foes:
            threat_pts = [c.pos for c, _ in combat_foes]
        centroid = (
            (sum(p[0] for p in threat_pts) / len(threat_pts), sum(p[1] for p in threat_pts) / len(threat_pts))
            if threat_pts
            else None
        )

        # Anchor direction in local x-oriented coordinates.
        anchor = goal if (mode == "flank" and goal is not None) else home
        cur_def = self._point_defense_margin(u.pos, u_spec, defenses)
        cur_spear = self._point_spear_dist(u.pos, u_spec, spear_eval)
        cur_ambush = self._point_ambush_margin(u.pos, track, view.tick)

        best_pt = None
        best_score = None
        best_side = 0

        for r in radii:
            for angle in CANDIDATE_ANGLES:
                lx = cos(angle) * r
                ly = sin(angle) * r
                pt = (u.pos[0] + self.facing * lx, u.pos[1] + ly)
                if not self._segment_passable(u.pos, pt, solid_cells):
                    continue
                samples = _segment_samples(u.pos, pt, 4)
                min_def = min(self._point_defense_margin(p, u_spec, defenses) for p in samples)
                end_def = self._point_defense_margin(pt, u_spec, defenses)
                min_spear = min(self._point_spear_dist(p, u_spec, spear_eval) for p in samples)
                end_spear = self._point_spear_dist(pt, u_spec, spear_eval)
                min_amb = min(self._point_ambush_margin(p, track, view.tick) for p in samples)
                end_amb = self._point_ambush_margin(pt, track, view.tick)

                # Penalty for being inside or crossing threat buffers.
                penalty = 0.0
                if defenses:
                    if min_def < 0.0:
                        # Allow stepping out if already inside, but strongly reward increasing clearance.
                        if cur_def < 0.0 and end_def > cur_def + 0.5:
                            penalty += 15.0 * max(0.0, -end_def)
                        else:
                            penalty += 120.0 + 40.0 * max(0.0, -min_def)
                    elif min_def < 0.8:
                        penalty += 6.0 * (0.8 - min_def)
                if spears:
                    if min_spear < self.config.spear_danger:
                        if cur_spear < self.config.spear_danger and end_spear > cur_spear + 0.4:
                            penalty += 14.0 * (self.config.spear_danger - end_spear)
                        else:
                            penalty += 110.0 + 35.0 * (self.config.spear_danger - min_spear)
                    elif min_spear < self.config.spear_clearance:
                        penalty += 12.0 * (self.config.spear_clearance - min_spear)
                if track.ambush_pos is not None and view.tick < track.ambush_until:
                    if min_amb < 0.0:
                        if cur_ambush < 0.0 and end_amb > cur_ambush + 0.5:
                            penalty += 10.0 * max(0.0, -end_amb)
                        else:
                            penalty += 80.0 + 25.0 * max(0.0, -min_amb)

                # Penalize running close to enemy military when escaping (avoid double-counting spears/defenses).
                end_foe = 100.0
                extra_foes = [
                    (c, cs) for c, cs in combat_foes
                    if (not spears or all(c.id != s.id for s, _ in spears))
                    and (not defenses or all(c.id != d.id for d, _ in defenses))
                ]
                if mode == "escape" and extra_foes:
                    min_foe = min(
                        _edge_dist(p, u_spec, c.pos, cs) for p in samples for c, cs in extra_foes
                    )
                    end_foe = min(_edge_dist(pt, u_spec, c.pos, cs) for c, cs in extra_foes)
                    if min_foe < 4.5:
                        penalty += 25.0 * (4.5 - min_foe)

                # Side commitment relative to u -> goal in local frame.
                side = 0
                if mode == "flank" and goal is not None and centroid is not None:
                    gx = (goal[0] - u.pos[0]) * self.facing
                    gy = goal[1] - u.pos[1]
                    cross = gx * ly - gy * lx
                    side = 1 if cross > 1e-6 else (-1 if cross < -1e-6 else 0)
                    if track.flank_side and side and side != track.flank_side:
                        penalty += 3.0

                if mode == "flank" and goal is not None:
                    objective = dist(pt, goal) + penalty - 0.35 * min(end_spear, 5.5)
                else:
                    # Escape: maximize clearance from threats while pulling toward anchor/home.
                    gain = 0.0
                    if defenses:
                        gain += min(end_def, 4.0) * 3.0
                    if spears:
                        gain += min(end_spear, 4.5) * 3.0
                    if extra_foes:
                        gain += min(end_foe, 6.0) * 2.5
                    if track.ambush_pos is not None and view.tick < track.ambush_until:
                        gain += min(end_amb, 4.0) * 3.0
                    home_term = 0.85 * dist(pt, anchor)
                    objective = penalty + home_term - gain

                rank = (round(objective, 6), round(pt[0] * self.facing, 6), round(pt[1], 6))
                if best_score is None or rank < best_score:
                    best_score = rank
                    best_pt = pt
                    best_side = side

        if best_pt is not None and mode == "flank" and best_side:
            track.flank_side = best_side
        return best_pt

    def _keep_existing_move(
        self,
        u,
        u_spec,
        defenses: list,
        spears: list,
        track: _UnitTrack,
        view: View,
        solid_cells: set[tuple[int, int]],
    ) -> bool:
        """Keep an active escape/flank move if it is still safe and not yet arrived."""
        if u.order.verb != "move" or u.order.point is None:
            return False
        pt = u.order.point
        if dist(u.pos, pt) <= 0.75:
            return False
        if not self._segment_passable(u.pos, pt, solid_cells):
            return False
        if self.config.avoid_fire:
            if not self._segment_clear_of_defenses(u.pos, pt, u_spec, defenses):
                return False
            if self._point_ambush_margin(pt, track, view.tick) < 0.0:
                return False
        if self.config.bypass_spears and spears:
            if not self._segment_clear_of_spears(u.pos, pt, u_spec, spears, self.config.spear_danger):
                return False
        return True

    def apply(self, view: View, orders: Iterable[Order]) -> tuple[Order, ...]:
        """Revise only deployed melee cavalry combat/move orders; pass everything else through."""
        incoming = tuple(orders)
        self.stats["decisions"] += 1
        if not self.config.enabled:
            self._record_passive(view)
            self.stats["passthrough_orders"] += len(incoming)
            return incoming

        own_types = self._sync_profile(view)
        dt_s = self._update_clock(view)
        home = self._ensure_home(view, own_types)
        allies = set(view.allies) | {view.owner}
        own_by_id = {u.id: u for u in view.own}

        # Prune tracks for lost units.
        for uid in tuple(self._tracks):
            if uid not in own_by_id:
                del self._tracks[uid]

        # Gather visible enemies and remembered threats strictly from View.
        visible_enemies = {c.id: c for c in view.visible if c.owner not in allies}
        defenses: list = []
        seen_def_ids: set[int] = set()
        for c in (*view.visible, *view.memory):
            if c.owner in allies or not c.finished or c.id in seen_def_ids:
                continue
            ds = self.rules.types.get(c.kind)
            if _is_defense_building(ds):
                defenses.append((c, ds))
                seen_def_ids.add(c.id)

        spear_max_age = ceil(self.config.spear_memory_s * view.hz)
        mobile_enemies: list = []
        seen_mob_ids: set[int] = set()
        for c in view.visible:
            if c.owner in allies:
                continue
            es = self.rules.types.get(c.kind)
            if es is not None and not es.footprint and es.medium == "land" and es.attack > 0:
                mobile_enemies.append((c, es))
                seen_mob_ids.add(c.id)
        for c in view.memory:
            if c.owner in allies or c.id in seen_mob_ids:
                continue
            if 0 <= view.tick - c.tick <= spear_max_age:
                es = self.rules.types.get(c.kind)
                if es is not None and not es.footprint and es.medium == "land" and es.attack > 0:
                    mobile_enemies.append((c, es))
                    seen_mob_ids.add(c.id)

        visible_combat = [
            (c, self.rules.types[c.kind])
            for c in visible_enemies.values()
            if c.kind in self.rules.types
            and self.rules.types[c.kind].attack > 0
            and not self.rules.types[c.kind].gathers
            and (not self.rules.types[c.kind].footprint or c.finished)
        ]

        # Build known solid building footprints for passable waypoint checks.
        solid_cells: set[tuple[int, int]] = set()
        if self.grid is not None:
            for item in (*view.own, *view.visible, *view.memory):
                sp = self.rules.types.get(item.kind)
                if sp is not None and sp.footprint and item.kind not in self.rules.supplies:
                    solid_cells.update(self.grid.footprint(item.pos, sp.footprint))

        # Index incoming orders; preserve actors with duplicate incoming orders untouched.
        actor_counts = Counter(o.actor for o in incoming)
        incoming_by_actor: dict[int, Order] = {}
        for o in incoming:
            if actor_counts[o.actor] == 1:
                incoming_by_actor[o.actor] = o

        # Decide revisions for each deployed melee cavalry unit.
        revisions: dict[int, Order | None] = {}  # None means suppress incoming (keep u.order)
        for u in view.own:
            u_spec = own_types.get(u.kind)
            if not _is_melee_cavalry(u, u_spec):
                continue
            if actor_counts[u.id] > 1:
                continue
            inc = incoming_by_actor.get(u.id)
            if inc is not None and inc.verb not in COMBAT_VERBS:
                continue
            if u.order.verb not in COMBAT_VERBS and inc is None:
                continue

            track = self._tracks.get(u.id)
            if track is None:
                track = _UnitTrack(u.hp, u.pos, view.tick)
                self._tracks[u.id] = track
            else:
                hp_drop = track.last_hp - u.hp
                if hp_drop > 1e-6:
                    track.last_damage_tick = view.tick
                    track.last_damage_amount = hp_drop
                    if self.config.avoid_fire:
                        # Check whether any visible enemy could have dealt this hit.
                        explained = False
                        for c, cs in visible_combat:
                            reach = cs.reach + cs.speed * dt_s + 1.5
                            if (
                                _edge_dist(u.pos, u_spec, c.pos, cs) <= reach
                                or _edge_dist(track.last_pos, u_spec, c.pos, cs) <= reach
                            ):
                                explained = True
                                break
                        if not explained:
                            # Check if a visible villager could have dealt light melee damage.
                            for c in visible_enemies.values():
                                cs = self.rules.types.get(c.kind)
                                if cs is not None and cs.gathers and hp_drop <= max(3.5, cs.attack):
                                    if _edge_dist(u.pos, u_spec, c.pos, cs) <= cs.reach + 1.5:
                                        explained = True
                                        break
                        if not explained:
                            # Hit from fog (unscouted TC/castle/tower/ranged): record inferred ambush zone.
                            dx, dy = u.pos[0] - track.last_pos[0], u.pos[1] - track.last_pos[1]
                            moved = hypot(dx, dy)
                            if moved > 0.15:
                                bias_x = u.pos[0] + (dx / moved) * 2.5
                                bias_y = u.pos[1] + (dy / moved) * 2.5
                            else:
                                bias_x, bias_y = u.pos
                            if self.grid is not None:
                                bias_x = max(0.2, min(self.grid.width - 0.2, bias_x))
                                bias_y = max(0.2, min(self.grid.height - 0.2, bias_y))
                            track.ambush_pos = (bias_x, bias_y)
                            track.ambush_until = view.tick + ceil(self.config.ambush_memory_s * view.hz)
                            track.disengage_until = max(
                                track.disengage_until,
                                view.tick + ceil(self.config.disengage_cooldown_s * view.hz),
                            )
                track.last_hp = u.hp
                track.last_pos = u.pos
                track.last_tick = view.tick

            effective = inc if inc is not None else u.order
            spears = [(c, es) for c, es in mobile_enemies if _is_anti_cav(es, u_spec)] if self.config.bypass_spears else []
            active_defenses = defenses if self.config.avoid_fire else []

            desired = self._decide_cavalry(
                u,
                u_spec,
                own_types,
                effective,
                track,
                view,
                dt_s,
                visible_enemies,
                active_defenses,
                spears,
                visible_combat,
                solid_cells,
                home,
            )
            if desired is not None:
                if desired == u.order:
                    if inc is not None:
                        revisions[u.id] = None
                        self.stats["interventions"] += 1
                else:
                    revisions[u.id] = desired
                    self.stats["interventions"] += 1

        # Update own observed contact history for velocity estimation on next tick.
        self._prev_contacts = {
            c.id: (c.pos, view.tick) for c in view.visible if c.owner not in allies
        }

        # Reconstruct executable order tuple preserving all passthrough orders intact.
        out: list[Order] = []
        handled: set[int] = set()
        for o in incoming:
            if o.actor in revisions and actor_counts[o.actor] == 1:
                handled.add(o.actor)
                rev = revisions[o.actor]
                if rev is not None:
                    out.append(rev)
            else:
                out.append(o)
                self.stats["passthrough_orders"] += 1
        for uid, rev in revisions.items():
            if uid not in handled and rev is not None:
                out.append(rev)
        return tuple(out)

    def _allied_support_anchor(self, u, view: View, own_types: dict, defenses: list, spears: list) -> Point | None:
        """Nearest friendly/allied ranged unit or armed structure within kiting range."""
        allies = set(view.allies) | {view.owner}
        candidates: list[Point] = []
        for o in view.own:
            if o.id == u.id or o.inside or not o.finished:
                continue
            sp = own_types.get(o.kind)
            if sp is not None and sp.attack > 0 and sp.reach >= 3.0 and (not sp.footprint or not sp.needs_crew or o.capacity_used > 0):
                if dist(u.pos, o.pos) <= 10.0:
                    candidates.append(o.pos)
        for c in view.visible:
            if c.owner not in allies or not c.finished:
                continue
            sp = self.rules.types.get(c.kind)
            if sp is not None and sp.attack > 0 and sp.reach >= 3.0:
                if dist(u.pos, c.pos) <= 10.0:
                    candidates.append(c.pos)
        if not candidates:
            return None
        cx = sum(p[0] for p in candidates) / len(candidates)
        cy = sum(p[1] for p in candidates) / len(candidates)
        anchor = (cx, cy)
        if defenses and self._point_defense_margin(anchor, own_types[u.kind], defenses) < 0.0:
            return None
        return anchor

    def _flank_objective(
        self,
        u,
        u_spec,
        effective: Order,
        track: _UnitTrack,
        view: View,
        defenses: list,
        spears: list,
        home: Point,
    ) -> Point | None:
        """Choose a forward raid objective past a blocking spear screen."""
        if effective.verb == "assault" and effective.point is not None:
            if not defenses or self._point_defense_margin(effective.point, u_spec, defenses) >= 0.0:
                return effective.point
        if track.last_objective is not None:
            if dist(u.pos, track.last_objective) > 1.5 and (
                not defenses or self._point_defense_margin(track.last_objective, u_spec, defenses) >= 0.0
            ):
                return track.last_objective
        allies = set(view.allies) | {view.owner}
        mem_targets = [
            c for c in view.memory
            if c.owner not in allies
            and c.kind in self.rules.types
            and not _is_defense_building(self.rules.types[c.kind])
            and not _is_anti_cav(self.rules.types[c.kind], u_spec)
            and (not defenses or self._point_defense_margin(c.pos, u_spec, defenses) >= 0.0)
        ]
        if mem_targets:
            best_mem = min(mem_targets, key=lambda c: (round(dist(u.pos, c.pos), 6), c.id))
            return best_mem.pos
        if spears:
            sx = sum(s.pos[0] for s, _ in spears) / len(spears)
            sy = sum(s.pos[1] for s, _ in spears) / len(spears)
            # Only synthesize a forward bypass goal when the spear screen is genuinely ahead of u.
            if (sx - u.pos[0]) * self.facing > 0.5 and (sx - home[0]) * self.facing > 2.0:
                dx, dy = sx - home[0], sy - home[1]
                length = hypot(dx, dy)
                if length > 1e-6:
                    gx = sx + (dx / length) * 7.5
                    gy = sy + (dy / length) * 7.5
                    if self.grid is not None:
                        gx = max(1.0, min(self.grid.width - 1.0, gx))
                        gy = max(1.0, min(self.grid.height - 1.0, gy))
                    goal = (gx, gy)
                    if not defenses or self._point_defense_margin(goal, u_spec, defenses) >= 0.0:
                        return goal
        return None

    def _decide_cavalry(
        self,
        u,
        u_spec,
        own_types: dict,
        effective: Order,
        track: _UnitTrack,
        view: View,
        dt_s: float,
        visible_enemies: dict,
        defenses: list,
        spears: list,
        visible_combat: list,
        solid_cells: set[tuple[int, int]],
        home: Point,
    ) -> Order | None:
        """Return revised Order for cavalry ``u``, or ``None`` to keep ``effective``."""
        recent_dmg = (view.tick - track.last_damage_tick) <= ceil(3.0 * view.hz)
        hp_ratio = u.hp / u_spec.hp
        if effective.verb == "assault" and effective.point is not None:
            track.last_objective = effective.point
        support_anchor = self._allied_support_anchor(u, view, own_types, defenses, spears) if spears else None

        # 1. Low-HP disengage state & recovery.
        if self.config.retreat_low_hp:
            if track.low_hp_locked and hp_ratio >= self.config.reengage_hp_ratio:
                track.low_hp_locked = False
            near_combat = any(_edge_dist(u.pos, u_spec, c.pos, cs) <= 6.5 for c, cs in visible_combat)
            near_def = self._point_defense_margin(u.pos, u_spec, defenses) < 2.5
            near_spear = self._point_spear_dist(u.pos, u_spec, spears) < 5.0
            in_ambush = self._point_ambush_margin(u.pos, track, view.tick) < 1.5
            eff_target = visible_enemies.get(effective.target) if effective.verb == "attack" else None
            eff_target_combat = bool(
                eff_target is not None
                and eff_target.kind in self.rules.types
                and self.rules.types[eff_target.kind].attack > 0
                and not self.rules.types[eff_target.kind].gathers
            )
            heavy_dmg = recent_dmg and track.last_damage_amount >= 4.0
            if hp_ratio <= self.config.low_hp_ratio and (
                near_combat or near_def or near_spear or in_ambush or heavy_dmg or eff_target_combat
            ):
                track.low_hp_locked = True
            elif hp_ratio <= self.config.critical_hp_ratio and (recent_dmg or visible_enemies):
                track.low_hp_locked = True

            if track.low_hp_locked:
                threat_close = near_combat or near_def or near_spear or in_ambush or recent_dmg
                if threat_close or effective.verb in ("attack", "assault"):
                    # Actively move away from combat threats toward safety (not just guard in place).
                    if threat_close or dist(u.pos, home) > 5.0:
                        if self._keep_existing_move(u, u_spec, defenses, spears, track, view, solid_cells) and not threat_close:
                            track.was_disengaged = True
                            return u.order
                        pt = self._choose_waypoint(
                            u, u_spec, None, defenses, spears, visible_combat, track, view, dt_s, solid_cells,
                            mode="escape", home=home,
                        )
                        if pt is not None:
                            track.was_disengaged = True
                            self.stats["low_hp_disengages"] += 1
                            return Order(u.id, "move", point=pt)
                    # Already safe near home: hold instead of re-entering a lethal fight.
                    if effective.verb in ("attack", "assault"):
                        track.was_disengaged = True
                        self.stats["low_hp_disengages"] += 1
                        return Order(u.id, "guard")
                return None

        # 2. Immediate fire / unseen-ambush escape.
        in_fire = bool(defenses) and self._point_defense_margin(u.pos, u_spec, defenses) < 0.0
        in_ambush = self.config.avoid_fire and self._point_ambush_margin(u.pos, track, view.tick) < 0.0
        if in_fire or in_ambush:
            track.disengage_until = max(
                track.disengage_until, view.tick + ceil(self.config.disengage_cooldown_s * view.hz)
            )
            pt = self._choose_waypoint(
                u, u_spec, None, defenses, spears, visible_combat, track, view, dt_s, solid_cells,
                mode="escape", home=home,
            )
            if pt is not None:
                track.was_disengaged = True
                self.stats["ambush_escapes" if in_ambush and not in_fire else "fire_brakes"] += 1
                return Order(u.id, "move", point=pt)

        # 3. Immediate spear proximity check.
        spear_close = self.config.spear_danger + min(0.8, 0.5 * dt_s)
        min_spear = self._point_spear_dist(u.pos, u_spec, spears) if spears else 100.0
        if bool(spears) and min_spear <= spear_close:
            safe_alt, _ = self._pick_safe_target(
                u, u_spec, visible_enemies, defenses, spears, track, view, dt_s,
                check_fire=self.config.avoid_fire, check_spears=True, allow_flank=True,
            )
            healthy = hp_ratio > self.config.low_hp_ratio + 0.15
            goal = (
                safe_alt.pos if safe_alt is not None
                else (
                    self._flank_objective(u, u_spec, effective, track, view, defenses, spears, home)
                    if (healthy and min_spear > 1.7 and support_anchor is None)
                    else None
                )
            )
            mode = "flank" if goal is not None else "escape"
            escape_anchor = support_anchor if (support_anchor is not None and mode == "escape") else home
            pt = self._choose_waypoint(
                u, u_spec, goal, defenses, spears, visible_combat, track, view, dt_s, solid_cells,
                mode=mode, home=escape_anchor,
            )
            if pt is not None:
                track.was_disengaged = True
                self.stats["spear_bypasses"] += 1
                return Order(u.id, "move", point=pt)

        # 4. Evaluate current combat/move intent against known defenses and spear screens.
        if effective.verb == "attack":
            target = visible_enemies.get(effective.target)
            if target is None:
                return None
            t_spec = self.rules.types.get(target.kind)
            if t_spec is None:
                return None
            direct_ok, flank_ok = self._target_safe(
                u, u_spec, target, t_spec, defenses, spears, track, view, dt_s,
                check_fire=self.config.avoid_fire, check_spears=self.config.bypass_spears,
            )
            if direct_ok:
                # Target is safe: allow engagement (clear disengage flag if re-engaging!).
                if track.was_disengaged:
                    track.was_disengaged = False
                    track.flank_side = 0
                    self.stats["reengagements"] += 1
                return None

            # Current attack target is unsafe or blocked by spears/fire.
            # Try a directly safe alternative target first, or a flankable soft target.
            safe_alt, alt_direct = self._pick_safe_target(
                u, u_spec, visible_enemies, defenses, spears, track, view, dt_s,
                check_fire=self.config.avoid_fire, check_spears=self.config.bypass_spears, allow_flank=True,
            )
            if safe_alt is not None and alt_direct:
                if track.was_disengaged:
                    track.was_disengaged = False
                    track.flank_side = 0
                    self.stats["reengagements"] += 1
                return Order(u.id, "attack", safe_alt.id)

            # Flank toward either the original soft target (if only blocked by spears/edge),
            # a safe alternative soft target, or past a blocking spear screen when healthy
            # (unless allied ranged support is nearby to clear the spears first).
            flank_goal = None
            if flank_ok:
                flank_goal = target.pos
            elif safe_alt is not None:
                flank_goal = safe_alt.pos
            elif (
                self.config.bypass_spears
                and _is_anti_cav(t_spec, u_spec)
                and hp_ratio > self.config.low_hp_ratio + 0.15
                and support_anchor is None
            ):
                flank_goal = self._flank_objective(u, u_spec, effective, track, view, defenses, spears, home)

            if flank_goal is not None:
                if self._keep_existing_move(u, u_spec, defenses, spears, track, view, solid_cells):
                    if dist(u.order.point, flank_goal) < dist(u.pos, flank_goal) + 2.5:
                        track.was_disengaged = True
                        return u.order
                pt = self._choose_waypoint(
                    u, u_spec, flank_goal, defenses, spears, visible_combat, track, view, dt_s, solid_cells,
                    mode="flank", home=home,
                )
                if pt is not None:
                    track.was_disengaged = True
                    self.stats["spear_bypasses" if spears else "fire_brakes"] += 1
                    return Order(u.id, "move", point=pt)

            # No safe flankable target: actively disengage toward allied ranged support or safe standoff.
            escape_anchor = support_anchor if (support_anchor is not None and _is_anti_cav(t_spec, u_spec)) else home
            track.disengage_until = max(
                track.disengage_until, view.tick + ceil(self.config.disengage_cooldown_s * view.hz)
            )
            if self._keep_existing_move(u, u_spec, defenses, spears, track, view, solid_cells):
                track.was_disengaged = True
                return u.order
            pt = self._choose_waypoint(
                u, u_spec, None, defenses, spears, visible_combat, track, view, dt_s, solid_cells,
                mode="escape", home=escape_anchor,
            )
            if pt is not None:
                track.was_disengaged = True
                self.stats["spear_bypasses" if _is_anti_cav(t_spec, u_spec) else "fire_brakes"] += 1
                return Order(u.id, "move", point=pt)
            return None

        if effective.verb in ("assault", "move") and effective.point is not None:
            # Check if the upcoming movement segment enters known defense fire, ambush, or spear screen.
            lookahead = max(3.0, u_spec.speed * min(dt_s, 2.0) + 1.5)
            probe = _advance(u.pos, effective.point, lookahead)
            fire_blocked = self.config.avoid_fire and (
                not self._segment_clear_of_defenses(u.pos, probe, u_spec, defenses)
                or self._point_ambush_margin(probe, track, view.tick) < 0.0
            )
            spear_blocked = self.config.bypass_spears and bool(spears) and (
                not self._segment_clear_of_spears(u.pos, probe, u_spec, spears, self.config.spear_clearance)
            )
            if not fire_blocked and not spear_blocked:
                if track.was_disengaged and effective.verb == "assault":
                    track.was_disengaged = False
                    track.flank_side = 0
                    self.stats["reengagements"] += 1
                return None

            # Prefer striking a directly safe visible target over walking into fire/spears.
            safe_alt, alt_direct = self._pick_safe_target(
                u, u_spec, visible_enemies, defenses, spears, track, view, dt_s,
                check_fire=self.config.avoid_fire, check_spears=self.config.bypass_spears, allow_flank=True,
            )
            if safe_alt is not None and alt_direct:
                if track.was_disengaged:
                    track.was_disengaged = False
                    track.flank_side = 0
                    self.stats["reengagements"] += 1
                return Order(u.id, "attack", safe_alt.id)

            goal = safe_alt.pos if safe_alt is not None else effective.point
            # If the assault destination itself is inside defense fire and no safe target exists,
            # pull back / skirt outside fire rather than charging straight into the TC/castle.
            goal_in_fire = self.config.avoid_fire and self._point_defense_margin(goal, u_spec, defenses) < 0.0
            mode = "escape" if (goal_in_fire and safe_alt is None) else "flank"
            pt = self._choose_waypoint(
                u, u_spec, None if mode == "escape" else goal, defenses, spears, visible_combat,
                track, view, dt_s, solid_cells, mode=mode, home=home,
            )
            if pt is not None:
                track.was_disengaged = True
                self.stats["spear_bypasses" if spear_blocked and not fire_blocked else "fire_brakes"] += 1
                return Order(u.id, "move", point=pt)
            return None

        return None


class SafePursuitGovernor:
    """Runnable wrapper attaching ``SafePursuitController`` onto ``sim.settlement.Governor``."""

    def __init__(
        self,
        governor,
        controller: SafePursuitController | None = None,
        **controller_kwargs,
    ):
        self.governor = governor
        self.controller = (
            controller
            if controller is not None
            else SafePursuitController(
                rules=governor.rules,
                terrain=governor.grid.rows,
                home=governor.home,
                facing=governor.facing,
                **controller_kwargs,
            )
        )

    @property
    def name(self) -> str:
        return self.governor.name

    def __call__(self, view: View) -> tuple[Order, ...]:
        base_orders = self.governor(view)
        return self.controller.apply(view, base_orders)


def attach_safe_pursuit(
    controllers: dict,
    seats: Iterable[int],
    **controller_kwargs,
) -> dict:
    """Wrap selected ``Governor`` seats in-place-safe copy and return the new dict."""
    seat_set = set(seats)
    wrapped = {}
    for seat, bot in controllers.items():
        wrapped[seat] = SafePursuitGovernor(bot, **controller_kwargs) if seat in seat_set else bot
    return wrapped


# ---------------------------------------------------------------------------
# Reproducible small-world scenarios and paired Governor match evaluations
# ---------------------------------------------------------------------------

def _baseline_raid_orders(view: View, rules: Rules, rally: Point | None = None) -> tuple[Order, ...]:
    """Simple Governor-like melee combat order generator for focused small worlds."""
    allies = set(view.allies) | {view.owner}
    enemies = [c for c in view.visible if c.owner not in allies]
    orders: list[Order] = []
    for u in view.own:
        spec = rules.types[u.kind]
        if spec.footprint or spec.gathers or not spec.attack or not spec.speed or u.inside:
            continue
        if enemies:
            target = min(
                enemies,
                key=lambda c: (bool(rules.types[c.kind].footprint), round(dist(u.pos, c.pos), 6), c.hp, c.id),
            )
            desired = Order(u.id, "attack", target.id)
        elif rally is not None and dist(u.pos, rally) > 0.5:
            desired = Order(u.id, "assault", point=rally)
        else:
            desired = Order(u.id, "guard")
        if desired != u.order:
            orders.append(desired)
    return tuple(orders)


def _run_small_scenario(
    name: str,
    *,
    safe: bool = True,
    controller_kwargs: dict | None = None,
    slots: tuple[int, int] = (1, 2),
    ally_slot: int | None = None,
    seed: int = 11,
    hz: int = 4,
    mirrored: bool = False,
    rules: Rules | None = None,
) -> dict:
    rules = rules or Rules.load()
    attacker, defender = slots
    facing = -1 if mirrored else 1
    map_w, map_h = 56, 32

    def pt(x: float, y: float) -> Point:
        return (float(map_w - x) if mirrored else float(x), float(y))

    water_y = 22 if "coastal" in name else None
    grid = Grid.plain(map_w, map_h, water_y=water_y)
    roster = [
        Slot(attacker, team=1, age=3, stock=(200, 100, 100, 0), facing=facing),
        Slot(defender, team=2, age=3, stock=(200, 100, 100, 0), facing=-facing),
    ]
    if ally_slot is not None:
        roster.append(Slot(ally_slot, team=1, age=3, facing=facing))

    prep_s = 12.0 if ("known" in name or "reengage_tc" in name) else 0.0
    seconds = 48.0 if name == "ally_clears_spears_reengage" else (36.0 if ("reengage" in name or "spear" in name) else 28.0)
    w = World(grid, roster, seed=seed, rules=rules, hz=hz, limit_s=prep_s + seconds, trace=True)

    home = pt(8.0, 16.0)
    home_tc = w.spawn(attacker, "town_center", pt(6.0, 12.0))
    defense = None
    spears: list[int] = []
    baits: list[int] = []
    ally_units: list[int] = []
    lure_goal = pt(36.0, 18.5)
    return_goal = pt(24.0, 18.5)

    if name == "no_threat_raid":
        baits.append(w.spawn(defender, "villager", pt(24.0, 16.5)))
        baits.append(w.spawn(defender, "villager", pt(26.0, 18.0)))
        knights = [w.spawn(attacker, "knight", pt(18.0, 16.5))]
    elif name in ("lure_tc_known", "lure_tc_hidden"):
        defense = w.spawn(defender, "town_center", pt(38.0, 18.0), garrison=8)
        if "known" in name:
            scout = w.spawn(attacker, "scout", pt(33.5, 13.5))
            w.issue({defender: [Order(defense, "idle")], attacker: [Order(scout, "move", point=pt(16.0, 8.0))]})
            w.advance(until=prep_s)
            w.issue({defender: [Order(defense, "guard")]})
        baits.append(w.spawn(defender, "villager", pt(23.0, 18.5)))
        knights = [w.spawn(attacker, "knight", pt(18.5, 18.5))]
    elif name in ("lure_coastal_known", "lure_coastal_hidden"):
        defense = w.spawn(defender, "castle", pt(40.0, 19.0))
        if "known" in name:
            scout = w.spawn(attacker, "scout", pt(33.5, 13.5))
            w.issue({defender: [Order(defense, "idle")], attacker: [Order(scout, "move", point=pt(16.0, 8.0))]})
            w.advance(until=prep_s)
            w.issue({defender: [Order(defense, "guard")]})
        baits.append(w.spawn(defender, "villager", pt(24.0, 18.5)))
        baits.append(w.spawn(defender, "villager", pt(32.0, 18.5)))
        lure_goal = pt(32.5, 18.5)
        knights = [w.spawn(attacker, "knight", pt(18.5, 18.5))]
    elif name == "spear_screen_bypass":
        spears.append(w.spawn(defender, "pikeman", pt(22.0, 15.5)))
        spears.append(w.spawn(defender, "pikeman", pt(22.0, 17.5)))
        baits.append(w.spawn(defender, "villager", pt(29.0, 16.0)))
        baits.append(w.spawn(defender, "villager", pt(30.0, 17.5)))
        knights = [
            w.spawn(attacker, "knight", pt(16.0, 16.0)),
            w.spawn(attacker, "knight", pt(16.0, 17.2)),
        ]
    elif name == "low_hp_disengage":
        spears.append(w.spawn(defender, "pikeman", pt(23.0, 16.5)))
        baits.append(w.spawn(defender, "archer", pt(24.0, 15.5)))
        knights = [w.spawn(attacker, "knight", pt(19.0, 16.5), hp=28)]
    elif name == "allied_defense_and_spears":
        if ally_slot is None:
            raise ValueError("allied_defense_and_spears requires ally_slot")
        ally_units.append(w.spawn(ally_slot, "castle", pt(30.0, 15.0)))
        ally_units.append(w.spawn(ally_slot, "pikeman", pt(23.5, 16.0)))
        w.issue({ally_slot: [Order(ally_units[0], "idle"), Order(ally_units[1], "idle")]})
        baits.append(w.spawn(defender, "villager", pt(25.0, 16.5)))
        knights = [w.spawn(attacker, "knight", pt(19.5, 16.5))]
    elif name == "ally_clears_spears_reengage":
        if ally_slot is None:
            raise ValueError("ally_clears_spears_reengage requires ally_slot")
        spears.append(w.spawn(defender, "spearman", pt(23.0, 16.5)))
        baits.append(w.spawn(defender, "villager", pt(29.0, 16.5)))
        for idx in range(5):
            ally_units.append(w.spawn(ally_slot, "crossbowman", pt(19.5, 14.7 + idx * 0.9)))
        knights = [w.spawn(attacker, "knight", pt(18.5, 16.5))]
    elif name == "disengage_and_reengage_tc":
        defense = w.spawn(defender, "town_center", pt(38.0, 18.0), garrison=8)
        scout = w.spawn(attacker, "scout", pt(33.5, 13.5))
        w.issue({defender: [Order(defense, "idle")], attacker: [Order(scout, "move", point=pt(16.0, 8.0))]})
        w.advance(until=prep_s)
        w.issue({defender: [Order(defense, "guard")]})
        baits.append(w.spawn(defender, "villager", pt(23.0, 18.5)))
        knights = [w.spawn(attacker, "knight", pt(18.5, 18.5))]
    else:
        raise ValueError(f"unknown scenario {name!r}")

    t0 = w.tick
    init_hp = sum(w.units[k].hp for k in knights)
    ctrl = SafePursuitController(
        rules=rules,
        terrain=grid.rows,
        home=home,
        facing=facing,
        **(controller_kwargs or {}),
    )
    if not safe:
        ctrl = SafePursuitController(rules=rules, terrain=grid.rows, home=home, facing=facing, enabled=False)

    queued_villager = False
    danger_ticks = 0
    known_danger_ticks = 0
    saw_disengage = False
    reengaged_after = False
    ally_cleared_tick = None

    while w.outcome is None:
        rel = w.tick - t0
        view = w.observe(attacker)
        for k in knights:
            ku = w.units.get(k)
            du = w.units.get(defense) if defense is not None else None
            if ku is not None and du is not None and can_fire(du, ku, w.spec(du), w.spec(ku)):
                danger_ticks += 1
                dh = w.contact_id(attacker, defense)
                if dh is not None and any(c.id == dh for c in (*view.visible, *view.memory)):
                    known_danger_ticks += 1

        # Defender behavior per scenario.
        def_orders: list[Order] = []
        if "lure_" in name:
            for b in baits[:1]:
                bu = w.units.get(b)
                if bu is not None and bu.order.verb == "idle" and dist(bu.pos, lure_goal) > 0.3:
                    def_orders.append(Order(b, "move", point=lure_goal))
        elif name == "disengage_and_reengage_tc":
            for b in baits:
                bu = w.units.get(b)
                if bu is None:
                    continue
                target_pt = lure_goal if rel < int(14 * hz) else return_goal
                if bu.order.verb != "move" or bu.order.point != target_pt:
                    if dist(bu.pos, target_pt) > 0.3:
                        def_orders.append(Order(b, "move", point=target_pt))
        elif name in ("spear_screen_bypass", "low_hp_disengage", "ally_clears_spears_reengage"):
            dview = w.observe(defender)
            screen_anchor = pt(23.0, 16.5)
            for s in spears:
                su = w.units.get(s)
                if su is None:
                    continue
                vis_foes = [c for c in dview.visible if c.owner == attacker]
                if vis_foes:
                    nearest = min(vis_foes, key=lambda c: (dist(su.pos, c.pos), c.id))
                    # In spear_screen_bypass, pikemen screen in front of the villagers (guarding
                    # within a 7-tile defensive zone instead of abandoning the economy completely).
                    if name == "spear_screen_bypass" and dist(nearest.pos, screen_anchor) > 7.0:
                        want = Order(s, "move", point=screen_anchor) if dist(su.pos, screen_anchor) > 1.0 else Order(s, "guard")
                    else:
                        want = Order(s, "attack", nearest.id)
                    if su.order != want:
                        def_orders.append(want)
            if name == "low_hp_disengage":
                for b in baits:
                    bu = w.units.get(b)
                    if bu is not None and bu.kind == "archer":
                        vis_foes = [c for c in dview.visible if c.owner == attacker]
                        if vis_foes:
                            want = Order(b, "attack", vis_foes[0].id)
                            if bu.order != want:
                                def_orders.append(want)

        # Ally behavior when present.
        ally_orders: list[Order] = []
        if name == "ally_clears_spears_reengage" and ally_slot is not None:
            aview = w.observe(ally_slot)
            vis_spears = [c for c in aview.visible if c.owner == defender and c.kind in ("spearman", "pikeman")]
            if vis_spears:
                for au_id in ally_units:
                    au = w.units.get(au_id)
                    if au is not None:
                        want = Order(au_id, "attack", vis_spears[0].id)
                        if au.order != want:
                            ally_orders.append(want)
            elif ally_cleared_tick is None and all(s not in w.units for s in spears):
                ally_cleared_tick = rel

        # Attacker baseline orders (including an independent TC train order to verify passthrough).
        rally_pt = lure_goal if ("lure_" in name or name == "disengage_and_reengage_tc") else pt(28.5, 16.5)
        base = list(_baseline_raid_orders(view, rules, rally=rally_pt))
        tc_u = next((u for u in view.own if u.id == home_tc), None)
        if not queued_villager and tc_u is not None and not tc_u.queue and view.stock[0] >= 50:
            base.append(Order(home_tc, "train", item="villager"))
            queued_villager = True
        revised = ctrl.apply(view, base)

        for o in revised:
            if o.actor in knights:
                if o.verb == "move":
                    saw_disengage = True
                elif o.verb == "attack" and saw_disengage:
                    reengaged_after = True

        intents: dict[int, list[Order]] = {attacker: list(revised)}
        if def_orders:
            intents[defender] = def_orders
        if ally_orders and ally_slot is not None:
            intents[ally_slot] = ally_orders
        receipts = w.issue(intents)
        rejected = [r for r in receipts if r[0] == attacker and r[2]]
        if rejected:
            raise AssertionError(f"controller emitted rejected order in {name}: {rejected}")
        w.step()

    audit(w)
    ev = [e for e in w.events if e["tick"] >= t0]
    cav_set = set(knights)
    bait_set = set(baits)
    spear_set = set(spears)
    hits_on_bait = [e for e in ev if e["event"] == "damage" and e["actor"] in cav_set and e["target"] in bait_set]
    dmg_from_def = sum(
        e["damage"] for e in ev if e["event"] == "damage" and e["target"] in cav_set and e["actor"] == defense
    )
    dmg_from_spear = sum(
        e["damage"] for e in ev if e["event"] == "damage" and e["target"] in cav_set and e["actor"] in spear_set
    )
    final_hp = sum(w.units[k].hp for k in knights if k in w.units)
    survived = sum(1 for k in knights if k in w.units)
    baits_killed = sum(1 for b in baits if b not in w.units)
    return dict(
        scenario=name,
        arm="safe" if safe else "baseline",
        slots=slots,
        mirrored=mirrored,
        seed=seed,
        hz=hz,
        knights_start=len(knights),
        knights_survived=survived,
        hp_lost=round(float(init_hp - final_hp), 2),
        final_hp=round(float(final_hp), 2),
        danger_s=round(danger_ticks / hz, 3),
        known_danger_s=round(known_danger_ticks / hz, 3),
        dmg_from_defense=round(float(dmg_from_def), 2),
        dmg_from_spears=round(float(dmg_from_spear), 2),
        bait_strikes=len(hits_on_bait),
        bait_damage=round(float(sum(e["damage"] for e in hits_on_bait)), 2),
        baits_killed=baits_killed,
        baits_total=len(baits),
        saw_disengage=saw_disengage,
        reengaged=reengaged_after or ctrl.stats["reengagements"] > 0,
        villager_trained=w.produced[attacker, "villager"],
        interventions=ctrl.stats["interventions"],
        fire_brakes=ctrl.stats["fire_brakes"],
        ambush_escapes=ctrl.stats["ambush_escapes"],
        spear_bypasses=ctrl.stats["spear_bypasses"],
        low_hp_disengages=ctrl.stats["low_hp_disengages"],
        reengagements=ctrl.stats["reengagements"],
    )


def small_world_suite(seed: int = 11, hz: int = 4) -> list[dict]:
    """Run paired baseline vs safe-pursuit across all small-world scenarios."""
    cases = (
        ("no_threat_raid", None),
        ("lure_tc_known", None),
        ("lure_tc_hidden", None),
        ("lure_coastal_known", None),
        ("lure_coastal_hidden", None),
        ("spear_screen_bypass", None),
        ("low_hp_disengage", None),
        ("allied_defense_and_spears", 3),
        ("ally_clears_spears_reengage", 3),
        ("disengage_and_reengage_tc", None),
    )
    rows: list[dict] = []
    for name, ally in cases:
        for safe in (False, True):
            rows.append(_run_small_scenario(name, safe=safe, ally_slot=ally, seed=seed, hz=hz))
    return rows


def run_governor_pair(
    cfg: Match,
    *,
    seed: int = 1,
    seat: int = 1,
    reverse: bool = False,
    rules: Rules | None = None,
    controller_kwargs: dict | None = None,
) -> dict:
    """Run a paired normal ``Governor`` match: baseline vs ``SafePursuitGovernor`` on ``seat``."""
    rules = rules or Rules.load()

    def _play(enabled: bool) -> dict:
        w, bots = match_setup(cfg, seed=seed, rules=rules, trace=True, reverse=reverse)
        wrapped = attach_safe_pursuit(bots, [seat], enabled=enabled, **(controller_kwargs or {}))
        res = run_world(w, wrapped, interval=cfg.interval)
        ctrl = wrapped[seat].controller
        cav_kinds = {
            name for name, sp in rules.types.items()
            if sp.group == "cavalry" and sp.medium == "land" and not sp.footprint and sp.reach < 1.0
        }
        cav_ids = {
            e["actor"] for e in w.events
            if e["event"] == "spawn" and e["owner"] == seat and e["kind_name"] in cav_kinds
        }
        dmg_def = sum(
            e["damage"] for e in w.events
            if e["event"] == "damage" and e["target"] in cav_ids
            and e["weapon"] in ("town_center", "castle", "tower")
        )
        dmg_spear = sum(
            e["damage"] for e in w.events
            if e["event"] == "damage" and e["target"] in cav_ids
            and e["weapon"] in ("spearman", "pikeman")
        )
        dmg_dealt = sum(
            e["damage"] for e in w.events
            if e["event"] == "damage" and e["actor"] in cav_ids
        )
        p = res["players"][str(seat)]
        opp_vils_lost = sum(
            row["lost"].get("villager", 0)
            for sid, row in res["players"].items()
            if int(sid) != seat and not w.allied(seat, int(sid))
        )
        opp_loss_val = sum(
            row["loss_value"]
            for sid, row in res["players"].items()
            if int(sid) != seat and not w.allied(seat, int(sid))
        )
        cav_lost = sum(p["lost"].get(k, 0) for k in cav_kinds)
        cav_alive = sum(p["alive"].get(k, 0) for k in cav_kinds)
        cav_hp = round(sum(p["remaining_hp"].get(k, 0.0) for k in cav_kinds), 2)
        return dict(
            enabled=enabled,
            status=res["status"],
            winners=res["winners"],
            time=res["time"],
            checksum=w.checksum(),
            cav_spawned=len(cav_ids),
            cav_alive=cav_alive,
            cav_lost=cav_lost,
            cav_hp=cav_hp,
            cav_dmg_from_def=round(float(dmg_def), 2),
            cav_dmg_from_spear=round(float(dmg_spear), 2),
            cav_dmg_dealt=round(float(dmg_dealt), 2),
            own_loss_value=p["loss_value"],
            opp_loss_value=opp_loss_val,
            opp_villagers_lost=opp_vils_lost,
            interventions=ctrl.stats["interventions"],
            fire_brakes=ctrl.stats["fire_brakes"],
            ambush_escapes=ctrl.stats["ambush_escapes"],
            spear_bypasses=ctrl.stats["spear_bypasses"],
            low_hp_disengages=ctrl.stats["low_hp_disengages"],
            reengagements=ctrl.stats["reengagements"],
        )

    base = _play(False)
    safe = _play(True)
    return dict(
        terrain=cfg.terrain,
        strategies=cfg.strategies,
        teams=cfg.teams,
        seed=seed,
        seat=seat,
        reverse=reverse,
        limit_s=cfg.limit_s,
        baseline=base,
        safe=safe,
        delta=dict(
            cav_lost=safe["cav_lost"] - base["cav_lost"],
            cav_dmg_from_def=round(safe["cav_dmg_from_def"] - base["cav_dmg_from_def"], 2),
            cav_dmg_from_spear=round(safe["cav_dmg_from_spear"] - base["cav_dmg_from_spear"], 2),
            cav_dmg_dealt=round(safe["cav_dmg_dealt"] - base["cav_dmg_dealt"], 2),
            own_loss_value=safe["own_loss_value"] - base["own_loss_value"],
            opp_loss_value=safe["opp_loss_value"] - base["opp_loss_value"],
        ),
    )


def paired_governor_suite(seeds: Sequence[int] = (1, 2)) -> list[dict]:
    """Short paired normal-match benchmarks across open, Castle-Age, coast, and 2v1 allied layouts."""
    configs = (
        Match(
            teams=(None, None),
            strategies=("rush", "balanced"),
            terrain="open",
            spacing=32,
            limit_s=1200,
            hz=2,
            interval=2,
        ),
        Match(
            teams=(None, None),
            strategies=("balanced", "rush"),
            terrain="open",
            spacing=36,
            limit_s=1800,
            hz=2,
            interval=3,
        ),
        Match(
            teams=(None, None),
            strategies=("rush", "balanced"),
            terrain="coast",
            spacing=32,
            limit_s=900,
            hz=2,
            interval=2,
            ages=(2, 2),
            stock=(500, 500, 300, 150),
        ),
        Match(
            teams=(1, 1, 2),
            strategies=("rush", "balanced", "balanced"),
            terrain="open",
            spacing=32,
            limit_s=720,
            hz=2,
            interval=2,
            ages=(2, 2, 2),
            stock=(450, 450, 250, 150),
        ),
    )
    rows: list[dict] = []
    for cfg in configs:
        for seed in seeds:
            rows.append(run_governor_pair(cfg, seed=seed, seat=1, reverse=False))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run AOE2 Sim safe-pursuit small-world and Governor paired checks.")
    ap.add_argument("--mode", choices=("all", "small", "governor"), default="all")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--hz", type=int, default=4)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    result: dict = {}
    if args.mode in ("all", "small"):
        result["small_worlds"] = small_world_suite(seed=args.seed, hz=args.hz)
    if args.mode in ("all", "governor"):
        result["governor_pairs"] = paired_governor_suite(seeds=(1, 2))

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if "small_worlds" in result:
        print("=== Small-World Scenarios ===")
        print(
            f"{'scenario':28} {'arm':8} {'surv':>4} {'hp_lost':>7} {'def_dmg':>7} {'sp_dmg':>6} "
            f"{'hits':>4} {'kill':>4} {'dis':>3} {'re':>3} {'intv':>4}"
        )
        for r in result["small_worlds"]:
            print(
                f"{r['scenario']:28} {r['arm']:8} {r['knights_survived']:>4d} {r['hp_lost']:>7.1f} "
                f"{r['dmg_from_defense']:>7.1f} {r['dmg_from_spears']:>6.1f} {r['bait_strikes']:>4d} "
                f"{r['baits_killed']:>4d} {int(r['saw_disengage']):>3d} {int(r['reengaged']):>3d} "
                f"{r['interventions']:>4d}"
            )
    if "governor_pairs" in result:
        print("\n=== Paired Normal Governor Matches ===")
        print(
            f"{'terrain':7} {'strategies':17} {'teams':7} {'seed':>4} {'cav_lost(B->S)':>14} "
            f"{'def_dmg(B->S)':>15} {'sp_dmg(B->S)':>14} {'own_loss(B->S)':>15} {'opp_loss(B->S)':>15} {'intv':>5}"
        )
        for r in result["governor_pairs"]:
            b, s = r["baseline"], r["safe"]
            teams_str = ",".join("S" if t is None else str(t) for t in r["teams"])
            strat_str = "/".join(x[:3] for x in r["strategies"])
            print(
                f"{r['terrain']:7} {strat_str:17} {teams_str:7} {r['seed']:>4d} "
                f"{b['cav_lost']:>5d} -> {s['cav_lost']:<5d} "
                f"{b['cav_dmg_from_def']:>6.1f} -> {s['cav_dmg_from_def']:<6.1f} "
                f"{b['cav_dmg_from_spear']:>5.1f} -> {s['cav_dmg_from_spear']:<5.1f} "
                f"{b['own_loss_value']:>6d} -> {s['own_loss_value']:<6d} "
                f"{b['opp_loss_value']:>6d} -> {s['opp_loss_value']:<6d} {s['interventions']:>5d}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
