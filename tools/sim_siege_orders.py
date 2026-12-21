"""Composable siege-ram order modifier for Governor-like controllers in AOE2 Sim.

Reads only the seat's current View, public Rules, public terrain, and incoming
orders. Never inspects World, enemy hidden orders, or referee receipts, and
never controls enemy units. Only manages fielded melee siege rams' movement,
attack, and standby orders while preserving all other orders verbatim.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from math import ceil, dist, floor, hypot
from typing import Callable, Iterable, Sequence

from sim import Order, Rules, Slot, View, World
from sim.map import Grid
from sim.match import Match, openings as load_openings, setup as setup_match
from sim.run import run as run_sim
from sim.settlement import Governor

MANAGED_VERBS = frozenset(("move", "attack", "assault", "guard", "idle"))


def _copy_grid(terrain: Grid | Sequence[str]) -> Grid:
    if isinstance(terrain, Grid):
        return Grid(terrain.rows, terrain.heights)
    if isinstance(terrain, (str, bytes)):
        raise TypeError("terrain must be a Grid or sequence of row strings")
    return Grid(terrain)


def _spec_damage(attacker, defender) -> float:
    """Pure public-rules damage calculation matching sim.combat.damage."""
    if attacker.attacks and defender.armors:
        defense = dict(defender.armors)
        return float(
            max(
                1,
                sum(max(0, atk - defense[cls]) for cls, atk in attacker.attacks if cls in defense),
            )
        )
    base = max(0.0, attacker.attack - (defender.shield if attacker.pierce else defender.armor))
    bonus = sum(val for key, val in attacker.bonus if key in (defender.group, defender.name))
    return float(max(1.0, base + bonus))


def _edge_distance(pa: tuple[float, float], sa, pb: tuple[float, float], sb) -> float:
    half = (sa.footprint + sb.footprint) / 2.0
    radius = (0.0 if sa.footprint else sa.radius) + (0.0 if sb.footprint else sb.radius)
    dx = max(0.0, abs(pa[0] - pb[0]) - half)
    dy = max(0.0, abs(pa[1] - pb[1]) - half)
    return max(0.0, hypot(dx, dy) - radius)


def _is_melee_ram(spec) -> bool:
    return (
        spec.group == "siege"
        and spec.medium == "land"
        and not spec.footprint
        and spec.speed > 0
        and spec.attack > 0
        and spec.reach < 2.0
        and not spec.projectile
    )


def _is_land_escort(spec) -> bool:
    return (
        spec.medium == "land"
        and not spec.footprint
        and spec.speed > 0
        and spec.attack > 0
        and not spec.gathers
        and not _is_melee_ram(spec)
    )


def _escort_power(spec, hp: float) -> float:
    if not spec.hp or spec.reload <= 0:
        return 0.0
    dps = (spec.attack * spec.shots) / spec.reload
    melee_weight = 1.2 if not spec.pierce else 1.0
    return dps * melee_weight * max(0.0, min(1.0, hp / spec.hp))


def _anti_ram_dps(spec, ram_spec) -> float:
    if not spec.attack or spec.reload <= 0:
        return 0.0
    if spec.footprint:
        if spec.needs_crew:
            # Contact hides enemy garrison count; assume conservative partial crew.
            est_shots = spec.shots + min(spec.garrison, 6) // 2
        else:
            est_shots = spec.shots
    else:
        est_shots = spec.shots
    return (_spec_damage(spec, ram_spec) * est_shots) / spec.reload


def _path_length(start: tuple[float, float], path: Sequence[tuple[float, float]]) -> float:
    total = 0.0
    prev = start
    for point in path:
        total += dist(prev, point)
        prev = point
    return total


def _segment_cells(a: tuple[float, float], b: tuple[float, float]) -> list[tuple[int, int]]:
    """Sample integer grid cells along segment a -> b."""
    steps = max(1, ceil(dist(a, b) * 4.0))
    seen: list[tuple[int, int]] = []
    last = None
    for i in range(steps + 1):
        t = i / steps
        cell = (floor(a[0] + (b[0] - a[0]) * t), floor(a[1] + (b[1] - a[1]) * t))
        if cell != last:
            seen.append(cell)
            last = cell
    return seen


@dataclass(frozen=True)
class SiegeConfig:
    """Tunable parameters for SiegeOrderModifier. All distances in tiles, times in seconds."""

    escort_radius: float = 9.5
    threat_radius: float = 7.5
    site_threat_radius: float = 6.5
    worker_swarm_radius: float = 2.2
    follow_gap: float = 3.2
    staging_offset: float = 1.8
    move_hysteresis: float = 1.1
    stall_s: float = 3.0
    avoid_ttl_s: float = 16.0
    min_anti_ram_dps: float = 0.9
    escort_ratio: float = 0.85
    min_cluster_power: float = 3.5
    breach_penalty: float = 4.0
    sticky_bonus: float = 2.5
    in_reach_bonus: float = 5.0
    retreat_step: float = 5.0
    unexpected_damage_hp: float = 3.0


@dataclass
class _RamState:
    locked_target: int = 0
    last_hp: float | None = None
    checkpoint: tuple[float, float] | None = None
    stall_since: int = 0
    avoid_until: dict[int, int] = field(default_factory=dict)
    flank_target: int = 0
    flank_point: tuple[float, float] | None = None
    flank_until: int = 0
    last_reason: str = ""


class SiegeOrderModifier:
    """Composable order modifier that refines fielded melee-ram commands.

    Instantiate with public ``Rules`` and public terrain (``Grid`` or row strings),
    then call ``apply(view, orders)`` to obtain a new ``tuple[Order, ...]``.
    """

    def __init__(
        self,
        rules: Rules,
        terrain: Grid | Sequence[str],
        *,
        config: SiegeConfig | None = None,
    ) -> None:
        if not isinstance(rules, Rules):
            raise TypeError("rules must be a sim.Rules instance")
        self.rules = rules
        self.terrain = _copy_grid(terrain)
        self.config = config or SiegeConfig()
        self._profile_key: tuple[str, tuple[str, ...]] | None = None
        self._profile = None
        self._roles_key: tuple[str, tuple[str, ...]] | None = None
        self._roles: dict[str, frozenset[str]] = {}
        self._states: dict[tuple[int, int], _RamState] = {}
        self.last_reasons: dict[int, str] = {}

    def _resolve_profile(self, view: View):
        key = (view.civ, view.techs)
        if key != self._profile_key or self._profile is None:
            self._profile = self.rules.profile(view.civ, view.techs)
            self._profile_key = key
        types, techs, _, supplies, _, _ = self._profile
        if key != self._roles_key:
            unit_producers = frozenset(
                site
                for spec in types.values()
                for site in (spec.producer, *spec.producers)
                if site
            )
            tech_producers = frozenset(
                site
                for tech in techs.values()
                for site in (tech.producer, *tech.producers)
                if site
            )
            military_producers = frozenset(
                site
                for spec in types.values()
                if spec.medium == "land"
                and not spec.footprint
                and spec.speed > 0
                and spec.attack > 0
                and not spec.gathers
                for site in (spec.producer, *spec.producers)
                if site in types and types[site].footprint
            )
            worker_producers = frozenset(
                site
                for spec in types.values()
                if spec.gathers and spec.medium == "land"
                for site in (spec.producer, *spec.producers)
                if site in types and types[site].footprint
            )
            command_bases = frozenset(
                name
                for name, spec in types.items()
                if spec.footprint >= 3
                and spec.garrison > 0
                and spec.accepts
                and (name in worker_producers or name in unit_producers)
            )
            fortifications = frozenset(
                name
                for name, spec in types.items()
                if spec.footprint > 0 and spec.attack > 0 and name not in command_bases
            )
            walls = frozenset(
                name
                for name, spec in types.items()
                if spec.footprint in (1, 2)
                and not spec.attack
                and not spec.housing
                and not spec.accepts
                and name not in unit_producers
                and name not in tech_producers
                and name not in supplies
            )
            econ_hubs = frozenset(
                name
                for name, spec in types.items()
                if spec.footprint >= 3
                and name not in military_producers
                and name not in command_bases
                and name not in fortifications
                and name not in walls
                and name not in supplies
            )
            self._roles = {
                "military_producers": military_producers,
                "command_bases": command_bases,
                "fortifications": fortifications,
                "walls": walls,
                "econ_hubs": econ_hubs,
            }
            self._roles_key = key
        return types, supplies, self._roles

    def _build_grids(self, view: View, types: dict, supplies: dict, wall_names: frozenset[str]):
        nav = Grid(self.terrain.rows, self.terrain.heights)
        breach = Grid(self.terrain.rows, self.terrain.heights)
        wall_tiles: dict[tuple[int, int], object] = {}

        def add_solid(grid: Grid, pos: tuple[float, float], width: int, uid: int) -> None:
            for tile in grid.footprint(pos, width):
                grid.solid[tile] = uid

        for u in view.own:
            spec = types.get(u.kind)
            if spec and spec.footprint and u.kind not in supplies:
                add_solid(nav, u.pos, spec.footprint, u.id)
                add_solid(breach, u.pos, spec.footprint, u.id)

        for idx, c in enumerate(view.visible, 1):
            spec = types.get(c.kind)
            if not spec or not spec.footprint or c.kind in supplies:
                continue
            add_solid(nav, c.pos, spec.footprint, -idx)
            is_enemy_wall = c.owner not in view.allies and c.kind in wall_names
            if is_enemy_wall:
                for tile in nav.footprint(c.pos, spec.footprint):
                    wall_tiles[tile] = c
            else:
                add_solid(breach, c.pos, spec.footprint, -idx)

        for idx, c in enumerate(view.memory, 1):
            spec = types.get(c.kind)
            if not spec or not spec.footprint or c.kind in supplies:
                continue
            add_solid(nav, c.pos, spec.footprint, -(100000 + idx))
            if not (c.owner not in view.allies and c.kind in wall_names):
                add_solid(breach, c.pos, spec.footprint, -(100000 + idx))

        return nav, breach, wall_tiles

    def _route_len(
        self,
        grid: Grid,
        start: tuple[float, float],
        dest: tuple[float, float],
        stop: float,
    ) -> tuple[float | None, list[tuple[float, float]]]:
        distance = dist(start, dest)
        if distance <= stop + 1e-6:
            return 0.0, []
        ratio = max(0.0, 1.0 - stop / distance)
        end = (start[0] + (dest[0] - start[0]) * ratio, start[1] + (dest[1] - start[1]) * ratio)
        if grid.straight(start, end, "land"):
            return dist(start, end), [end]
        path = grid.route(start, dest, "land", stop)
        if not path:
            return None, []
        return _path_length(start, path), path

    def _find_breach_wall(
        self,
        nav: Grid,
        breach: Grid,
        wall_tiles: dict[tuple[int, int], object],
        ram,
        ram_spec,
        dest: tuple[float, float],
        stop: float,
        types: dict,
        avoid: set[int],
    ):
        if not wall_tiles:
            return None
        b_len, b_path = self._route_len(breach, ram.pos, dest, stop)
        if b_len is None or not b_path:
            return None
        prev = ram.pos
        seen_ids: set[int] = set()
        for wp in b_path:
            for cell in _segment_cells(prev, wp):
                wall = wall_tiles.get(cell)
                if wall is None or wall.id in seen_ids or wall.id in avoid:
                    continue
                seen_ids.add(wall.id)
                w_spec = types[wall.kind]
                w_stop = ram_spec.reach + ram_spec.radius + w_spec.footprint / 2.0
                w_len, _ = self._route_len(nav, ram.pos, wall.pos, w_stop)
                if w_len is not None:
                    return wall, w_len
            prev = wp
        return None

    def _best_escort_cluster(self, ram_pos: tuple[float, float], escorts: list[tuple]):
        """Select a coherent friendly combat escort cluster (own + allied)."""
        if not escorts:
            return None
        best = None
        for idx, (pos, power, active) in enumerate(escorts):
            members = [e for e in escorts if dist(pos, e[0]) <= self.config.escort_radius]
            total_power = sum(e[1] for e in members)
            count = len(members)
            if count < 2 and total_power < self.config.min_cluster_power:
                continue
            cx = sum(e[0][0] * max(e[1], 0.1) for e in members) / sum(max(e[1], 0.1) for e in members)
            cy = sum(e[0][1] * max(e[1], 0.1) for e in members) / sum(max(e[1], 0.1) for e in members)
            active_bonus = 1.25 if any(e[2] for e in members) else 1.0
            score = (total_power * active_bonus) / (1.0 + 0.04 * dist(ram_pos, (cx, cy)))
            key = (round(score, 6), count, -round(dist(ram_pos, (cx, cy)), 6), -idx)
            if best is None or key > best[0]:
                best = (key, (cx, cy), total_power, count, any(e[2] for e in members))
        if best is None:
            return None
        return best[1], best[2], best[3], best[4]

    def _safe_point(
        self,
        nav: Grid,
        desired: tuple[float, float],
        fallback: tuple[float, float],
    ) -> tuple[float, float]:
        x = max(0.5, min(nav.width - 0.5, desired[0]))
        y = max(0.5, min(nav.height - 0.5, desired[1]))
        cand = (round(x, 3), round(y, 3))
        if nav.allows(cand, "land"):
            return cand
        nearby = nav.around(cand, 3.5, "land")
        if nearby:
            return min(nearby, key=lambda p: (round(dist(p, cand), 6), round(dist(p, fallback), 6)))
        return fallback

    def _point_to_segment_dist(
        self,
        p: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> float:
        vx, vy = b[0] - a[0], b[1] - a[1]
        seg2 = vx * vx + vy * vy
        if seg2 <= 1e-9:
            return dist(p, a)
        t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / seg2))
        return hypot(p[0] - (a[0] + t * vx), p[1] - (a[1] + t * vy))

    def _flank_point_for_building(
        self,
        nav: Grid,
        ram,
        ram_spec,
        building,
        b_spec,
        mobile_positions: list[tuple[float, float]],
    ) -> tuple[float, float] | None:
        """Find a passable flank point around a building away from unit congestion."""
        reach = b_spec.footprint / 2.0 + ram_spec.radius + ram_spec.reach + 0.65
        spots = nav.around(building.pos, reach + 0.8, "land")
        if not spots:
            return None
        best = None
        for p in spots:
            if dist(p, ram.pos) < 1.0:
                continue
            edge_d = _edge_distance(p, ram_spec, building.pos, b_spec)
            if edge_d > ram_spec.reach + 0.9:
                continue
            clearance = min((dist(p, m) for m in mobile_positions), default=10.0)
            if clearance < 0.85:
                continue
            r_len, _ = self._route_len(nav, ram.pos, p, 0.3)
            if r_len is None:
                continue
            # Prefer unobstructed spots with short route and good separation from crowd.
            score = r_len - min(clearance, 2.5) * 1.5
            key = (round(score, 6), round(r_len, 6), round(p[1], 4))
            if best is None or key < best[0]:
                best = (key, p)
        return best[1] if best is not None else None

    def _update_ram_state(
        self,
        view: View,
        ram,
        ram_spec,
        visible_by_id: dict[int, object],
        types: dict,
    ) -> tuple[_RamState, float, set[int], int]:
        key = (view.owner, ram.id)
        st = self._states.get(key)
        if st is None:
            st = _RamState(last_hp=ram.hp, checkpoint=ram.pos, stall_since=view.tick)
            self._states[key] = st
        hp_lost = max(0.0, (st.last_hp - ram.hp)) if st.last_hp is not None else 0.0
        st.last_hp = ram.hp
        st.avoid_until = {tid: until for tid, until in st.avoid_until.items() if until > view.tick}
        if st.flank_until <= view.tick or (
            st.flank_point is not None and dist(ram.pos, st.flank_point) <= 0.75
        ):
            st.flank_target = 0
            st.flank_point = None
            st.flank_until = 0

        stalled_target = 0
        tracked = st.locked_target or (ram.order.target if ram.order.verb == "attack" else 0)
        contact = visible_by_id.get(tracked)
        if contact is None or contact.owner in view.allies:
            st.locked_target = 0
            st.checkpoint = ram.pos
            st.stall_since = view.tick
        else:
            c_spec = types[contact.kind]
            gap = _edge_distance(ram.pos, ram_spec, contact.pos, c_spec)
            attacking_it = ram.order.verb == "attack" and ram.order.target == contact.id
            if (
                not attacking_it
                or gap <= ram_spec.reach + 0.08
                or st.checkpoint is None
                or dist(ram.pos, st.checkpoint) > 0.15
            ):
                st.checkpoint = ram.pos
                st.stall_since = view.tick
            elif view.tick - st.stall_since >= round(self.config.stall_s * view.hz):
                stalled_target = contact.id
                st.avoid_until[contact.id] = view.tick + round(self.config.avoid_ttl_s * view.hz)
                st.locked_target = 0
                st.checkpoint = ram.pos
                st.stall_since = view.tick
        return st, hp_lost, set(st.avoid_until), stalled_target

    def _base_tier_cost(self, kind: str, roles: dict[str, frozenset[str]]) -> float:
        if kind in roles["military_producers"]:
            return 0.0
        if kind in roles["command_bases"]:
            return 3.0
        if kind in roles["fortifications"]:
            return 5.0
        if kind in roles["econ_hubs"]:
            return 9.0
        if kind in roles["walls"]:
            return 18.0
        return 14.0

    def _home_anchor(self, view: View, types: dict, roles: dict[str, frozenset[str]], fallback):
        bases = [u for u in view.own if u.kind in roles["command_bases"] and u.finished]
        if bases:
            return min(bases, key=lambda u: (round(dist(u.pos, fallback), 6), u.id)).pos
        buildings = [u for u in view.own if types[u.kind].footprint and u.finished]
        if buildings:
            return min(buildings, key=lambda u: (round(dist(u.pos, fallback), 6), u.id)).pos
        return fallback

    def _decide_ram(
        self,
        view: View,
        ram,
        ram_spec,
        incoming: list[Order],
        types: dict,
        supplies: dict,
        roles: dict[str, frozenset[str]],
        nav: Grid,
        breach: Grid,
        wall_tiles: dict[tuple[int, int], object],
        visible_enemies: list,
        visible_by_id: dict[int, object],
        escorts: list[tuple],
        co_rams: list,
    ) -> tuple[Order, str]:
        cfg = self.config
        st, hp_lost, avoid, stalled_target = self._update_ram_state(
            view, ram, ram_spec, visible_by_id, types
        )
        home = self._home_anchor(view, types, roles, ram.pos)

        # Collect mobile unit positions (excluding this ram) for congestion flank checks.
        mobile_positions = [
            u.pos for u in view.own if u.id != ram.id and not u.inside and not types[u.kind].footprint
        ] + [
            c.pos for c in view.visible if not types[c.kind].footprint
        ]

        # Classify visible enemy threats and visible+remembered fixed defenses.
        # Structures do not move, so remembered defenses remain active fire hazards
        # beyond the ram's 7-tile sight radius (e.g. TC/castle reach > ram sight).
        mobile_threats = []
        close_workers = []
        fixed_defenses = []
        for e in visible_enemies:
            e_spec = types[e.kind]
            if e_spec.footprint:
                if e.finished and e_spec.attack > 0 and e_spec.reach >= 1.0:
                    fixed_defenses.append((e, e_spec, _anti_ram_dps(e_spec, ram_spec)))
            elif e_spec.medium == "land" and e_spec.attack > 0:
                dps = _anti_ram_dps(e_spec, ram_spec)
                if e_spec.gathers:
                    if dist(ram.pos, e.pos) <= cfg.worker_swarm_radius:
                        close_workers.append((e, e_spec, dps))
                elif dps >= cfg.min_anti_ram_dps:
                    mobile_threats.append((e, e_spec, dps))
        for m in view.memory:
            if m.owner in view.allies or not m.finished:
                continue
            m_spec = types.get(m.kind)
            if m_spec and m_spec.footprint and m_spec.attack > 0 and m_spec.reach >= 1.0:
                fixed_defenses.append((m, m_spec, _anti_ram_dps(m_spec, ram_spec)))
        if len(close_workers) >= 2 or (close_workers and hp_lost > 0):
            mobile_threats.extend(close_workers)

        local_escorts = [e for e in escorts if dist(ram.pos, e[0]) <= cfg.escort_radius]
        local_escort_power = sum(e[1] for e in local_escorts)
        local_escort_count = len(local_escorts)

        near_threats = [t for t in mobile_threats if dist(ram.pos, t[0].pos) <= cfg.threat_radius]
        near_threat_dps = sum(t[2] for t in near_threats)

        def can_finish_now(building) -> bool:
            b_spec = types[building.kind]
            if _edge_distance(ram.pos, ram_spec, building.pos, b_spec) > ram_spec.reach + 0.08:
                return False
            per_hit = _spec_damage(ram_spec, b_spec)
            hits_left = ceil(building.hp / per_hit)
            if hits_left > 2:
                return False
            ttk = max(0.0, (hits_left - 1) * ram_spec.reload)
            total_dps = near_threat_dps + sum(
                dps
                for d, ds, dps in fixed_defenses
                if _edge_distance(ram.pos, ram_spec, d.pos, ds) <= ds.reach + 0.5
            )
            return ram.hp > total_dps * (ttk + 1.0)

        def retreat_order(reason: str) -> tuple[Order, str]:
            st.locked_target = 0
            cluster = self._best_escort_cluster(ram.pos, escorts)
            if cluster is not None:
                c_pos, c_power, _, _ = cluster
                if c_power >= near_threat_dps * cfg.escort_ratio and dist(ram.pos, c_pos) > 2.0:
                    # Regroup toward the friendly escort cluster.
                    goal = self._safe_point(nav, c_pos, ram.pos)
                    if dist(ram.pos, goal) > 0.6:
                        return Order(ram.id, "move", point=goal), f"{reason}_to_escort"
            # Otherwise step away from threats toward home anchor.
            if near_threats:
                tx = sum(t[0].pos[0] for t in near_threats) / len(near_threats)
                ty = sum(t[0].pos[1] for t in near_threats) / len(near_threats)
                dx, dy = ram.pos[0] - tx, ram.pos[1] - ty
                norm = hypot(dx, dy)
                if norm > 1e-6:
                    away = (ram.pos[0] + dx / norm * cfg.retreat_step, ram.pos[1] + dy / norm * cfg.retreat_step)
                else:
                    away = home
                # Blend slightly toward home when home is not behind the threat.
                if dist(home, (tx, ty)) > dist(ram.pos, (tx, ty)):
                    hx, hy = home[0] - ram.pos[0], home[1] - ram.pos[1]
                    hnorm = hypot(hx, hy)
                    if hnorm > 1e-6:
                        step = min(cfg.retreat_step, hnorm)
                        away = (ram.pos[0] + hx / hnorm * step, ram.pos[1] + hy / hnorm * step)
                goal = self._safe_point(nav, away, ram.pos)
                if dist(ram.pos, goal) > 0.6:
                    return Order(ram.id, "move", point=goal), reason
            elif dist(ram.pos, home) > 2.5:
                dx, dy = home[0] - ram.pos[0], home[1] - ram.pos[1]
                norm = hypot(dx, dy)
                step = min(cfg.retreat_step, norm)
                goal = self._safe_point(nav, (ram.pos[0] + dx / norm * step, ram.pos[1] + dy / norm * step), ram.pos)
                if dist(ram.pos, goal) > 0.6:
                    return Order(ram.id, "move", point=goal), reason
            return Order(ram.id, "guard"), f"{reason}_hold"

        # 1. Immediate high-risk unescorted defense check.
        unescorted_danger = near_threat_dps > 0 and (
            local_escort_count == 0 or local_escort_power < near_threat_dps * cfg.escort_ratio
        )
        if unescorted_danger:
            current = visible_by_id.get(ram.order.target) if ram.order.verb == "attack" else None
            if not (current and current.owner not in view.allies and types[current.kind].footprint and can_finish_now(current)):
                return retreat_order("retreat_unescorted")

        # 1b. Continue an active flank-step around unit congestion before re-engaging.
        if st.flank_point is not None and st.flank_target in visible_by_id:
            if dist(ram.pos, st.flank_point) > 0.75:
                return Order(ram.id, "move", point=st.flank_point), "flank_congestion"
            st.flank_point = None
            st.flank_target = 0

        # 2. Score reachable enemy buildings and breakable walls blocking high-value structures.
        candidates = []
        skipped_risky = False
        enemy_buildings = [
            e
            for e in visible_enemies
            if types[e.kind].footprint > 0 and e.id not in avoid
        ]

        for b in enemy_buildings:
            b_spec = types[b.kind]
            stop = ram_spec.reach + ram_spec.radius + b_spec.footprint / 2.0
            edge_d = _edge_distance(ram.pos, ram_spec, b.pos, b_spec)
            if edge_d <= ram_spec.reach + 0.08:
                path_len = 0.0
                target_contact = b
                is_breach = False
            else:
                path_len, _ = self._route_len(nav, ram.pos, b.pos, stop)
                target_contact = b
                is_breach = False
                if path_len is None:
                    # Only try wall breach for non-wall objectives.
                    if b.kind in roles["walls"]:
                        continue
                    found = self._find_breach_wall(
                        nav, breach, wall_tiles, ram, ram_spec, b.pos, stop, types, avoid
                    )
                    if found is None:
                        continue
                    target_contact, path_len = found
                    is_breach = True

            # Site-level escort vs melee threat check (includes escorts screening the corridor).
            site_threats = sum(
                dps
                for t, _, dps in mobile_threats
                if dist(t.pos, target_contact.pos) <= cfg.site_threat_radius
            )
            d_ram_target = dist(ram.pos, target_contact.pos)
            site_escorts = [
                e
                for e in escorts
                if min(dist(e[0], ram.pos), dist(e[0], target_contact.pos)) <= cfg.escort_radius + 1.5
                or (
                    dist(e[0], target_contact.pos) < d_ram_target
                    and self._point_to_segment_dist(e[0], ram.pos, target_contact.pos) <= 6.0
                )
            ]
            site_escort_power = sum(e[1] for e in site_escorts)
            if site_threats > 0 and (not site_escorts or site_escort_power < site_threats * cfg.escort_ratio):
                if not can_finish_now(target_contact):
                    skipped_risky = True
                    continue

            # Fixed-defense fire survivability check for solo/unescorted rams.
            t_spec = types[target_contact.kind]
            dmg_hit = _spec_damage(ram_spec, t_spec)
            hits_needed = ceil(target_contact.hp / dmg_hit)
            co_count = max(1, sum(1 for other in co_rams if dist(other.pos, target_contact.pos) <= 9.0))
            ttk_s = (max(0, hits_needed - 1) * ram_spec.reload + path_len / ram_spec.speed) / co_count
            fire_dps = sum(
                dps
                for d, ds, dps in fixed_defenses
                if _edge_distance(target_contact.pos, t_spec, d.pos, ds) <= ds.reach + ram_spec.reach + 1.0
            )
            survive_s = ram.hp / fire_dps if fire_dps > 0 else float("inf")
            if (
                fire_dps >= 1.5
                and not site_escorts
                and co_count == 1
                and hits_needed > 3
                and survive_s < ttk_s * 0.9
            ):
                skipped_risky = True
                continue
            if hp_lost >= cfg.unexpected_damage_hp and not site_escorts and fire_dps > 0 and survive_s < ttk_s:
                skipped_risky = True
                continue

            tier_cost = self._base_tier_cost(b.kind, roles)
            if is_breach:
                tier_cost += cfg.breach_penalty
            damage_bonus = 4.0 * (1.0 - max(0.0, min(1.0, b.hp / b_spec.hp)))
            if not b.finished:
                damage_bonus += 1.5
            sticky = 0.0
            if target_contact.id == st.locked_target or (
                ram.order.verb == "attack" and ram.order.target == target_contact.id
            ):
                sticky = cfg.sticky_bonus
                if _edge_distance(ram.pos, ram_spec, target_contact.pos, t_spec) <= ram_spec.reach + 0.08:
                    sticky += cfg.in_reach_bonus
            score = tier_cost + path_len - damage_bonus - sticky
            reason = f"breach_wall_for_{b.kind}" if is_breach else f"attack_{b.kind}"
            candidates.append((round(score, 6), round(path_len, 6), target_contact.id, target_contact, reason))

        if candidates:
            candidates.sort(key=lambda row: (row[0], row[1], row[2]))
            _, _, _, chosen, reason = candidates[0]
            st.locked_target = chosen.id
            return Order(ram.id, "attack", chosen.id), reason

        # 2b. If stalled behind friendly/unit congestion with no alternative target, flank around it.
        if stalled_target and stalled_target in visible_by_id:
            stalled_contact = visible_by_id[stalled_target]
            s_spec = types[stalled_contact.kind]
            if s_spec.footprint > 0:
                crowd = any(dist(ram.pos, m) <= 2.2 for m in mobile_positions)
                if crowd:
                    flank = self._flank_point_for_building(
                        nav, ram, ram_spec, stalled_contact, s_spec, mobile_positions
                    )
                    if flank is not None:
                        st.avoid_until.pop(stalled_target, None)
                        st.flank_target = stalled_target
                        st.flank_point = flank
                        st.flank_until = view.tick + round(8.0 * view.hz)
                        return Order(ram.id, "move", point=flank), "flank_congestion"

        # 3. No safe visible building target: check unexpected fire while unescorted.
        if hp_lost >= cfg.unexpected_damage_hp and local_escort_count == 0:
            return retreat_order("retreat_under_fire")

        # 4. Follow up behind a coherent friendly/allied escort cluster.
        cluster = self._best_escort_cluster(ram.pos, escorts)
        mem_buildings = [
            c
            for c in view.memory
            if c.owner not in view.allies and types[c.kind].footprint > 0 and c.id not in avoid
        ]
        incoming_assault = next(
            (o.point for o in incoming if o.verb == "assault" and o.point is not None),
            None,
        )
        if cluster is not None:
            c_pos, c_power, _, c_active = cluster
            if dist(ram.pos, c_pos) > cfg.follow_gap:
                # Stage slightly behind the escort cluster relative to ram's approach.
                dx, dy = ram.pos[0] - c_pos[0], ram.pos[1] - c_pos[1]
                norm = hypot(dx, dy)
                if norm > 1e-6:
                    offset = min(cfg.staging_offset, max(0.0, norm - 0.5))
                    desired = (c_pos[0] + dx / norm * offset, c_pos[1] + dy / norm * offset)
                else:
                    desired = c_pos
                staging = self._safe_point(nav, desired, ram.pos)
                route_len, _ = self._route_len(nav, ram.pos, staging, 0.5)
                if route_len is not None:
                    st.locked_target = 0
                    return Order(ram.id, "move", point=staging), "follow_escort"

            # Already near the escort cluster: check if a wall blocks advance to memory/assault goal.
            advance_goal = None
            if mem_buildings:
                best_mem = min(
                    mem_buildings,
                    key=lambda c: (self._base_tier_cost(c.kind, roles), round(dist(ram.pos, c.pos), 6), c.id),
                )
                advance_goal = best_mem.pos
            elif incoming_assault is not None and c_active:
                advance_goal = incoming_assault

            if advance_goal is not None and c_power >= near_threat_dps * cfg.escort_ratio:
                found = self._find_breach_wall(
                    nav, breach, wall_tiles, ram, ram_spec, advance_goal, 1.5, types, avoid
                )
                if found is not None:
                    wall, _ = found
                    st.locked_target = wall.id
                    return Order(ram.id, "attack", wall.id), "breach_for_advance"
                if dist(ram.pos, advance_goal) > 2.5:
                    # Step smoothly along the escort front toward advance_goal without overshooting escorts.
                    dx, dy = advance_goal[0] - c_pos[0], advance_goal[1] - c_pos[1]
                    norm = hypot(dx, dy)
                    step = min(norm, 2.5 if c_active else 0.0)
                    desired = (
                        (c_pos[0] + dx / norm * step, c_pos[1] + dy / norm * step)
                        if norm > 1e-6 and step > 0
                        else advance_goal
                    )
                    goal_pt = self._safe_point(nav, desired, ram.pos)
                    if dist(ram.pos, goal_pt) > 1.2:
                        route_len, _ = self._route_len(nav, ram.pos, goal_pt, 0.8)
                        if route_len is not None:
                            st.locked_target = 0
                            return Order(ram.id, "move", point=goal_pt), "advance_with_escort"

            st.locked_target = 0
            return Order(ram.id, "guard"), "hold_with_escort"

        # 5. No escorts available: step back if exposed to fixed fire (visible or remembered), else wait.
        in_fire = [
            (d, ds)
            for d, ds, dps in fixed_defenses
            if dps >= 1.5 and _edge_distance(ram.pos, ram_spec, d.pos, ds) <= ds.reach + 1.2
        ]
        if in_fire:
            st.locked_target = 0
            tx = sum(d.pos[0] for d, _ in in_fire) / len(in_fire)
            ty = sum(d.pos[1] for d, _ in in_fire) / len(in_fire)
            dx, dy = ram.pos[0] - tx, ram.pos[1] - ty
            norm = hypot(dx, dy)
            if norm > 1e-6:
                away = (ram.pos[0] + dx / norm * cfg.retreat_step, ram.pos[1] + dy / norm * cfg.retreat_step)
            else:
                away = home
            goal = self._safe_point(nav, away, ram.pos)
            if dist(ram.pos, goal) > 0.6:
                return Order(ram.id, "move", point=goal), "retreat_from_fire"
        if skipped_risky:
            st.locked_target = 0
            return Order(ram.id, "guard"), "wait_for_escort"

        st.locked_target = 0
        return Order(ram.id, "guard"), "standby_no_target"

    def apply(self, view: View, orders: Iterable[Order]) -> tuple[Order, ...]:
        """Return a new order sequence with fielded melee-ram combat/move/standby orders refined."""
        incoming_tuple = tuple(orders)
        types, supplies, roles = self._resolve_profile(view)

        # Clean up dead/missing rams for this seat.
        live_own_ids = {u.id for u in view.own}
        for key in tuple(self._states):
            if key[0] == view.owner and key[1] not in live_own_ids:
                del self._states[key]

        incoming_by_actor: dict[int, list[Order]] = {}
        for order in incoming_tuple:
            if not isinstance(order, Order):
                raise TypeError("orders must contain sim.Order instances")
            incoming_by_actor.setdefault(order.actor, []).append(order)

        # Identify fielded rams eligible for takeover.
        managed_rams = []
        for u in view.own:
            if u.inside or not u.finished:
                continue
            spec = types.get(u.kind)
            if spec is None or not _is_melee_ram(spec):
                continue
            actor_orders = incoming_by_actor.get(u.id, ())
            if actor_orders:
                if any(o.verb not in MANAGED_VERBS for o in actor_orders):
                    continue
            elif u.order.verb not in MANAGED_VERBS:
                continue
            managed_rams.append((u, spec))

        if not managed_rams:
            return incoming_tuple

        managed_ids = {u.id for u, _ in managed_rams}
        nav, breach, wall_tiles = self._build_grids(view, types, supplies, roles["walls"])

        visible_enemies = [c for c in view.visible if c.owner not in view.allies]
        visible_by_id = {c.id: c for c in view.visible}

        # Collect own + visible allied land combat escorts.
        escorts = []
        for u in view.own:
            if u.inside or not u.finished or u.id in managed_ids:
                continue
            spec = types.get(u.kind)
            if spec and _is_land_escort(spec):
                active = u.order.verb in ("attack", "assault", "move")
                escorts.append((u.pos, _escort_power(spec, u.hp), active))
        for c in view.visible:
            if c.owner not in view.allies or not c.finished:
                continue
            spec = types.get(c.kind)
            if spec and _is_land_escort(spec):
                escorts.append((c.pos, _escort_power(spec, c.hp), True))

        co_rams = [u for u, _ in managed_rams]
        ram_decisions: dict[int, Order | None] = {}
        for ram, ram_spec in sorted(managed_rams, key=lambda pair: pair[0].id):
            desired, reason = self._decide_ram(
                view,
                ram,
                ram_spec,
                incoming_by_actor.get(ram.id, []),
                types,
                supplies,
                roles,
                nav,
                breach,
                wall_tiles,
                visible_enemies,
                visible_by_id,
                escorts,
                co_rams,
            )
            self._states[view.owner, ram.id].last_reason = reason
            self.last_reasons[ram.id] = reason
            # Suppress redundant identical orders or micro-jittered move updates.
            if desired == ram.order:
                ram_decisions[ram.id] = None
            elif (
                desired.verb == "move"
                and ram.order.verb == "move"
                and ram.order.point is not None
                and desired.point is not None
                and dist(desired.point, ram.order.point) <= self.config.move_hysteresis
            ):
                ram_decisions[ram.id] = None
            elif (
                desired.verb == "guard"
                and ram.order.verb in ("guard", "idle")
                and not incoming_by_actor.get(ram.id)
            ):
                ram_decisions[ram.id] = None
            else:
                ram_decisions[ram.id] = desired

        # Preserve every non-managed order verbatim; emit at most one order per managed ram.
        result: list[Order] = []
        emitted_rams: set[int] = set()
        for order in incoming_tuple:
            if order.actor not in managed_ids:
                result.append(order)
                continue
            if order.actor in emitted_rams:
                continue
            emitted_rams.add(order.actor)
            replacement = ram_decisions.get(order.actor)
            if replacement is not None:
                result.append(replacement)

        for ram, _ in sorted(managed_rams, key=lambda pair: pair[0].id):
            if ram.id not in emitted_rams:
                replacement = ram_decisions.get(ram.id)
                if replacement is not None:
                    result.append(replacement)
        return tuple(result)


class SiegeController:
    """Plain sim.run callback composing a base controller (e.g. Governor) with SiegeOrderModifier."""

    def __init__(self, base: Callable[[View], Iterable[Order]], modifier: SiegeOrderModifier) -> None:
        self.base = base
        self.modifier = modifier
        if hasattr(base, "name"):
            self.name = base.name

    def __call__(self, view: View) -> tuple[Order, ...]:
        return self.modifier.apply(view, self.base(view))


def wrap_governor(
    governor: Governor,
    *,
    config: SiegeConfig | None = None,
) -> SiegeController:
    """Wrap an existing Governor using only its public Rules and public terrain."""
    modifier = SiegeOrderModifier(governor.rules, governor.grid.rows, config=config)
    return SiegeController(governor, modifier)


# ---------------------------------------------------------------------------
# Replayable offline contrast suite built on native sim.run
# ---------------------------------------------------------------------------


def _standard_rules() -> Rules:
    from pathlib import Path

    return Rules.load(Path(__file__).resolve().parents[1] / "sim" / "standard.json")


def _mirror_point(point: tuple[float, float], width: int, mirrored: bool) -> tuple[float, float]:
    return (width - point[0], point[1]) if mirrored else point


def _mirror_rows(rows: Sequence[str], mirrored: bool) -> tuple[str, ...]:
    return tuple(row[::-1] for row in rows) if mirrored else tuple(rows)


def _static_defender(patrol: dict[int, tuple[float, float]] | None = None):
    patrol = patrol or {}

    def decide(view: View):
        out = []
        for u in view.own:
            dest = patrol.get(u.id)
            if dest is not None and u.order.verb == "idle" and dist(u.pos, dest) > 0.35:
                out.append(Order(u.id, "move", point=dest))
        return out

    return decide


def _defender_with_attackers(attacker_ids: set[int], patrol: dict[int, tuple[float, float]] | None = None):
    patrol = patrol or {}

    def decide(view: View):
        enemies = [c for c in view.visible if c.owner not in view.allies]
        out = []
        for u in view.own:
            if u.id in attacker_ids and enemies:
                target = min(enemies, key=lambda c: (round(dist(u.pos, c.pos), 6), c.id))
                desired = Order(u.id, "attack", target.id)
                if u.order != desired:
                    out.append(desired)
            elif u.id in patrol and u.order.verb == "idle" and dist(u.pos, patrol[u.id]) > 0.35:
                out.append(Order(u.id, "move", point=patrol[u.id]))
        return out

    return decide


def _escort_pusher(goal: tuple[float, float]):
    def decide(view: View):
        enemies = [c for c in view.visible if c.owner not in view.allies]
        out = []
        for u in view.own:
            if enemies:
                target = min(
                    enemies,
                    key=lambda c: (c.kind in ("wall", "gate", "house", "market"), round(dist(u.pos, c.pos), 6), c.id),
                )
                desired = Order(u.id, "attack", target.id)
            elif dist(u.pos, goal) > 1.5:
                desired = Order(u.id, "assault", point=goal)
            else:
                desired = Order(u.id, "guard")
            if u.order != desired:
                out.append(desired)
        return out

    return decide


def _measure_run(
    world: World,
    controllers: dict[int, Callable],
    *,
    subject_slot: int,
    ram_ids: tuple[int, ...],
    interval: float = 0.5,
) -> dict:
    """Run via native sim.run and collect referee metrics without touching controllers."""
    start_checksum = world.checksum()
    init_hp = {rid: float(world.units[rid].hp) for rid in ram_ids if rid in world.units}
    last_pos = {rid: world.units[rid].pos for rid in ram_ids if rid in world.units}
    distance_traveled = 0.0
    wait_s = 0.0
    last_tick = world.tick

    # Pre-snapshot building kinds by referee ID so destroyed targets keep their class.
    unit_kinds = {uid: u.kind for uid, u in world.units.items()}
    unit_owners = {uid: u.owner for uid, u in world.units.items()}
    rules = world.rules
    mil_producers = frozenset(
        site
        for spec in rules.types.values()
        if spec.medium == "land" and not spec.footprint and spec.speed > 0 and spec.attack > 0 and not spec.gathers
        for site in (spec.producer, *spec.producers)
        if site
    )

    def sample(w: World) -> None:
        nonlocal distance_traveled, wait_s, last_tick
        for uid, u in w.units.items():
            unit_kinds.setdefault(uid, u.kind)
            unit_owners.setdefault(uid, u.owner)
        dt = (w.tick - last_tick) / w.hz
        last_tick = w.tick
        if dt <= 0:
            return
        for rid in ram_ids:
            u = w.units.get(rid)
            if u is None:
                continue
            prev = last_pos.get(rid, u.pos)
            step_d = dist(prev, u.pos)
            distance_traveled += step_d
            last_pos[rid] = u.pos
            if u.order.verb in ("guard", "idle"):
                wait_s += dt

    report = run_sim(world, controllers, interval=interval, sample=sample)

    ram_set = set(ram_ids)
    total_damage = 0.0
    building_damage = 0.0
    military_damage = 0.0
    tc_damage = 0.0
    market_damage = 0.0
    wall_damage = 0.0
    mobile_damage = 0.0
    rejected_ram = 0
    conflicts = 0
    blocked_ram = 0

    for ev in world.events:
        kind = ev["event"]
        actor = ev["actor"]
        if kind == "damage" and actor in ram_set and ev["damage"] > 0:
            dmg = float(ev["damage"])
            total_damage += dmg
            target_kind = unit_kinds.get(ev["target"], "")
            t_spec = rules.types.get(target_kind)
            if t_spec and t_spec.footprint:
                building_damage += dmg
                if target_kind in mil_producers:
                    military_damage += dmg
                if target_kind == "town_center":
                    tc_damage += dmg
                if target_kind == "market":
                    market_damage += dmg
                if target_kind in ("wall", "gate"):
                    wall_damage += dmg
            else:
                mobile_damage += dmg
        elif kind == "rejected" and ev.get("owner") == subject_slot:
            if ev.get("reason") == "conflict":
                conflicts += 1
            if actor in ram_set:
                rejected_ram += 1
        elif kind == "blocked" and actor in ram_set:
            blocked_ram += 1

    final_hp = sum(float(world.units[rid].hp) for rid in ram_ids if rid in world.units)
    hp_lost = sum(init_hp.values()) - final_hp
    survived = sum(1 for rid in ram_ids if rid in world.units)
    ram_cost = sum(rules.types["ram"].cost)
    loss_value = round(ram_cost * (len(ram_ids) - survived), 2)

    return {
        "start_checksum": start_checksum,
        "end_checksum": world.checksum(),
        "status": report["status"],
        "time_s": round(world.time, 3),
        "ram_count": len(ram_ids),
        "ram_survived": survived,
        "ram_distance": round(distance_traveled, 3),
        "ram_wait_s": round(wait_s, 3),
        "effective_damage": round(total_damage, 2),
        "building_damage": round(building_damage, 2),
        "military_damage": round(military_damage, 2),
        "tc_damage": round(tc_damage, 2),
        "market_damage": round(market_damage, 2),
        "wall_damage": round(wall_damage, 2),
        "mobile_damage": round(mobile_damage, 2),
        "ram_hp_lost": round(hp_lost, 2),
        "ram_loss_value": loss_value,
        "blocked_events": blocked_ram,
        "rejected_ram_orders": rejected_ram,
        "conflicts": conflicts,
    }


def _make_governor(
    terrain: Sequence[str],
    rules: Rules,
    home: tuple[float, float],
    opponents: Sequence[tuple[float, float]],
    *,
    plan: str = "rush",
    facing: int = 1,
    wave: int = 1,
) -> Governor:
    book = load_openings()
    book["plans"][plan]["wave"] = wave
    return Governor(terrain, rules, book, plan, home, opponents, cap=100, facing=facing)


def run_contrast_case(
    name: str,
    *,
    seed: int = 17,
    mirrored: bool = False,
    slots: tuple[int, ...] | None = None,
) -> dict:
    """Run one paired baseline-vs-modified contrast from the exact same snapshot via sim.run."""
    hz = 4
    interval = 0.5
    facing = -1 if mirrored else 1

    if name == "no_enemy":
        s1, s2 = slots or (2, 7)
        w_sz, h_sz = 36, 20
        grid = Grid.plain(w_sz, h_sz)
        rules = Rules.load()
        pt = lambda x, y: _mirror_point((x, y), w_sz, mirrored)
        world = World(
            grid,
            [Slot(s1, team=1, age=3, facing=facing), Slot(s2, team=2, age=3, facing=-facing)],
            seed=seed,
            rules=rules,
            hz=hz,
            limit_s=24.0,
        )
        world.spawn(s1, "town_center", pt(6, 10))
        ram = world.spawn(s1, "ram", pt(11.5, 10.5))
        world.spawn(s2, "town_center", pt(31, 10))
        gov = _make_governor(grid.rows, rules, pt(6, 10), [pt(31, 10)], facing=facing, wave=1)
        def_ctrl = _static_defender()
        other_ctrls = {s2: def_ctrl}
        ram_ids = (ram,)
        subject = s1

    elif name == "decoy_mobile":
        s1, s2 = slots or (2, 7)
        w_sz, h_sz = 42, 22
        grid = Grid.plain(w_sz, h_sz)
        rules = Rules.load()
        pt = lambda x, y: _mirror_point((x, y), w_sz, mirrored)
        world = World(
            grid,
            [Slot(s1, team=1, age=3, facing=facing), Slot(s2, team=2, age=3, facing=-facing)],
            seed=seed,
            rules=rules,
            hz=hz,
            limit_s=36.0,
        )
        world.spawn(s1, "town_center", pt(6, 11))
        ram = world.spawn(s1, "ram", pt(14.5, 11.5))
        bait = world.spawn(s2, "villager", pt(18.5, 11.5))
        guard = world.spawn(s2, "knight", pt(27.5, 11.5))
        world.spawn(s2, "town_center", pt(32, 11), garrison=6)
        gov = _make_governor(grid.rows, rules, pt(6, 11), [pt(32, 11)], facing=facing, wave=1)
        other_ctrls = {s2: _defender_with_attackers({guard}, {bait: pt(30.0, 11.5)})}
        ram_ids = (ram,)
        subject = s1

    elif name == "market_vs_military":
        s1, s2 = slots or (2, 7)
        w_sz, h_sz = 36, 22
        grid = Grid.plain(w_sz, h_sz)
        rules = _standard_rules()
        pt = lambda x, y: _mirror_point((x, y), w_sz, mirrored)
        world = World(
            grid,
            [Slot(s1, team=1, age=3, facing=facing), Slot(s2, team=2, age=3, facing=-facing)],
            seed=seed,
            rules=rules,
            hz=hz,
            limit_s=45.0,
        )
        world.spawn(s1, "town_center", pt(5, 11))
        ram = world.spawn(s1, "ram", pt(13.5, 11.5))
        world.spawn(s2, "market", pt(17, 13))       # closer non-military producer in standard.json
        world.spawn(s2, "barracks", pt(19.5, 8.5))  # military producer slightly farther
        gov = _make_governor(grid.rows, rules, pt(5, 11), [pt(24, 11)], facing=facing, wave=1)
        other_ctrls = {s2: _static_defender()}
        ram_ids = (ram,)
        subject = s1

    elif name == "wall_breach":
        s1, s2 = slots or (2, 7)
        rows = [
            "########################",
            "###########.############",
            "###########.############",
            "###########.############",
            "........................",
            "........................",
            "........................",
            "###########.############",
            "###########.############",
            "###########.############",
            "########################",
        ]
        # Replace middle column x=11 with open corridor blocked only by enemy walls on y=4..6.
        rows = [
            "###########.############" if y in (1, 2, 3, 7, 8, 9) else row
            for y, row in enumerate(rows)
        ]
        rows = [
            "########################",
            "###########.############",
            "###########.############",
            "###########.############",
            "........................",
            "........................",
            "........................",
            "###########.############",
            "###########.############",
            "###########.############",
            "########################",
        ]
        # Seal rows 1..3 and 7..9 completely at x=11 with '#'.
        rows = [
            "########################" if y in (0, 10)
            else ("###########" + "#" + "############" if y in (1, 2, 3, 7, 8, 9) else "." * 24)
            for y in range(11)
        ]
        rows = list(_mirror_rows(rows, mirrored))
        w_sz = len(rows[0])
        grid = Grid(rows)
        rules = Rules.load()
        pt = lambda x, y: _mirror_point((x, y), w_sz, mirrored)
        world = World(
            grid,
            [Slot(s1, team=1, age=3, facing=facing), Slot(s2, team=2, age=3, facing=-facing)],
            seed=seed,
            rules=rules,
            hz=hz,
            limit_s=65.0,
        )
        ram = world.spawn(s1, "ram", pt(8.5, 5.5))
        for wy in (4.5, 5.5, 6.5):
            world.spawn(s2, "wall", pt(11.5, wy))
        world.spawn(s2, "barracks", pt(15.5, 5.5))
        gov = _make_governor(grid.rows, rules, pt(4.5, 5.5), [pt(15.5, 5.5)], facing=facing, wave=1)
        other_ctrls = {s2: _static_defender()}
        ram_ids = (ram,)
        subject = s1

    elif name == "terrain_blocked":
        s1, s2 = slots or (2, 7)
        rows = [
            "########################" if y in (0, 14)
            else ("." * 13 + "##" + "." * 9)
            for y in range(15)
        ]
        rows = list(_mirror_rows(rows, mirrored))
        w_sz = len(rows[0])
        grid = Grid(rows)
        rules = Rules.load()
        pt = lambda x, y: _mirror_point((x, y), w_sz, mirrored)
        world = World(
            grid,
            [Slot(s1, team=1, age=3, facing=facing), Slot(s2, team=2, age=3, facing=-facing)],
            seed=seed,
            rules=rules,
            hz=hz,
            limit_s=45.0,
        )
        ram = world.spawn(s1, "ram", pt(11.5, 7.5))
        world.spawn(s2, "barracks", pt(17.5, 7.5))  # visible across 2-tile impassable cliff '##'
        world.spawn(s2, "market", pt(8.0, 11.0))    # reachable on ram's side
        gov = _make_governor(grid.rows, rules, pt(5.5, 7.5), [pt(17.5, 7.5)], facing=facing, wave=1)
        other_ctrls = {s2: _static_defender()}
        ram_ids = (ram,)
        subject = s1

    elif name == "unescorted_tc_risk":
        s1, s2 = slots or (2, 7)
        w_sz, h_sz = 40, 22
        grid = Grid.plain(w_sz, h_sz)
        rules = Rules.load()
        pt = lambda x, y: _mirror_point((x, y), w_sz, mirrored)
        world = World(
            grid,
            [Slot(s1, team=1, age=3, facing=facing), Slot(s2, team=2, age=3, facing=-facing)],
            seed=seed,
            rules=rules,
            hz=hz,
            limit_s=60.0,
        )
        world.spawn(s1, "town_center", pt(6, 11))
        ram = world.spawn(s1, "ram", pt(15.5, 11.5))
        # Intact garrisoned enemy TC visible at edge of sight; no escort yet.
        world.spawn(s2, "town_center", pt(22, 11), garrison=10)
        gov = _make_governor(grid.rows, rules, pt(6, 11), [pt(22, 11)], facing=facing, wave=1)
        other_ctrls = {s2: _static_defender()}
        ram_ids = (ram,)
        subject = s1

    elif name == "escort_followup":
        s1, s2 = slots or (2, 7)
        w_sz, h_sz = 48, 24
        grid = Grid.plain(w_sz, h_sz)
        rules = Rules.load()
        pt = lambda x, y: _mirror_point((x, y), w_sz, mirrored)
        world = World(
            grid,
            [Slot(s1, team=1, age=3, facing=facing), Slot(s2, team=2, age=3, facing=-facing)],
            seed=seed,
            rules=rules,
            hz=hz,
            limit_s=60.0,
        )
        world.spawn(s1, "town_center", pt(6, 12))
        ram = world.spawn(s1, "ram", pt(9.5, 12.5))
        # Forward escorts beyond Governor's home radius (>12) so they push ahead on assault,
        # while straggler ram is inside home radius with len(land)=4 < wave=6.
        world.spawn(s1, "knight", pt(20.5, 11.5))
        world.spawn(s1, "knight", pt(20.5, 13.5))
        world.spawn(s1, "crossbowman", pt(19.5, 12.5))
        # Enemy base starts just outside tick-0 vision so baseline holds the straggler ram.
        enemy_guard = world.spawn(s2, "knight", pt(31.5, 12.5))
        world.spawn(s2, "barracks", pt(34.5, 12.5))
        world.spawn(s2, "market", pt(33, 17))
        gov = _make_governor(grid.rows, rules, pt(6, 12), [pt(34.5, 12.5)], facing=facing, wave=6)
        other_ctrls = {s2: _defender_with_attackers({enemy_guard})}
        ram_ids = (ram,)
        subject = s1

    elif name == "asymmetric_2v1":
        s1, s2, s3 = slots or (3, 8, 14)
        w_sz, h_sz = 48, 24
        grid = Grid.plain(w_sz, h_sz)
        rules = _standard_rules()
        pt = lambda x, y: _mirror_point((x, y), w_sz, mirrored)
        world = World(
            grid,
            [
                Slot(s1, team=1, age=3, facing=facing),
                Slot(s2, team=1, age=3, facing=facing),
                Slot(s3, team=2, age=3, facing=-facing),
            ],
            seed=seed,
            rules=rules,
            hz=hz,
            limit_s=65.0,
            systems={"relations": {"locked_teams": True, "shared_vision": True}},
        )
        world.spawn(s1, "town_center", pt(6, 12))
        ram = world.spawn(s1, "ram", pt(10.5, 12.5))
        # Ally (s2) supplies the combat escort and pushes enemy s3.
        world.spawn(s2, "town_center", pt(6, 6))
        world.spawn(s2, "knight", pt(19.5, 11.5))
        world.spawn(s2, "knight", pt(19.5, 13.5))
        world.spawn(s2, "crossbowman", pt(18.5, 12.5))
        # Defender (s3) starts outside tick-0 vision with defender, closer market, barracks, and TC.
        enemy_guard = world.spawn(s3, "knight", pt(29.5, 12.5))
        world.spawn(s3, "market", pt(28, 17))
        world.spawn(s3, "barracks", pt(31.5, 12.5))
        world.spawn(s3, "town_center", pt(38, 12), garrison=4)
        gov = _make_governor(grid.rows, rules, pt(6, 12), [pt(38, 12)], facing=facing, wave=4)
        ally_ctrl = _escort_pusher(pt(31.5, 12.5))
        other_ctrls = {s2: ally_ctrl, s3: _defender_with_attackers({enemy_guard})}
        ram_ids = (ram,)
        subject = s1

    elif name == "ambush_no_escort":
        # Negative control: a 0.5-speed lone ram spotted by a 1.35-speed melee knight with no escort.
        s1, s2 = slots or (2, 7)
        w_sz, h_sz = 40, 22
        grid = Grid.plain(w_sz, h_sz)
        rules = Rules.load()
        pt = lambda x, y: _mirror_point((x, y), w_sz, mirrored)
        world = World(
            grid,
            [Slot(s1, team=1, age=3, facing=facing), Slot(s2, team=2, age=3, facing=-facing)],
            seed=seed,
            rules=rules,
            hz=hz,
            limit_s=45.0,
        )
        world.spawn(s1, "town_center", pt(6, 11))
        ram = world.spawn(s1, "ram", pt(16.5, 11.5))
        world.spawn(s2, "town_center", pt(24, 11), garrison=6)
        defender = world.spawn(s2, "knight", pt(21.5, 11.5))
        gov = _make_governor(grid.rows, rules, pt(6, 11), [pt(24, 11)], facing=facing, wave=1)
        other_ctrls = {s2: _defender_with_attackers({defender})}
        ram_ids = (ram,)
        subject = s1

    elif name == "target_vanished":
        s1, s2 = slots or (2, 7)
        w_sz, h_sz = 40, 22
        grid = Grid.plain(w_sz, h_sz)
        rules = Rules.load()
        pt = lambda x, y: _mirror_point((x, y), w_sz, mirrored)
        world = World(
            grid,
            [Slot(s1, team=1, age=3, facing=facing), Slot(s2, team=2, age=3, facing=-facing)],
            seed=seed,
            rules=rules,
            hz=hz,
            limit_s=40.0,
        )
        world.spawn(s1, "town_center", pt(6, 11))
        ram = world.spawn(s1, "ram", pt(13.5, 11.5))
        # A damaged forward barracks that escorts finish quickly, plus a second barracks.
        world.spawn(s1, "knight", pt(17.5, 10.5))
        world.spawn(s1, "knight", pt(17.5, 12.5))
        world.spawn(s2, "barracks", pt(19.5, 11.5), hp=30)
        world.spawn(s2, "barracks", pt(24.5, 11.5))
        gov = _make_governor(grid.rows, rules, pt(6, 11), [pt(24.5, 11.5)], facing=facing, wave=1)
        other_ctrls = {s2: _static_defender()}
        ram_ids = (ram,)
        subject = s1

    else:
        raise ValueError(f"unknown contrast case: {name}")

    snap = world.snapshot()
    w_base = snap.fork()
    gov_base = _clone_governor(gov)
    base_metrics = _measure_run(
        w_base,
        {subject: gov_base, **other_ctrls},
        subject_slot=subject,
        ram_ids=ram_ids,
        interval=interval,
    )

    w_mod = snap.fork()
    gov_mod = _clone_governor(gov)
    mod_ctrl = wrap_governor(gov_mod)
    mod_metrics = _measure_run(
        w_mod,
        {subject: mod_ctrl, **other_ctrls},
        subject_slot=subject,
        ram_ids=ram_ids,
        interval=interval,
    )

    delta = {
        key: round(mod_metrics[key] - base_metrics[key], 3)
        for key in (
            "ram_distance",
            "ram_wait_s",
            "effective_damage",
            "building_damage",
            "military_damage",
            "wall_damage",
            "tc_damage",
            "market_damage",
            "ram_hp_lost",
            "ram_loss_value",
        )
    }
    return {
        "case": name,
        "seed": seed,
        "mirrored": mirrored,
        "baseline": base_metrics,
        "modified": mod_metrics,
        "delta": delta,
    }


def _clone_governor(gov: Governor) -> Governor:
    from copy import deepcopy

    return deepcopy(gov)


def run_full_match_check(seed: int = 19, seconds: int = 480) -> dict:
    """Verify SiegeOrderModifier integrates cleanly with full sim.match Governor skirmishes."""
    book = load_openings()
    book["economy"]["siege_reserve"] = True
    book["economy"]["siege_site_extra"] = 6
    cfg = Match(
        teams=(1, 2),
        strategies=("rush", "balanced"),
        terrain="open",
        spacing=30,
        limit_s=seconds,
        hz=2,
        interval=2.0,
        ages=(3, 3),
        stock=(800, 1200, 600, 200),
    )
    w0, bots0 = setup_match(cfg, seed=seed, book=book, trace=True)
    snap = w0.snapshot()

    def run_arm(wrap_seat1: bool) -> dict:
        w = snap.fork()
        bots = {slot: _clone_governor(bot) for slot, bot in bots0.items()}
        if wrap_seat1:
            bots[1] = wrap_governor(bots[1])
        last_pos: dict[int, tuple[float, float]] = {}
        ram_dist = 0.0
        ram_wait = 0.0
        last_tick = w.tick
        unit_kinds: dict[int, str] = {}

        def sample(world: World) -> None:
            nonlocal ram_dist, ram_wait, last_tick
            for uid, u in world.units.items():
                unit_kinds.setdefault(uid, u.kind)
            dt = (world.tick - last_tick) / world.hz
            last_tick = world.tick
            if dt <= 0:
                return
            for u in world.units.values():
                if u.owner == 1 and u.kind == "ram" and not u.inside:
                    prev = last_pos.get(u.id, u.pos)
                    ram_dist += dist(prev, u.pos)
                    last_pos[u.id] = u.pos
                    if u.order.verb in ("guard", "idle"):
                        ram_wait += dt

        res = run_sim(w, bots, interval=cfg.interval, sample=sample)
        ram_ids = {uid for uid, kind in unit_kinds.items() if kind == "ram" and (uid >> 32) == 1}
        bldg_dmg = sum(
            float(ev["damage"])
            for ev in w.events
            if ev["event"] == "damage"
            and ev["actor"] in ram_ids
            and ev["damage"] > 0
            and w.rules.types.get(unit_kinds.get(ev["target"], ""), None) is not None
            and w.rules.types[unit_kinds[ev["target"]]].footprint > 0
        )
        conflicts = sum(
            1 for ev in w.events if ev["event"] == "rejected" and ev.get("owner") == 1 and ev.get("reason") == "conflict"
        )
        ram_rejected = sum(
            1 for ev in w.events if ev["event"] == "rejected" and ev.get("owner") == 1 and ev["actor"] in ram_ids
        )
        p1 = res["players"]["1"]
        return {
            "status": res["status"],
            "time_s": round(w.time, 2),
            "rams_produced": p1["produced"].get("ram", 0),
            "rams_alive": p1["alive"].get("ram", 0),
            "rams_lost": p1["lost"].get("ram", 0),
            "ram_distance": round(ram_dist, 3),
            "ram_wait_s": round(ram_wait, 3),
            "ram_building_damage": round(bldg_dmg, 2),
            "conflicts": conflicts,
            "ram_rejected": ram_rejected,
            "villagers_produced": p1["produced"].get("villager", 0),
        }

    base = run_arm(False)
    mod = run_arm(True)
    return {"case": "full_match_integration", "seed": seed, "baseline": base, "modified": mod}


DEFAULT_CASES = (
    "no_enemy",
    "decoy_mobile",
    "market_vs_military",
    "wall_breach",
    "terrain_blocked",
    "unescorted_tc_risk",
    "escort_followup",
    "asymmetric_2v1",
    "target_vanished",
    "ambush_no_escort",
)


def run_suite(*, seed: int = 17, mirrored: bool = False, include_full_match: bool = True) -> dict:
    rows = [run_contrast_case(name, seed=seed, mirrored=mirrored) for name in DEFAULT_CASES]
    payload: dict = {"seed": seed, "mirrored": mirrored, "contrasts": rows}
    if include_full_match:
        payload["full_match"] = run_full_match_check(seed=seed)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline AOE2 Sim siege order modifier contrasts.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--mirrored", action="store_true")
    parser.add_argument("--no-full-match", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = run_suite(seed=args.seed, mirrored=args.mirrored, include_full_match=not args.no_full_match)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    print(
        f"{'case':20} {'dist(b->m)':>15} {'bldg_dmg(b->m)':>18} {'mil_dmg(b->m)':>17} "
        f"{'wait_s(b->m)':>15} {'hp_lost(b->m)':>17} {'surv':>7} {'rej':>3}"
    )
    for row in report["contrasts"]:
        b, m = row["baseline"], row["modified"]
        print(
            f"{row['case']:20} "
            f"{b['ram_distance']:6.1f}->{m['ram_distance']:<6.1f} "
            f"{b['building_damage']:7.0f}->{m['building_damage']:<8.0f} "
            f"{b['military_damage']:7.0f}->{m['military_damage']:<7.0f} "
            f"{b['ram_wait_s']:6.1f}->{m['ram_wait_s']:<6.1f} "
            f"{b['ram_hp_lost']:7.1f}->{m['ram_hp_lost']:<7.1f} "
            f"{b['ram_survived']}/{b['ram_count']}->{m['ram_survived']}/{m['ram_count']} "
            f"{m['rejected_ram_orders']:3d}"
        )
    if "full_match" in report:
        fm = report["full_match"]
        b, m = fm["baseline"], fm["modified"]
        print(
            f"\nfull_match(seed={fm['seed']}): "
            f"base[rams={b['rams_produced']}, lost={b['rams_lost']}, dmg={b['ram_building_damage']}, "
            f"dist={b['ram_distance']}, wait={b['ram_wait_s']}, conflicts={b['conflicts']}] -> "
            f"mod[rams={m['rams_produced']}, lost={m['rams_lost']}, dmg={m['ram_building_damage']}, "
            f"dist={m['ram_distance']}, wait={m['ram_wait_s']}, conflicts={m['conflicts']}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
