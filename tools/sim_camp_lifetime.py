"""Independent post-construction camp lifetime and return-haul diagnostics.

Measures 2nd and subsequent lumber/mining camps in normal matches and public
scenarios without modifying Governor, IslandGovernor, siting policy, or the
simulation engine. Uses actual world events, seat-known routes, read-only
physical reachability, and per-tick (exact) or sampled (provable lower-bound)
worker return tracking.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from copy import copy
from dataclasses import asdict, dataclass, field
import json
from math import dist, floor, hypot
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from sim import Rules
from sim.accounting import summarize as accounting_summarize
from sim.combat import separation
from sim.dropoff import (
    _berth_groups,
    _direct_stop,
    _truncate_at_berth,
    adjacent_berths,
    can_deliver_local,
    path_length,
)
from sim.economy import audit
from sim.map import CARDINAL
from sim.match import Match, openings, setup
from sim.rules import digest, integer, number
from sim.run import report as world_report

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "sim.camp_lifetime.v1"
BATCH_SCHEMA = "sim.camp_lifetime.batch.v1"
CAMP_KINDS = ("lumber_camp", "mining_camp")
CLASSIFICATIONS = ("relocation", "rebuild", "expansion", "indeterminate")
DEFAULT_REBUILD_RADIUS = 8.0
DEFAULT_MIN_POST_WINDOW_S = 30.0
DELIVERY_REACH = 0.85


@dataclass(frozen=True, slots=True)
class _PosProxy:
    id: int
    x: float
    y: float

    @property
    def pos(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass(slots=True)
class _DepotRecord:
    unit_id: int
    owner: int
    kind: str
    pos: tuple[float, float]
    origin: str
    foundation_tick: int | None
    foundation_event_index: int | None
    ready_tick: int
    ready_event_index: int
    removed_tick: int | None = None
    removed_event_index: int | None = None
    removed_reason: str | None = None
    ordinal: int = 0
    deliveries: list[tuple[int, int, str, int, int]] = field(default_factory=list)
    stranded_present_at_ready: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _ActiveTrip:
    worker_id: int
    owner: int
    resource: str
    cargo: int
    start_tick: int
    start_pos: tuple[float, float]
    last_tick: int
    last_pos: tuple[float, float]
    start_route_rev: int
    end_route_rev: int
    initial_planned_depot_id: int | None
    planned_route_distance: float | None
    bypassed_closer_unreachable: bool
    bypassed_depot_ids: tuple[int, ...]
    observed_returning: bool
    distance: float = 0.0
    blocked_events: int = 0
    blocked_ticks: int = 0
    terrain_stranded_ticks: int = 0
    congestion_stall_ticks: int = 0
    stationary_ticks: int = 0
    paused_in_carrier: bool = False
    had_unreachability: bool = False


@dataclass(slots=True)
class _CompletedTrip:
    worker_id: int
    owner: int
    resource: str
    amount: int
    outcome: str
    depot_id: int | None
    depot_kind: str | None
    start_tick: int
    end_tick: int
    duration_s: float
    distance_exact: float | None
    distance_lower_bound: float
    straight_line_lb: float | None
    planned_route_distance: float | None
    observed_returning: bool
    initial_planned_depot_id: int | None
    depot_redirected: bool
    redirect_reason: str | None
    route_revision_changed: bool
    bypassed_closer_unreachable: bool
    illegal_cross_barrier: bool
    was_unblocked_by_new_camp: bool
    blocked_events: int
    blocked_ticks: int
    terrain_stranded_ticks: int
    congestion_stall_ticks: int
    stationary_ticks: int


def _round(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


def _stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "min": None, "mean": None, "median": None, "max": None}
    return {
        "count": len(values),
        "min": round(float(min(values)), 6),
        "mean": round(float(mean(values)), 6),
        "median": round(float(median(values)), 6),
        "max": round(float(max(values)), 6),
    }


def _same_landmass(grid, a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Static land/ford connectivity between two camp positions (read-only)."""
    s = (min(max(floor(a[0]), 0), grid.width - 1), min(max(floor(a[1]), 0), grid.height - 1))
    t = (min(max(floor(b[0]), 0), grid.width - 1), min(max(floor(b[1]), 0), grid.height - 1))
    if s == t:
        return True
    if grid.rows[s[1]][s[0]] not in (".", "=") or grid.rows[t[1]][t[0]] not in (".", "="):
        return False
    seen, queue = {s}, deque((s,))
    while queue:
        cx, cy = queue.popleft()
        for dx, dy in CARDINAL:
            nxt = (cx + dx, cy + dy)
            if nxt == t:
                return True
            if 0 <= nxt[0] < grid.width and 0 <= nxt[1] < grid.height and nxt not in seen and grid.rows[nxt[1]][nxt[0]] in (".", "="):
                seen.add(nxt)
                queue.append(nxt)
    return False


def _access_grid(world, owner: int):
    """Read-only physical passability grid for ``owner`` without mutating world caches."""
    relations = world.systems.relations if world.systems is not None else None
    if relations is None or not relations.gates:
        return world.grid
    grants = {
        uid
        for uid, unit in world.units.items()
        if unit.kind in relations.gates and relations.passable(world, owner, unit)
    }
    if not grants:
        return world.grid
    layer = copy(world.grid)
    layer.walkable = world.grid.walkable | grants
    return layer


def _separation_point(pos: tuple[float, float], spec, depot_pos: tuple[float, float], depot_spec) -> float:
    return separation(
        _PosProxy(0, pos[0], pos[1]),
        _PosProxy(0, depot_pos[0], depot_pos[1]),
        spec,
        depot_spec,
    )


def _depot_berths(grid, depot_pos: tuple[float, float], building, medium: str) -> set[tuple[int, int]]:
    proxy = _PosProxy(0, depot_pos[0], depot_pos[1])
    if building.footprint:
        return adjacent_berths(grid, proxy, building, medium, include_footprint=True)
    dx, dy = floor(depot_pos[0]), floor(depot_pos[1])
    if grid.open(dx, dy, medium):
        return {(dx, dy)}
    return {
        (dx + ox, dy + oy)
        for ox, oy in CARDINAL
        if grid.open(dx + ox, dy + oy, medium)
    }


def _seed_cells(grid, pos: tuple[float, float], medium: str) -> tuple[tuple[int, int], ...]:
    sx, sy = floor(pos[0]), floor(pos[1])
    if grid.open(sx, sy, medium):
        return ((sx, sy),)
    return tuple(
        (sx + dx, sy + dy)
        for dx, dy in CARDINAL
        if grid.open(sx + dx, sy + dy, medium)
    )


def _component_id(
    grid,
    medium: str,
    start: tuple[int, int],
    comp_map: dict[tuple[int, int], int],
    counter: list[int],
) -> int:
    cid = comp_map.get(start)
    if cid is not None:
        return cid
    cid = counter[0]
    counter[0] += 1
    comp_map[start] = cid
    queue = deque((start,))
    while queue:
        cx, cy = queue.popleft()
        for dx, dy in CARDINAL:
            nxt = (cx + dx, cy + dy)
            if nxt not in comp_map and grid.open(nxt[0], nxt[1], medium):
                comp_map[nxt] = cid
                queue.append(nxt)
    return cid


def _physically_reachable_depots(
    world,
    owner: int,
    pos: tuple[float, float],
    spec,
    drops: list,
    comp_cache: dict,
) -> tuple[set[int], set[int]]:
    """Return ``(reachable_ids, immediately_deliverable_ids)`` on read-only physical grid."""
    if not drops:
        return set(), set()
    grid = _access_grid(world, owner)
    medium = spec.medium
    rev = world.grid.revision
    if comp_cache.get("_rev") != rev:
        comp_cache.clear()
        comp_cache["_rev"] = rev
    cache_key = (frozenset(grid.walkable), medium)
    entry = comp_cache.get(cache_key)
    if entry is None:
        entry = ({}, [0])
        comp_cache[cache_key] = entry
    comp_map, counter = entry

    immediate: set[int] = set()
    reachable: set[int] = set()
    seeds = _seed_cells(grid, pos, medium)
    seed_cids = {_component_id(grid, medium, cell, comp_map, counter) for cell in seeds}
    u_proxy = _PosProxy(0, pos[0], pos[1])
    for depot in drops:
        building = world.spec(depot)
        proxy = _PosProxy(depot.id, depot.x, depot.y)
        if separation(u_proxy, proxy, spec, building) <= DELIVERY_REACH and can_deliver_local(
            grid, pos, proxy, building, medium
        ):
            immediate.add(depot.id)
            reachable.add(depot.id)
            continue
        if not seeds:
            continue
        berths = _depot_berths(grid, depot.pos, building, medium)
        if not berths:
            continue
        if any(cell in berths for cell in seeds) or any(comp_map.get(cell) in seed_cids for cell in berths):
            reachable.add(depot.id)
    return reachable, immediate


def _plan_known_dropoff(world, owner: int, pos: tuple[float, float], spec, drops: list) -> tuple[int | None, float | None]:
    """Read-only replica of ``sim.dropoff.select_dropoff`` target and distance on ``w.routes[owner]``."""
    if not drops:
        return None, None
    routes = world.routes[owner]
    physical = _access_grid(world, owner)
    axis = world.players[owner].slot.facing
    facing = axis or 1
    u_proxy = _PosProxy(0, pos[0], pos[1])

    if len(drops) == 1:
        ordered = drops
    elif axis:
        ordered = sorted(
            drops,
            key=lambda v: (
                round(separation(u_proxy, v, spec, world.spec(v)), 9),
                v.x * axis,
                v.y,
                v.id,
            ),
        )
    else:
        ordered = sorted(
            drops,
            key=lambda v: (separation(u_proxy, v, spec, world.spec(v)), v.id),
        )

    for depot in ordered:
        building = world.spec(depot)
        if separation(u_proxy, depot, spec, building) <= DELIVERY_REACH and can_deliver_local(
            physical, pos, depot, building, spec.medium
        ):
            return depot.id, 0.0

    def direct_cost(depot, building):
        if separation(u_proxy, depot, spec, building) <= DELIVERY_REACH:
            return None
        stop = _direct_stop(spec, building)
        d = hypot(pos[0] - depot.x, pos[1] - depot.y)
        if d <= stop + 1e-8:
            end = pos
        else:
            ratio = max(0.0, 1.0 - stop / d)
            end = (pos[0] + (depot.x - pos[0]) * ratio, pos[1] + (depot.y - pos[1]) * ratio)
        if routes.straight(pos, end, spec.medium) and can_deliver_local(
            routes, end, depot, building, spec.medium
        ):
            return hypot(pos[0] - end[0], pos[1] - end[1])
        return None

    nearest = ordered[0]
    nearest_direct = direct_cost(nearest, world.spec(nearest))
    if nearest_direct is not None:
        return nearest.id, nearest_direct

    best = None
    best_cost = float("inf")
    direct_ids = set()

    for depot in ordered:
        building = world.spec(depot)
        cost = direct_cost(depot, building)
        if cost is None:
            continue
        direct_ids.add(depot.id)
        rank = (round(cost, 9), depot.x * facing, depot.y, depot.id)
        if best is None or rank < best[0]:
            best = (rank, depot.id, cost)
            best_cost = cost

    for depot in ordered:
        if depot.id in direct_ids:
            continue
        building = world.spec(depot)
        if not building.footprint:
            stop = 0.8 + spec.radius
            if hypot(pos[0] - depot.x, pos[1] - depot.y) - stop >= best_cost + 1e-9:
                continue
            path = routes.route(pos, depot.pos, spec.medium, stop, facing)
            if not path:
                continue
            cost = path_length(pos, path)
            rank = (round(cost, 9), depot.x * facing, depot.y, depot.id)
            if best is None or rank < best[0]:
                best = (rank, depot.id, cost)
                best_cost = cost
            continue

        groups, berths = _berth_groups(routes, depot, building, spec.medium)
        if not groups:
            continue

        group_reps = []
        for group in groups:
            by_face = {}
            for cell in group:
                cx, cy = cell[0] + 0.5, cell[1] + 0.5
                key = (round(hypot(pos[0] - cx, pos[1] - cy), 9), cx * facing, cy)
                face = berths[cell]
                if face not in by_face or key < by_face[face][0]:
                    by_face[face] = (key, (cx, cy), face)
            group_reps.append(sorted(by_face.values(), key=lambda item: item[0]))
        group_reps.sort(key=lambda reps: reps[0][0])

        for reps in group_reps:
            if reps[0][0][0] >= best_cost + 1e-9:
                continue
            path = routes.route(pos, reps[0][1], spec.medium, 0.0, facing)
            if not path:
                continue
            trimmed, goal = _truncate_at_berth(pos, path, berths, routes, spec.medium)
            cost = path_length(pos, trimmed)
            rank = (round(cost, 9), goal[0] * facing, goal[1], depot.id)
            if best is None or rank < best[0]:
                best = (rank, depot.id, cost)
                best_cost = cost
            checked_faces = {reps[0][2], berths.get((floor(goal[0]), floor(goal[1])))}
            for key, pt, face in reps[1:]:
                if face in checked_faces or key[0] >= best_cost + 1e-9:
                    continue
                checked_faces.add(face)
                alt = routes.route(pos, pt, spec.medium, 0.0, facing)
                if not alt:
                    continue
                trimmed, goal = _truncate_at_berth(pos, alt, berths, routes, spec.medium)
                checked_faces.add(berths.get((floor(goal[0]), floor(goal[1]))))
                cost = path_length(pos, trimmed)
                rank = (round(cost, 9), goal[0] * facing, goal[1], depot.id)
                if best is None or rank < best[0]:
                    best = (rank, depot.id, cost)
                    best_cost = cost

    if best is None:
        return None, None
    return best[1], best[2]


class CampLifetimeTracker:
    """Attach to any ``World`` to track camp lifetimes, deliveries, return distances, and stranding."""

    def __init__(
        self,
        world,
        *,
        camp_kinds: tuple[str, ...] = CAMP_KINDS,
        sample_ticks: int = 1,
        rebuild_radius: float = DEFAULT_REBUILD_RADIUS,
        min_post_window_s: float = DEFAULT_MIN_POST_WINDOW_S,
        mode: str = "scenario",
    ):
        if not world.trace:
            raise ValueError("CampLifetimeTracker requires World(trace=True)")
        if not camp_kinds or any(not isinstance(k, str) or not k for k in camp_kinds):
            raise ValueError("camp_kinds must be a non-empty sequence of building names")
        self.camp_kinds = tuple(camp_kinds)
        self.sample_ticks = integer(sample_ticks, 1)
        self.rebuild_radius = float(number(rebuild_radius, 0.0))
        self.min_post_window_s = float(number(min_post_window_s, 0.0))
        self.mode = mode
        self.hz = world.hz

        resources: set[str] = set()
        for kind in self.camp_kinds:
            spec = world.rules.types.get(kind)
            if spec is None:
                raise ValueError(f"unknown camp kind in rules: {kind!r}")
            resources.update(spec.accepts)
        self.camp_resources = frozenset(resources)

        self._event_cursor = 0
        self._last_sample_tick = -1
        self._comp_cache: dict = {}

        self._unit_meta: dict[int, dict] = {}
        self._foundation_tick: dict[int, int] = {}
        self._foundation_event_index: dict[int, int] = {}
        self._unfinished_camp_foundations: dict[int, dict] = {}
        self._depots: dict[int, _DepotRecord] = {}
        self._camp_ordinals: Counter[tuple[int, str]] = Counter()
        self._camp_ids: list[int] = []

        self._prev_pos: dict[int, tuple[float, float]] = {}
        self._prev_inside: dict[int, int] = {}
        self._active_trips: dict[int, _ActiveTrip] = {}
        self._completed_trips: list[_CompletedTrip] = []
        self._camp_trips: dict[int, list[_CompletedTrip]] = defaultdict(list)

        self.observe(world)

    def _spec_for(self, world, owner: int, kind: str):
        return world.players[owner].types.get(kind) or world.rules.types.get(kind)

    def _is_depot_kind(self, world, owner: int, kind: str) -> bool:
        spec = self._spec_for(world, owner, kind)
        return bool(spec is not None and spec.accepts and spec.medium == "land")

    def _completed_drops(self, world, owner: int, resource: str, medium: str = "land") -> list:
        return [
            u
            for u in world.units.values()
            if u.owner == owner
            and not u.builders_needed
            and not u.inside
            and world.spec(u).medium == medium
            and resource in world.spec(u).accepts
        ]

    def _register_depot(
        self,
        world,
        unit_id: int,
        owner: int,
        kind: str,
        pos: tuple[float, float],
        origin: str,
        ready_tick: int,
        event_index: int,
    ) -> _DepotRecord:
        existing = self._depots.get(unit_id)
        if existing is not None:
            return existing
        ordinal = 0
        if kind in self.camp_kinds:
            self._camp_ordinals[(owner, kind)] += 1
            ordinal = self._camp_ordinals[(owner, kind)]
            self._camp_ids.append(unit_id)
        rec = _DepotRecord(
            unit_id=unit_id,
            owner=owner,
            kind=kind,
            pos=(float(pos[0]), float(pos[1])),
            origin=origin,
            foundation_tick=self._foundation_tick.get(unit_id),
            foundation_event_index=self._foundation_event_index.get(unit_id),
            ready_tick=ready_tick,
            ready_event_index=event_index,
            ordinal=ordinal,
        )
        spec = self._spec_for(world, owner, kind)
        if kind in self.camp_kinds and spec is not None:
            accepts = set(spec.accepts)
            for wid, trip in self._active_trips.items():
                if trip.owner == owner and trip.resource in accepts and (
                    trip.had_unreachability or trip.blocked_events > 0 or trip.blocked_ticks > 0
                ):
                    rec.stranded_present_at_ready.add(wid)
        self._depots[unit_id] = rec
        return rec

    def _check_bypassed_closer(
        self,
        world,
        owner: int,
        pos: tuple[float, float],
        worker_spec,
        resource: str,
        target_depot_id: int,
    ) -> tuple[bool, tuple[int, ...]]:
        drops = self._completed_drops(world, owner, resource, worker_spec.medium)
        target_unit = world.units.get(target_depot_id)
        target_rec = self._depots.get(target_depot_id)
        if target_unit is not None:
            target_pos = target_unit.pos
            target_spec = world.spec(target_unit)
        elif target_rec is not None:
            target_pos = target_rec.pos
            target_spec = self._spec_for(world, owner, target_rec.kind)
        else:
            return False, ()
        target_sep = _separation_point(pos, worker_spec, target_pos, target_spec)
        reachable_ids, _ = _physically_reachable_depots(world, owner, pos, worker_spec, drops, self._comp_cache)
        closer_unreachable = []
        for other in drops:
            if other.id == target_depot_id or other.id in reachable_ids:
                continue
            other_sep = _separation_point(pos, worker_spec, other.pos, world.spec(other))
            if other_sep < target_sep - 1e-6:
                closer_unreachable.append(other.id)
        return bool(closer_unreachable), tuple(sorted(closer_unreachable))

    def _close_delivery(
        self,
        world,
        ev: dict,
        event_index: int,
        *,
        delivered_before_in_window: set[int],
        carrier_changed_in_window: set[int],
    ) -> None:
        tick = ev["tick"]
        worker_id = ev["actor"]
        depot_id = ev["target"]
        resource = ev["resource"]
        amount = ev["amount"]

        meta = self._unit_meta.get(worker_id)
        owner = meta["owner"] if meta is not None else (worker_id >> 32)
        worker_kind = meta["kind"] if meta is not None else "villager"
        worker_spec = self._spec_for(world, owner, worker_kind)

        if depot_id in self._depots:
            self._depots[depot_id].deliveries.append((tick, worker_id, resource, amount, event_index))

        if resource not in self.camp_resources or worker_spec is None or worker_spec.medium != "land":
            return

        depot_rec = self._depots.get(depot_id)
        depot_kind = depot_rec.kind if depot_rec is not None else (
            world.units[depot_id].kind if depot_id in world.units else None
        )
        depot_pos = depot_rec.pos if depot_rec is not None else (
            world.units[depot_id].pos if depot_id in world.units else None
        )
        depot_spec = self._spec_for(world, owner, depot_kind) if depot_kind else None

        unit = world.units.get(worker_id)
        delivery_pos = unit.pos if unit is not None and not unit.inside else self._prev_pos.get(worker_id)

        illegal_cross_barrier = False
        if (
            self.sample_ticks == 1
            and tick == world.tick
            and delivery_pos is not None
            and depot_pos is not None
            and depot_spec is not None
        ):
            phys = _access_grid(world, owner)
            depot_proxy = _PosProxy(depot_id, depot_pos[0], depot_pos[1])
            sep = _separation_point(delivery_pos, worker_spec, depot_pos, depot_spec)
            if sep > DELIVERY_REACH + 1e-6 or not can_deliver_local(
                phys, delivery_pos, depot_proxy, depot_spec, worker_spec.medium
            ):
                illegal_cross_barrier = True

        trip = self._active_trips.pop(worker_id, None)
        end_route_rev = world.routes[owner].revision if owner in world.routes else 0

        if trip is not None and worker_id not in delivered_before_in_window and worker_id not in carrier_changed_in_window:
            if self.sample_ticks == 1:
                if delivery_pos is not None and not trip.paused_in_carrier:
                    trip.distance += hypot(delivery_pos[0] - trip.last_pos[0], delivery_pos[1] - trip.last_pos[1])
                dist_exact: float | None = trip.distance
                dist_lb = trip.distance
            else:
                endpoint_lb = 0.0
                if trip.observed_returning and not trip.paused_in_carrier and depot_pos is not None and depot_spec is not None:
                    endpoint_lb = max(
                        0.0,
                        _separation_point(trip.last_pos, worker_spec, depot_pos, depot_spec) - DELIVERY_REACH,
                    )
                dist_exact = None
                dist_lb = trip.distance + endpoint_lb

            straight_lb = (
                max(0.0, _separation_point(trip.start_pos, worker_spec, depot_pos, depot_spec) - DELIVERY_REACH)
                if trip.observed_returning and depot_pos is not None and depot_spec is not None
                else None
            )
            route_changed = end_route_rev != trip.start_route_rev
            depot_redirected = (
                trip.initial_planned_depot_id is not None and trip.initial_planned_depot_id != depot_id
            )
            redirect_reason = None
            if depot_redirected:
                init_rec = self._depots.get(trip.initial_planned_depot_id)
                if init_rec is not None and init_rec.removed_tick is not None and init_rec.removed_tick <= tick:
                    redirect_reason = "initial_depot_removed"
                elif depot_rec is not None and depot_rec.ready_tick > trip.start_tick:
                    redirect_reason = "new_depot_completed"
                elif route_changed:
                    redirect_reason = "route_changed"
                else:
                    redirect_reason = "other"
            elif trip.initial_planned_depot_id is None and (trip.had_unreachability or trip.blocked_events > 0):
                if depot_rec is not None and depot_rec.ready_tick > trip.start_tick:
                    redirect_reason = "unblocked_by_new_depot"
                elif route_changed:
                    redirect_reason = "unblocked_by_route_change"
                else:
                    redirect_reason = "unblocked_other"

            bypassed = trip.bypassed_closer_unreachable
            if not bypassed and trip.observed_returning:
                bypassed, _ = self._check_bypassed_closer(world, owner, trip.start_pos, worker_spec, resource, depot_id)

            trip_was_stranded = trip.had_unreachability or trip.blocked_events > 0 or trip.blocked_ticks > 0
            unblocked_by_new_camp = bool(
                depot_rec is not None
                and depot_rec.kind in self.camp_kinds
                and trip_was_stranded
                and (
                    depot_rec.ready_tick > trip.start_tick
                    or (depot_rec.ready_tick == trip.start_tick and worker_id in depot_rec.stranded_present_at_ready)
                )
            )
            if depot_rec is not None:
                depot_rec.stranded_present_at_ready.discard(worker_id)

            completed = _CompletedTrip(
                worker_id=worker_id,
                owner=owner,
                resource=resource,
                amount=amount,
                outcome="delivered",
                depot_id=depot_id,
                depot_kind=depot_kind,
                start_tick=trip.start_tick,
                end_tick=tick,
                duration_s=(tick - trip.start_tick) / self.hz,
                distance_exact=dist_exact,
                distance_lower_bound=dist_lb,
                straight_line_lb=straight_lb,
                planned_route_distance=trip.planned_route_distance,
                observed_returning=trip.observed_returning,
                initial_planned_depot_id=trip.initial_planned_depot_id,
                depot_redirected=depot_redirected,
                redirect_reason=redirect_reason,
                route_revision_changed=route_changed,
                bypassed_closer_unreachable=bypassed,
                illegal_cross_barrier=illegal_cross_barrier,
                was_unblocked_by_new_camp=unblocked_by_new_camp,
                blocked_events=trip.blocked_events,
                blocked_ticks=trip.blocked_ticks,
                terrain_stranded_ticks=trip.terrain_stranded_ticks,
                congestion_stall_ticks=trip.congestion_stall_ticks,
                stationary_ticks=trip.stationary_ticks,
            )
        else:
            observed = self.sample_ticks == 1 and worker_id not in carrier_changed_in_window
            bypassed = False
            if observed and delivery_pos is not None:
                bypassed, _ = self._check_bypassed_closer(world, owner, delivery_pos, worker_spec, resource, depot_id)
            completed = _CompletedTrip(
                worker_id=worker_id,
                owner=owner,
                resource=resource,
                amount=amount,
                outcome="delivered",
                depot_id=depot_id,
                depot_kind=depot_kind,
                start_tick=tick,
                end_tick=tick,
                duration_s=0.0,
                distance_exact=0.0 if observed else None,
                distance_lower_bound=0.0,
                straight_line_lb=0.0 if observed else None,
                planned_route_distance=0.0 if observed else None,
                observed_returning=observed,
                initial_planned_depot_id=depot_id if observed else None,
                depot_redirected=False,
                redirect_reason=None,
                route_revision_changed=False,
                bypassed_closer_unreachable=bypassed,
                illegal_cross_barrier=illegal_cross_barrier,
                was_unblocked_by_new_camp=False,
                blocked_events=0,
                blocked_ticks=0,
                terrain_stranded_ticks=0,
                congestion_stall_ticks=0,
                stationary_ticks=0,
            )

        self._completed_trips.append(completed)
        if depot_id in self._depots and self._depots[depot_id].kind in self.camp_kinds:
            self._camp_trips[depot_id].append(completed)
        delivered_before_in_window.add(worker_id)

    def _close_non_delivery(self, world, worker_id: int, outcome: str, end_tick: int) -> None:
        trip = self._active_trips.pop(worker_id, None)
        if trip is None:
            return
        end_route_rev = world.routes[trip.owner].revision if trip.owner in world.routes else trip.end_route_rev
        self._completed_trips.append(
            _CompletedTrip(
                worker_id=worker_id,
                owner=trip.owner,
                resource=trip.resource,
                amount=trip.cargo,
                outcome=outcome,
                depot_id=None,
                depot_kind=None,
                start_tick=trip.start_tick,
                end_tick=end_tick,
                duration_s=(end_tick - trip.start_tick) / self.hz,
                distance_exact=trip.distance if self.sample_ticks == 1 else None,
                distance_lower_bound=trip.distance,
                straight_line_lb=None,
                planned_route_distance=trip.planned_route_distance,
                observed_returning=trip.observed_returning,
                initial_planned_depot_id=trip.initial_planned_depot_id,
                depot_redirected=False,
                redirect_reason=None,
                route_revision_changed=end_route_rev != trip.start_route_rev,
                bypassed_closer_unreachable=trip.bypassed_closer_unreachable,
                illegal_cross_barrier=False,
                was_unblocked_by_new_camp=False,
                blocked_events=trip.blocked_events,
                blocked_ticks=trip.blocked_ticks,
                terrain_stranded_ticks=trip.terrain_stranded_ticks,
                congestion_stall_ticks=trip.congestion_stall_ticks,
                stationary_ticks=trip.stationary_ticks,
            )
        )

    def observe(self, world) -> None:
        """Observe newly appended world events and current worker return state (read-only)."""
        if world.tick == self._last_sample_tick and self._event_cursor == len(world.events):
            return
        events = world.events
        delivered_in_window: set[int] = set()
        carrier_changed_in_window: set[int] = set()
        unloaded_pos: dict[int, tuple[float, float]] = {}
        pending_blocked: Counter[int] = Counter()

        for idx in range(self._event_cursor, len(events)):
            ev = events[idx]
            etype = ev.get("event")
            tick = ev.get("tick", 0)
            actor = ev.get("actor", 0)

            if etype == "spawn":
                owner = ev["owner"]
                kind = ev["kind_name"]
                pos = tuple(ev["pos"])
                foundation = bool(ev.get("foundation"))
                self._unit_meta[actor] = {
                    "owner": owner,
                    "kind": kind,
                    "pos": pos,
                    "spawn_tick": tick,
                    "foundation": foundation,
                }
                if foundation and kind in self.camp_kinds:
                    self._foundation_tick[actor] = tick
                    self._foundation_event_index[actor] = idx
                    self._unfinished_camp_foundations[actor] = {
                        "unit_id": actor,
                        "owner": owner,
                        "kind": kind,
                        "pos": [float(pos[0]), float(pos[1])],
                        "foundation_tick": tick,
                        "status": "unfinished",
                        "ended_tick": None,
                    }
                elif not foundation and self._is_depot_kind(world, owner, kind):
                    origin = "initial" if tick == 0 else "direct_spawn"
                    self._register_depot(world, actor, owner, kind, pos, origin, tick, idx)

            elif etype == "foundation":
                self._foundation_tick[actor] = tick
                self._foundation_event_index[actor] = idx
                if actor in self._unfinished_camp_foundations:
                    self._unfinished_camp_foundations[actor]["foundation_tick"] = tick

            elif etype == "constructed":
                owner = ev["owner"]
                kind = ev["kind_name"]
                pos = tuple(ev["pos"])
                self._unfinished_camp_foundations.pop(actor, None)
                if self._is_depot_kind(world, owner, kind):
                    self._register_depot(world, actor, owner, kind, pos, "constructed", tick, idx)

            elif etype == "build_cancelled":
                if actor in self._unfinished_camp_foundations and not ev.get("renewing"):
                    rec = self._unfinished_camp_foundations[actor]
                    rec["status"] = "cancelled"
                    rec["ended_tick"] = tick

            elif etype in ("death", "removed"):
                if actor in self._depots and self._depots[actor].removed_tick is None:
                    self._depots[actor].removed_tick = tick
                    self._depots[actor].removed_event_index = idx
                    self._depots[actor].removed_reason = ev.get("reason", etype)
                if actor in self._unfinished_camp_foundations and self._unfinished_camp_foundations[actor]["status"] == "unfinished":
                    rec = self._unfinished_camp_foundations[actor]
                    rec["status"] = "destroyed" if etype == "death" else "removed"
                    rec["ended_tick"] = tick
                if actor in self._active_trips:
                    self._close_non_delivery(world, actor, "died_returning" if etype == "death" else "removed_returning", tick)
                self._prev_pos.pop(actor, None)
                self._prev_inside.pop(actor, None)

            elif etype == "boarded":
                carrier_changed_in_window.add(actor)
                if actor in self._active_trips:
                    self._active_trips[actor].paused_in_carrier = True

            elif etype == "unloaded":
                carrier_changed_in_window.add(actor)
                pos = ev.get("pos")
                if pos is not None:
                    unloaded_pos[actor] = (float(pos[0]), float(pos[1]))
                if actor in self._active_trips:
                    self._active_trips[actor].paused_in_carrier = True

            elif etype == "accepted":
                if actor in self._active_trips:
                    if ev.get("verb") != "gather":
                        self._close_non_delivery(world, actor, "abandoned", tick)
                    elif self.sample_ticks > 1:
                        # A coarse-interval gather reassignment can reset returning=False mid-window.
                        carrier_changed_in_window.add(actor)
                        self._close_non_delivery(world, actor, "abandoned", tick)

            elif etype == "blocked":
                trip = self._active_trips.get(actor)
                if trip is not None:
                    trip.blocked_events += 1
                else:
                    pending_blocked[actor] += 1

            elif etype == "delivery":
                self._close_delivery(
                    world,
                    ev,
                    idx,
                    delivered_before_in_window=delivered_in_window,
                    carrier_changed_in_window=carrier_changed_in_window,
                )

        self._event_cursor = len(events)

        for u in world.units.values():
            spec = world.spec(u)
            if spec.footprint or not spec.gathers or spec.medium != "land":
                continue

            if u.inside:
                if u.id in self._active_trips:
                    self._active_trips[u.id].paused_in_carrier = True
                self._prev_inside[u.id] = u.inside
                continue

            if u.returning and u.cargo > 0 and u.cargo_kind in self.camp_resources:
                trip = self._active_trips.get(u.id)
                drops = self._completed_drops(world, u.owner, u.cargo_kind, spec.medium)
                reachable_ids, _ = _physically_reachable_depots(
                    world, u.owner, u.pos, spec, drops, self._comp_cache
                )
                is_physically_unreachable = len(reachable_ids) == 0

                if trip is None:
                    if self.sample_ticks == 1:
                        if u.id in unloaded_pos:
                            start_pos = unloaded_pos[u.id]
                        elif self._prev_inside.get(u.id, 0):
                            start_pos = u.pos
                        else:
                            start_pos = self._prev_pos.get(u.id, u.pos)
                        first_step = hypot(u.x - start_pos[0], u.y - start_pos[1])
                        start_tick = max(0, world.tick - 1) if first_step > 1e-9 else world.tick
                    else:
                        start_pos = u.pos
                        first_step = 0.0
                        start_tick = world.tick

                    planned_id, planned_dist = _plan_known_dropoff(world, u.owner, start_pos, spec, drops)
                    bypassed, bypassed_ids = (
                        self._check_bypassed_closer(world, u.owner, start_pos, spec, u.cargo_kind, planned_id)
                        if planned_id is not None
                        else (False, ())
                    )
                    route_rev = world.routes[u.owner].revision if u.owner in world.routes else 0
                    trip = _ActiveTrip(
                        worker_id=u.id,
                        owner=u.owner,
                        resource=u.cargo_kind,
                        cargo=u.cargo,
                        start_tick=start_tick,
                        start_pos=start_pos,
                        last_tick=world.tick,
                        last_pos=u.pos,
                        start_route_rev=route_rev,
                        end_route_rev=route_rev,
                        initial_planned_depot_id=planned_id,
                        planned_route_distance=planned_dist,
                        bypassed_closer_unreachable=bypassed,
                        bypassed_depot_ids=bypassed_ids,
                        observed_returning=True,
                        distance=first_step,
                    )
                    if pending_blocked.get(u.id):
                        trip.blocked_events += pending_blocked[u.id]
                    if is_physically_unreachable:
                        trip.had_unreachability = True
                        trip.terrain_stranded_ticks += 1
                        trip.stationary_ticks += int(first_step <= 1e-9)
                    elif u.blocked > 0:
                        trip.blocked_ticks += 1
                        trip.stationary_ticks += int(first_step <= 1e-9)
                    elif self.sample_ticks == 1 and first_step <= 1e-9:
                        trip.congestion_stall_ticks += 1
                        trip.stationary_ticks += 1
                    self._active_trips[u.id] = trip
                else:
                    trip.cargo = u.cargo
                    if trip.paused_in_carrier or u.id in carrier_changed_in_window:
                        step_d = 0.0
                        trip.paused_in_carrier = False
                    else:
                        step_d = hypot(u.x - trip.last_pos[0], u.y - trip.last_pos[1])
                        trip.distance += step_d
                    trip.last_pos = u.pos
                    trip.last_tick = world.tick
                    trip.end_route_rev = world.routes[u.owner].revision if u.owner in world.routes else trip.end_route_rev

                    if is_physically_unreachable:
                        trip.had_unreachability = True
                        trip.terrain_stranded_ticks += 1
                        if step_d <= 1e-9:
                            trip.stationary_ticks += 1
                    elif u.blocked > 0:
                        trip.blocked_ticks += 1
                        if step_d <= 1e-9:
                            trip.stationary_ticks += 1
                    elif step_d <= 1e-9:
                        trip.congestion_stall_ticks += 1
                        trip.stationary_ticks += 1
            else:
                if u.id in self._active_trips:
                    self._close_non_delivery(world, u.id, "abandoned", world.tick)

            self._prev_pos[u.id] = u.pos
            self._prev_inside[u.id] = 0

        self._last_sample_tick = world.tick

    def _classify_camp(
        self,
        grid,
        rec: _DepotRecord,
        priors: list[_DepotRecord],
        claimed_destroyed: set[int],
        *,
        end_tick: int,
        has_delivery: bool,
        first_delivery_tick: int | None,
        prior_alive_at_ready: int,
        prior_worked_before: bool,
        prior_deliveries_after_ready: int,
        prior_deliveries_concurrent: int,
    ) -> tuple[str, str, list[int]]:
        """Classify a 2nd+ camp into rebuild / expansion / relocation / indeterminate."""
        start_event_index = (
            rec.foundation_event_index if rec.foundation_event_index is not None else rec.ready_event_index
        )
        destroyed_before_start = [
            p
            for p in priors
            if p.removed_event_index is not None
            and p.removed_event_index < start_event_index
            and p.unit_id not in claimed_destroyed
        ]
        nearby_destroyed = [
            p
            for p in destroyed_before_start
            if dist(rec.pos, p.pos) <= self.rebuild_radius + 1e-9 and _same_landmass(grid, rec.pos, p.pos)
        ]
        if destroyed_before_start and prior_alive_at_ready == 0:
            ids = [p.unit_id for p in destroyed_before_start]
            claimed_destroyed.update(ids)
            return "rebuild", "replaced_sole_destroyed_prior", ids
        if nearby_destroyed:
            ids = [p.unit_id for p in nearby_destroyed]
            claimed_destroyed.update(ids)
            return "rebuild", "replaced_nearby_destroyed_prior", ids

        if not has_delivery:
            return "indeterminate", "no_new_camp_delivery", []

        if prior_alive_at_ready == 0:
            return "indeterminate", "prior_lost_during_construction", []

        if prior_deliveries_concurrent > 0:
            return "expansion", "prior_and_new_both_active", []

        obs_end = rec.removed_tick if rec.removed_tick is not None else end_tick
        prior_alive_until = max(
            (p.removed_tick if p.removed_tick is not None else end_tick)
            for p in priors
            if p.removed_event_index is None or p.removed_event_index > rec.ready_event_index
        )
        coexist_end = min(obs_end, prior_alive_until)
        window_start = (
            first_delivery_tick
            if prior_deliveries_after_ready > 0 and first_delivery_tick is not None
            else rec.ready_tick
        )
        post_window_s = max(0, coexist_end - window_start) / self.hz
        if post_window_s < self.min_post_window_s - 1e-9:
            reason = "prior_lost_shortly_after_ready" if prior_alive_until < obs_end else "short_post_window"
            return "indeterminate", reason, []

        if not prior_worked_before:
            return "indeterminate", "prior_never_worked", []

        reason = "prior_stopped_after_handover" if prior_deliveries_after_ready > 0 else "prior_stopped_after_new"
        return "relocation", reason, []

    def summarize(self, world, *, extra_meta: dict | None = None) -> dict:
        """Build a pure, read-only, JSON-serializable diagnostic report for ``world``."""
        self.observe(world)
        end_tick = world.tick
        end_s = world.time

        end_trips: list[_CompletedTrip] = []
        end_stranded_ids_by_owner: dict[int, set[int]] = defaultdict(set)
        end_en_route_ids_by_owner: dict[int, set[int]] = defaultdict(set)
        for wid, trip in sorted(self._active_trips.items()):
            u = world.units.get(wid)
            if u is None or u.inside or not u.returning or not u.cargo:
                continue
            spec = world.spec(u)
            drops = self._completed_drops(world, u.owner, u.cargo_kind, spec.medium)
            reachable_ids, _ = _physically_reachable_depots(
                world, u.owner, u.pos, spec, drops, self._comp_cache
            )
            stranded = len(reachable_ids) == 0
            outcome = "end_of_match_stranded" if stranded else "end_of_match_en_route"
            if stranded:
                end_stranded_ids_by_owner[u.owner].add(wid)
            else:
                end_en_route_ids_by_owner[u.owner].add(wid)
            end_route_rev = world.routes[u.owner].revision if u.owner in world.routes else trip.end_route_rev
            end_trips.append(
                _CompletedTrip(
                    worker_id=wid,
                    owner=u.owner,
                    resource=u.cargo_kind,
                    amount=u.cargo,
                    outcome=outcome,
                    depot_id=None,
                    depot_kind=None,
                    start_tick=trip.start_tick,
                    end_tick=end_tick,
                    duration_s=(end_tick - trip.start_tick) / self.hz,
                    distance_exact=trip.distance if self.sample_ticks == 1 else None,
                    distance_lower_bound=trip.distance,
                    straight_line_lb=None,
                    planned_route_distance=trip.planned_route_distance,
                    observed_returning=trip.observed_returning,
                    initial_planned_depot_id=trip.initial_planned_depot_id,
                    depot_redirected=False,
                    redirect_reason=None,
                    route_revision_changed=end_route_rev != trip.start_route_rev,
                    bypassed_closer_unreachable=trip.bypassed_closer_unreachable,
                    illegal_cross_barrier=False,
                    was_unblocked_by_new_camp=False,
                    blocked_events=trip.blocked_events,
                    blocked_ticks=trip.blocked_ticks,
                    terrain_stranded_ticks=trip.terrain_stranded_ticks,
                    congestion_stall_ticks=trip.congestion_stall_ticks,
                    stationary_ticks=trip.stationary_ticks,
                )
            )

        all_trips = [*self._completed_trips, *end_trips]

        acct = accounting_summarize(world)
        rec_errors: list[str] = []
        if not acct["reconciliation"]["ok"]:
            rec_errors.append(f"accounting reconciliation failed: {acct['reconciliation']['errors']}")

        end_stranded_match = True
        for pid in sorted(world.players):
            acct_ids = set(acct["players"][str(pid)]["idle_and_stuck"]["end_stranded_gatherer_ids"])
            acct_land_camp_ids = {
                uid
                for uid in acct_ids
                if uid in world.units
                and world.spec(world.units[uid]).medium == "land"
                and world.units[uid].cargo_kind in self.camp_resources
            }
            ours = end_stranded_ids_by_owner.get(pid, set())
            if ours != acct_land_camp_ids:
                end_stranded_match = False
                rec_errors.append(
                    f"seat {pid} end_stranded mismatch: tracker={sorted(ours)} accounting={sorted(acct_land_camp_ids)}"
                )

        raw_camp_deliveries = sum(
            ev["amount"]
            for ev in world.events
            if ev.get("event") == "delivery"
            and ev.get("target") in self._depots
            and self._depots[ev["target"]].kind in self.camp_kinds
        )
        tracked_camp_deliveries = sum(
            amt for cid in self._camp_ids for _, _, _, amt, _ in self._depots[cid].deliveries
        )
        camp_delivery_total_match = raw_camp_deliveries == tracked_camp_deliveries
        if not camp_delivery_total_match:
            rec_errors.append(
                f"camp delivered mismatch: raw={raw_camp_deliveries} tracked={tracked_camp_deliveries}"
            )

        by_group: dict[tuple[int, str], list[_DepotRecord]] = defaultdict(list)
        for cid in self._camp_ids:
            rec = self._depots[cid]
            by_group[(rec.owner, rec.kind)].append(rec)

        camp_rows: list[dict] = []
        for (owner, kind), group in sorted(by_group.items()):
            group.sort(key=lambda r: r.ordinal)
            claimed_destroyed: set[int] = set()
            for idx, rec in enumerate(group):
                priors = group[:idx]
                is_subsequent = rec.ordinal >= 2
                post_dels = [d for d in rec.deliveries if d[4] > rec.ready_event_index]
                has_delivery = len(post_dels) > 0
                first_tick = post_dels[0][0] if has_delivery else None
                last_tick = post_dels[-1][0] if has_delivery else None
                first_delay_s = (first_tick - rec.ready_tick) / self.hz if first_tick is not None else None
                deliverers = {d[1] for d in post_dels}
                by_res = Counter()
                for _, _, res, amt, _ in post_dels:
                    by_res[res] += amt
                obs_end = rec.removed_tick if rec.removed_tick is not None else end_tick
                lifespan_s = max(0, obs_end - rec.ready_tick) / self.hz

                if has_delivery:
                    idle_status = "active"
                elif rec.removed_tick is not None:
                    idle_status = "idle_destroyed"
                else:
                    idle_status = "idle_end_of_match"

                prior_alive_at_ready = sum(
                    1 for p in priors if p.removed_event_index is None or p.removed_event_index > rec.ready_event_index
                )
                prior_destroyed_before_ready = len(priors) - prior_alive_at_ready
                prior_worked_before = any(
                    any(d[4] < rec.ready_event_index for d in p.deliveries) for p in priors
                )

                prior_still_working_count = 0
                prior_deliveries_after_ready = 0
                prior_deliveries_concurrent = 0
                prior_deliverers_after: set[int] = set()
                for p in priors:
                    p_after = [d for d in p.deliveries if d[4] > rec.ready_event_index]
                    if p_after:
                        prior_still_working_count += 1
                        prior_deliveries_after_ready += len(p_after)
                        prior_deliverers_after.update(d[1] for d in p_after)
                    if first_tick is not None:
                        p_conc = [d for d in p_after if d[0] >= first_tick]
                    else:
                        p_conc = p_after
                    prior_deliveries_concurrent += len(p_conc)

                prior_still_working = prior_still_working_count > 0
                shared_deliverers = len(deliverers & prior_deliverers_after)

                if is_subsequent:
                    classification, reason, replaced_ids = self._classify_camp(
                        world.grid,
                        rec,
                        priors,
                        claimed_destroyed,
                        end_tick=end_tick,
                        has_delivery=has_delivery,
                        first_delivery_tick=first_tick,
                        prior_alive_at_ready=prior_alive_at_ready,
                        prior_worked_before=prior_worked_before,
                        prior_deliveries_after_ready=prior_deliveries_after_ready,
                        prior_deliveries_concurrent=prior_deliveries_concurrent,
                    )
                else:
                    classification = "initial_camp"
                    reason = "first_camp_of_kind"
                    replaced_ids = []

                ctrips = self._camp_trips.get(rec.unit_id, [])
                dist_vals = [t.distance_lower_bound for t in ctrips if t.observed_returning]
                planned_vals = [t.planned_route_distance for t in ctrips if t.planned_route_distance is not None]
                unblocked_workers = sorted({t.worker_id for t in ctrips if t.was_unblocked_by_new_camp})

                camp_rows.append(
                    {
                        "camp_id": rec.unit_id,
                        "owner": owner,
                        "kind": kind,
                        "ordinal": rec.ordinal,
                        "is_subsequent": is_subsequent,
                        "origin": rec.origin,
                        "pos": [round(rec.pos[0], 6), round(rec.pos[1], 6)],
                        "foundation_tick": rec.foundation_tick,
                        "ready_tick": rec.ready_tick,
                        "ready_s": round(rec.ready_tick / self.hz, 6),
                        "removed_tick": rec.removed_tick,
                        "removed_s": _round(rec.removed_tick / self.hz if rec.removed_tick is not None else None),
                        "removed_reason": rec.removed_reason,
                        "lifespan_s": round(lifespan_s, 6),
                        "has_delivery": has_delivery,
                        "idle_status": idle_status,
                        "delivery_count": len(post_dels),
                        "delivered_total": sum(by_res.values()),
                        "delivered_by_resource": dict(sorted(by_res.items())),
                        "deliverer_count": len(deliverers),
                        "first_delivery_tick": first_tick,
                        "first_delivery_delay_s": _round(first_delay_s),
                        "last_delivery_s": _round(last_tick / self.hz if last_tick is not None else None),
                        "prior_total": len(priors),
                        "prior_alive_at_ready": prior_alive_at_ready,
                        "prior_destroyed_before_ready": prior_destroyed_before_ready,
                        "prior_worked_before": prior_worked_before,
                        "prior_still_working": prior_still_working,
                        "prior_still_working_count": prior_still_working_count,
                        "prior_deliveries_after_ready": prior_deliveries_after_ready,
                        "prior_deliveries_concurrent": prior_deliveries_concurrent,
                        "prior_deliverers_after_ready": len(prior_deliverers_after),
                        "shared_deliverers_with_prior": shared_deliverers,
                        "classification": classification,
                        "classification_reason": reason,
                        "replaced_prior_ids": replaced_ids,
                        "unblocked_stranded_workers": len(unblocked_workers),
                        "return_distance": _stats(dist_vals),
                        "planned_route_distance": _stats(planned_vals),
                        "return_stranding": {
                            "blocked_events": sum(t.blocked_events for t in ctrips),
                            "blocked_ticks": sum(t.blocked_ticks for t in ctrips),
                            "terrain_stranded_ticks": sum(t.terrain_stranded_ticks for t in ctrips),
                            "congestion_stall_ticks": sum(t.congestion_stall_ticks for t in ctrips),
                            "bypassed_closer_unreachable_trips": sum(int(t.bypassed_closer_unreachable) for t in ctrips),
                            "depot_redirected_trips": sum(int(t.depot_redirected) for t in ctrips),
                            "route_revision_changed_trips": sum(int(t.route_revision_changed) for t in ctrips),
                            "illegal_cross_barrier_deliveries": sum(int(t.illegal_cross_barrier) for t in ctrips),
                        },
                    }
                )

        first_rows = [r for r in camp_rows if not r["is_subsequent"]]
        sub_rows = [r for r in camp_rows if r["is_subsequent"]]
        sub_ids = {r["camp_id"] for r in sub_rows}
        first_ids = {r["camp_id"] for r in first_rows}

        delivered_trips = [t for t in all_trips if t.outcome == "delivered"]
        sub_trips = [t for t in delivered_trips if t.depot_id in sub_ids]
        first_trips = [t for t in delivered_trips if t.depot_id in first_ids]
        other_trips = [t for t in delivered_trips if t.depot_id not in sub_ids and t.depot_id not in first_ids]

        all_dist_vals = [t.distance_lower_bound for t in delivered_trips if t.observed_returning]
        all_planned_vals = [t.planned_route_distance for t in delivered_trips if t.planned_route_distance is not None]
        sub_dist_vals = [t.distance_lower_bound for t in sub_trips if t.observed_returning]
        detour_excess = [
            max(0.0, t.distance_lower_bound - t.straight_line_lb)
            for t in delivered_trips
            if t.observed_returning and t.straight_line_lb is not None
        ]
        redirect_reasons = Counter(t.redirect_reason for t in delivered_trips if t.redirect_reason)
        cls_counts = {k: sum(1 for r in sub_rows if r["classification"] == k) for k in CLASSIFICATIONS}
        cls_reasons = dict(sorted(Counter(r["classification_reason"] for r in sub_rows).items()))
        sub_delays = [r["first_delivery_delay_s"] for r in sub_rows if r["first_delivery_delay_s"] is not None]
        sub_deliverers = [float(r["deliverer_count"]) for r in sub_rows if r["has_delivery"]]

        seats_out = {}
        for pid in sorted(world.players):
            s_camps = [r for r in sub_rows if r["owner"] == pid]
            s_trips = [t for t in all_trips if t.owner == pid]
            s_del = [t for t in s_trips if t.outcome == "delivered"]
            seats_out[str(pid)] = {
                "first_camps": sum(1 for r in first_rows if r["owner"] == pid),
                "subsequent_camps": len(s_camps),
                "subsequent_with_delivery": sum(1 for r in s_camps if r["has_delivery"]),
                "subsequent_idle": sum(1 for r in s_camps if not r["has_delivery"]),
                "classifications": {k: sum(1 for r in s_camps if r["classification"] == k) for k in CLASSIFICATIONS},
                "delivered_trips": len(s_del),
                "blocked_return_events": sum(t.blocked_events for t in s_trips),
                "terrain_stranded_ticks": sum(t.terrain_stranded_ticks for t in s_trips),
                "end_stranded_gatherers": len(end_stranded_ids_by_owner.get(pid, set())),
                "end_en_route_gatherers": len(end_en_route_ids_by_owner.get(pid, set())),
                "illegal_cross_barrier_deliveries": sum(int(t.illegal_cross_barrier) for t in s_del),
            }

        result = {
            "schema": SCHEMA,
            "mode": self.mode,
            "hz": self.hz,
            "sample_ticks": self.sample_ticks,
            "distance_mode": "exact" if self.sample_ticks == 1 else "sampled_lower_bound",
            "end_tick": end_tick,
            "end_s": round(end_s, 6),
            "status": (world.outcome or {}).get("status", "running"),
            "winners": list((world.outcome or {}).get("winners", [])),
            "rules_fingerprint": world.rules.fingerprint,
            "config": {
                "camp_kinds": list(self.camp_kinds),
                "camp_resources": sorted(self.camp_resources),
                "rebuild_radius": self.rebuild_radius,
                "min_post_window_s": self.min_post_window_s,
            },
            "reconciliation": {
                "ok": len(rec_errors) == 0,
                "accounting_ok": acct["reconciliation"]["ok"],
                "end_stranded_match": end_stranded_match,
                "camp_delivery_total_match": camp_delivery_total_match,
                "errors": rec_errors,
            },
            "summary": {
                "all_completed_camps": len(camp_rows),
                "unfinished_camp_foundations": len(self._unfinished_camp_foundations),
                "first_camps": {
                    "total": len(first_rows),
                    "with_delivery": sum(1 for r in first_rows if r["has_delivery"]),
                    "idle_after_completion": sum(1 for r in first_rows if not r["has_delivery"]),
                },
                "subsequent_camps": {
                    "total": len(sub_rows),
                    "by_kind": {k: sum(1 for r in sub_rows if r["kind"] == k) for k in self.camp_kinds},
                    "with_delivery": sum(1 for r in sub_rows if r["has_delivery"]),
                    "without_delivery": sum(1 for r in sub_rows if not r["has_delivery"]),
                    "idle_destroyed": sum(1 for r in sub_rows if r["idle_status"] == "idle_destroyed"),
                    "idle_end_of_match": sum(1 for r in sub_rows if r["idle_status"] == "idle_end_of_match"),
                    "classifications": cls_counts,
                    "classification_reasons": cls_reasons,
                    "prior_still_working_count": sum(1 for r in sub_rows if r["prior_still_working"]),
                    "first_delivery_delay_s": _stats(sub_delays),
                    "deliverer_count": _stats(sub_deliverers),
                    "delivered_total": sum(r["delivered_total"] for r in sub_rows),
                    "unblocked_stranded_camps": sum(1 for r in sub_rows if r["unblocked_stranded_workers"] > 0),
                },
                "return_trips": {
                    "completed_trips": len(delivered_trips),
                    "to_subsequent_camps": len(sub_trips),
                    "to_first_camps": len(first_trips),
                    "to_other_depots": len(other_trips),
                    "observed_returning_trips": len(all_dist_vals),
                    "observed_ratio": round(len(all_dist_vals) / len(delivered_trips), 6) if delivered_trips else 1.0,
                    "distance": _stats(all_dist_vals),
                    "subsequent_camp_distance": _stats(sub_dist_vals),
                    "planned_known_route_distance": _stats(all_planned_vals),
                    "detour_excess": _stats(detour_excess),
                    "en_route_stranding": {
                        "blocked_return_events": sum(t.blocked_events for t in all_trips),
                        "blocked_return_ticks": sum(t.blocked_ticks for t in all_trips),
                        "terrain_stranded_ticks": sum(t.terrain_stranded_ticks for t in all_trips),
                        "terrain_stranded_trips": sum(1 for t in all_trips if t.terrain_stranded_ticks > 0),
                        "congestion_stall_ticks": sum(t.congestion_stall_ticks for t in all_trips),
                        "stationary_return_ticks": sum(t.stationary_ticks for t in all_trips),
                        "died_returning_trips": sum(1 for t in all_trips if t.outcome == "died_returning"),
                        "cargo_lost_returning": sum(t.amount for t in all_trips if t.outcome == "died_returning"),
                        "abandoned_return_trips": sum(1 for t in all_trips if t.outcome == "abandoned"),
                        "end_stranded_gatherers": sum(len(s) for s in end_stranded_ids_by_owner.values()),
                        "end_en_route_gatherers": sum(len(s) for s in end_en_route_ids_by_owner.values()),
                    },
                    "route_integrity": {
                        "illegal_cross_barrier_deliveries": sum(int(t.illegal_cross_barrier) for t in delivered_trips),
                        "bypassed_closer_unreachable_trips": sum(int(t.bypassed_closer_unreachable) for t in delivered_trips),
                        "depot_redirected_trips": sum(int(t.depot_redirected) for t in delivered_trips),
                        "redirect_reasons": dict(sorted(redirect_reasons.items())),
                        "route_revision_changed_trips": sum(int(t.route_revision_changed) for t in delivered_trips),
                        "unblocked_by_new_camp_trips": sum(int(t.was_unblocked_by_new_camp) for t in delivered_trips),
                    },
                },
            },
            "camps": camp_rows,
            "unfinished_camp_foundations": sorted(
                self._unfinished_camp_foundations.values(),
                key=lambda r: (r["owner"], r["foundation_tick"], r["unit_id"]),
            ),
            "seats": seats_out,
        }
        if extra_meta:
            result.update(extra_meta)
        return result


def run_match_diagnostic(
    cfg: Match,
    *,
    seed: int = 0,
    rules: Rules | None = None,
    book: dict | Path | None = None,
    reverse: bool = False,
    sample_ticks: int = 1,
    camp_kinds: tuple[str, ...] = CAMP_KINDS,
    rebuild_radius: float = DEFAULT_REBUILD_RADIUS,
    min_post_window_s: float = DEFAULT_MIN_POST_WINDOW_S,
) -> tuple[dict, dict, int]:
    """Run a normal ``Match`` unchanged while collecting camp lifetime diagnostics.

    Returns ``(diagnostic_report, match_report, grid_width)``.
    """
    book_data = openings(book)
    w, controllers = setup(cfg, seed=seed, rules=rules, book=book_data, trace=True, reverse=reverse)
    every = w.ticks(number(cfg.interval, 0.001))
    end = w.limit
    step_sample = integer(sample_ticks, 1)

    tracker = CampLifetimeTracker(
        w,
        camp_kinds=camp_kinds,
        sample_ticks=step_sample,
        rebuild_radius=rebuild_radius,
        min_post_window_s=min_post_window_s,
        mode="match",
    )

    while w.outcome is None and w.tick < end:
        views = {slot: w.observe(slot) for slot in sorted(controllers) if not w.players[slot].defeated}
        actions = {slot: tuple(controllers[slot](view)) for slot, view in views.items()}
        w.issue(actions)
        target = min(w.tick + every, end)
        while w.tick < target and w.outcome is None:
            w.step()
            if step_sample == 1 or w.tick % step_sample == 0 or w.outcome is not None or w.tick == end:
                tracker.observe(w)

    audit(w)
    mrep = world_report(w)
    for k, bot in controllers.items():
        mrep["players"][str(k)]["strategy"] = bot.name
    mrep.update(mode="match", config=asdict(cfg), openings=digest(book_data), reverse=reverse, trace=w.events)

    diag = tracker.summarize(
        w,
        extra_meta={
            "seed": seed,
            "reverse": reverse,
            "terrain": cfg.terrain,
            "teams": list(cfg.teams),
            "strategies": [controllers[k].name for k in sorted(controllers)],
            "openings_sha256": digest(book_data),
            "world_checksum": w.checksum(),
            "grid_width": w.grid.width,
            "grid_height": w.grid.height,
        },
    )
    return diag, mrep, w.grid.width


def normalize_diagnostic_for_mirror(report: dict, width: int, reverse: bool) -> dict:
    """Undo spatial left-right reflection so forward and mirrored diagnostics can be compared."""
    out = json.loads(json.dumps(report, allow_nan=False))
    out.pop("reverse", None)
    out.pop("world_checksum", None)
    if reverse:
        for row in out.get("camps", ()):
            x, y = row["pos"]
            row["pos"] = [round(float(width - x), 6), round(float(y), 6)]
        for row in out.get("unfinished_camp_foundations", ()):
            x, y = row["pos"]
            row["pos"] = [round(float(width - x), 6), round(float(y), 6)]
    return out


def compare_mirror_diagnostics(forward: dict, mirrored: dict, width: int, *, tol: float = 1e-6) -> dict:
    """Compare forward and mirrored diagnostic reports after spatial un-reflection."""
    a = normalize_diagnostic_for_mirror(forward, width, False)
    b = normalize_diagnostic_for_mirror(mirrored, width, True)
    diffs: list[str] = []

    def walk(path: str, left, right):
        if type(left) is bool or type(right) is bool:
            if left is not right:
                diffs.append(f"{path}: {left!r} != {right!r}")
            return
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if abs(float(left) - float(right)) > tol:
                diffs.append(f"{path}: {left!r} != {right!r}")
            return
        if isinstance(left, dict) and isinstance(right, dict):
            if set(left) != set(right):
                diffs.append(f"{path}: keys {sorted(left)} != {sorted(right)}")
                return
            for key in sorted(left):
                walk(f"{path}.{key}", left[key], right[key])
            return
        if isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                diffs.append(f"{path}: len {len(left)} != {len(right)}")
                return
            for idx, (x, y) in enumerate(zip(left, right)):
                walk(f"{path}[{idx}]", x, y)
            return
        if left != right:
            diffs.append(f"{path}: {left!r} != {right!r}")

    walk("report", a, b)
    return {
        "exact_match": len(diffs) == 0,
        "diff_count": len(diffs),
        "first_diffs": diffs[:10],
    }


def river_landscape_book() -> dict:
    """Public offline opening with deterministic river, fords, forests, and minerals."""
    return dict(
        openings(),
        landscape={
            "safe_radius": 6,
            "river": {"enabled": True, "width": 2, "fords": 2, "ford_width": 3},
            "forests": {"groves_per_seat": 2, "min_size": 6, "max_size": 10},
            "minerals": {"gold_per_seat": 1, "stone_per_seat": 1, "cluster_size": 2},
        },
    )


def default_panel() -> list[dict]:
    """Compact multi-terrain, multi-seat normal match panel (public openings & rules)."""
    return [
        {
            "id": "open_1v1",
            "seed": 9,
            "match": Match(strategies=("boom", "balanced"), limit_s=1200),
            "book": None,
        },
        {
            "id": "coast_1v1",
            "seed": 9,
            "match": Match(terrain="coast", strategies=("rush", "balanced"), limit_s=1400),
            "book": None,
        },
        {
            "id": "islands_1v1",
            "seed": 9,
            "match": Match(terrain="islands", strategies=("boom", "balanced"), limit_s=1400),
            "book": None,
        },
        {
            "id": "river_1v1",
            "seed": 11,
            "match": Match(strategies=("boom", "balanced"), limit_s=1200),
            "book": river_landscape_book(),
        },
        {
            "id": "two_vs_one_open",
            "seed": 21,
            "match": Match(teams=(7, 7, 3), strategies=("rush", "boom", "balanced"), limit_s=1200),
            "book": None,
        },
        {
            "id": "ffa3_open",
            "seed": 22,
            "match": Match(teams=(None, None, None), strategies=("balanced", "rush", "boom"), limit_s=1200),
            "book": None,
        },
    ]


def run_panel(
    cases: list[dict] | None = None,
    *,
    rules: Rules | None = None,
    sample_ticks: int = 1,
    mirror: bool = False,
    limit_s: int | None = None,
    seeds: list[int] | None = None,
) -> dict:
    """Run a bounded panel of normal matches single-process and aggregate camp lifetime stats."""
    rules = rules or Rules.load()
    selected = list(default_panel() if cases is None else cases)
    if not selected:
        raise ValueError("panel has no cases")

    runs = []
    mirror_checks = {}
    t_all = perf_counter()
    for case in selected:
        cfg = case["match"]
        if limit_s is not None:
            cfg = Match(
                teams=cfg.teams,
                strategies=cfg.strategies,
                terrain=cfg.terrain,
                spacing=cfg.spacing,
                limit_s=limit_s,
                hz=cfg.hz,
                interval=cfg.interval,
                cap=cfg.cap,
                stock=cfg.stock,
                rotation=cfg.rotation,
                civs=cfg.civs,
                ages=cfg.ages,
            )
        case_seeds = seeds if seeds else [case["seed"]]
        for seed in case_seeds:
            t0 = perf_counter()
            fwd, _, width = run_match_diagnostic(
                cfg,
                seed=seed,
                rules=rules,
                book=case["book"],
                reverse=False,
                sample_ticks=sample_ticks,
            )
            elapsed_s = round(perf_counter() - t0, 3)
            tag = f"{case['id']}:s{seed}"
            entry = {
                "tag": tag,
                "case_id": case["id"],
                "seed": seed,
                "wall_s": elapsed_s,
                "report": fwd,
            }
            if mirror:
                rev, _, _ = run_match_diagnostic(
                    cfg,
                    seed=seed,
                    rules=rules,
                    book=case["book"],
                    reverse=True,
                    sample_ticks=sample_ticks,
                )
                cmp = compare_mirror_diagnostics(fwd, rev, width)
                mirror_checks[tag] = cmp
                entry["mirror"] = cmp
            runs.append(entry)

    all_sub = [c for r in runs for c in r["report"]["camps"] if c["is_subsequent"]]
    all_first = [c for r in runs for c in r["report"]["camps"] if not c["is_subsequent"]]
    sub_delays = [c["first_delivery_delay_s"] for c in all_sub if c["first_delivery_delay_s"] is not None]
    sub_deliverers = [float(c["deliverer_count"]) for c in all_sub if c["has_delivery"]]
    cls_totals = {k: sum(1 for c in all_sub if c["classification"] == k) for k in CLASSIFICATIONS}
    cls_reasons = dict(sorted(Counter(c["classification_reason"] for c in all_sub).items()))

    return {
        "schema": BATCH_SCHEMA,
        "rules_fingerprint": rules.fingerprint,
        "sample_ticks": sample_ticks,
        "distance_mode": "exact" if sample_ticks == 1 else "sampled_lower_bound",
        "mirror_checked": mirror,
        "all_reconciled": all(r["report"]["reconciliation"]["ok"] for r in runs),
        "all_mirrors_match": all(v["exact_match"] for v in mirror_checks.values()) if mirror else None,
        "wall_total_s": round(perf_counter() - t_all, 3),
        "run_count": len(runs),
        "aggregate": {
            "first_camps": len(all_first),
            "first_camps_idle": sum(1 for c in all_first if not c["has_delivery"]),
            "subsequent_camps": len(all_sub),
            "subsequent_by_kind": {k: sum(1 for c in all_sub if c["kind"] == k) for k in CAMP_KINDS},
            "subsequent_with_delivery": sum(1 for c in all_sub if c["has_delivery"]),
            "subsequent_without_delivery": sum(1 for c in all_sub if not c["has_delivery"]),
            "prior_still_working_count": sum(1 for c in all_sub if c["prior_still_working"]),
            "classifications": cls_totals,
            "classification_reasons": cls_reasons,
            "first_delivery_delay_s": _stats(sub_delays),
            "deliverer_count": _stats(sub_deliverers),
            "illegal_cross_barrier_deliveries": sum(
                r["report"]["summary"]["return_trips"]["route_integrity"]["illegal_cross_barrier_deliveries"]
                for r in runs
            ),
            "bypassed_closer_unreachable_trips": sum(
                r["report"]["summary"]["return_trips"]["route_integrity"]["bypassed_closer_unreachable_trips"]
                for r in runs
            ),
            "blocked_return_events": sum(
                r["report"]["summary"]["return_trips"]["en_route_stranding"]["blocked_return_events"]
                for r in runs
            ),
            "terrain_stranded_ticks": sum(
                r["report"]["summary"]["return_trips"]["en_route_stranding"]["terrain_stranded_ticks"]
                for r in runs
            ),
            "end_stranded_gatherers": sum(
                r["report"]["summary"]["return_trips"]["en_route_stranding"]["end_stranded_gatherers"]
                for r in runs
            ),
        },
        "mirror_checks": mirror_checks,
        "runs": [
            {
                "tag": r["tag"],
                "case_id": r["case_id"],
                "seed": r["seed"],
                "terrain": r["report"]["terrain"],
                "teams": r["report"]["teams"],
                "status": r["report"]["status"],
                "end_s": r["report"]["end_s"],
                "wall_s": r["wall_s"],
                "reconciliation_ok": r["report"]["reconciliation"]["ok"],
                "summary": r["report"]["summary"],
                "camps": r["report"]["camps"],
            }
            for r in runs
        ],
    }


def _check_new_output(path: Path) -> None:
    if not str(path).strip():
        raise ValueError("output path must be non-empty")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output path already exists: {path}")


def _write_new_json(path: Path, payload: dict) -> None:
    _check_new_output(path)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o666)
    with os.fdopen(fd, "w", encoding="utf8", newline="\n") as handle:
        handle.write(text)


def main(argv=None) -> None:
    panel_by_id = {c["id"]: c for c in default_panel()}
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cases", nargs="+", choices=tuple(panel_by_id), default=list(panel_by_id))
    cli.add_argument("--seeds", type=int, nargs="+")
    cli.add_argument("--limit-s", type=int)
    cli.add_argument("--sample-ticks", type=int, default=1)
    cli.add_argument("--mirror", action="store_true", help="also run mirrored matches and verify equivalence")
    cli.add_argument("--rules", type=Path)
    cli.add_argument("--output", type=Path, help="optional new JSON path (refuses existing files or symlinks)")
    args = cli.parse_args(argv)
    try:
        if args.output is not None:
            _check_new_output(args.output)
        cases = [panel_by_id[name] for name in args.cases]
        payload = run_panel(
            cases,
            rules=Rules.load(args.rules),
            sample_ticks=args.sample_ticks,
            mirror=args.mirror,
            limit_s=args.limit_s,
            seeds=args.seeds,
        )
        if args.output is not None:
            _write_new_json(args.output, payload)
        compact = {k: v for k, v in payload.items() if k != "runs"}
        compact["runs"] = [
            {
                "tag": r["tag"],
                "terrain": r["terrain"],
                "end_s": r["end_s"],
                "wall_s": r["wall_s"],
                "reconciliation_ok": r["reconciliation_ok"],
                "subsequent_camps": r["summary"]["subsequent_camps"]["total"],
                "with_delivery": r["summary"]["subsequent_camps"]["with_delivery"],
                "classifications": r["summary"]["subsequent_camps"]["classifications"],
                "illegal_cross_barrier": r["summary"]["return_trips"]["route_integrity"]["illegal_cross_barrier_deliveries"],
                "end_stranded": r["summary"]["return_trips"]["en_route_stranding"]["end_stranded_gatherers"],
            }
            for r in payload["runs"]
        ]
        print(json.dumps(compact, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
