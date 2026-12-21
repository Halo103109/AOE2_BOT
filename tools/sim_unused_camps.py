"""Read-only diagnostics for the gap between committed camps and actual deliveries.

Builds on ``tools.sim_camp_lifetime.CampLifetimeTracker`` and real ``World``
traces without modifying any controller, siting policy, or simulation engine.
For each camp (and specifically each completed camp with zero deliveries),
collects objective, trace-backed evidence across five dimensions:

1. Build-time resources and worker claims (pre-issue snapshot before ``build``).
2. Nearby alternative depots (including ``town_center`` and prior camps).
3. Post-completion adjacent visible resources, builder reassignment, owner
   claims, actual delivery destinations, and other-seat harvesting.
4. Destruction, worker deaths/sheltering, blocking, or physical unreachability.
5. Insufficient time window after completion.

Causal labels are assigned only when strictly supported by observed trace/state
evidence; ambiguous or unconfirmed cases are reported as ``unknown``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import json
from math import dist
from pathlib import Path
from time import perf_counter

from sim import Rules, acceptance, accounting, match
from sim.economy import audit
from sim.rules import digest, integer, number
from sim.run import report as world_report, run as world_run
from tools.sim_camp_lifetime import (
    CAMP_KINDS,
    DEFAULT_MIN_POST_WINDOW_S,
    DEFAULT_REBUILD_RADIUS,
    DELIVERY_REACH,
    CampLifetimeTracker,
    _PosProxy,
    _physically_reachable_depots,
    _plan_known_dropoff,
    _separation_point,
    compare_mirror_diagnostics,
    normalize_diagnostic_for_mirror,
)
from tools.sim_output import write_new_file

SCHEMA = "sim.unused_camps.v1"
BATCH_SCHEMA = "sim.unused_camps.batch.v1"
DEFAULT_CAMP_DISTANCE = 5.0
DEFAULT_CONTEXT_RADIUS = 8.0
DEFAULT_DANGER_RADIUS = 6.0

GAP_CAUSES = (
    "none",
    "alternative_depot_preferred",
    "depleted_during_construction",
    "no_adjacent_resources_at_ready",
    "unreachable_from_adjacent_resources",
    "destroyed_before_delivery",
    "insufficient_time_before_end",
    "worker_death_or_disruption",
    "no_owner_post_ready_claims",
    "unknown",
)

ACCEPTANCE_CASE_INDEX = {
    "open_1v1": 0,
    "coast_112": 1,
    "islands_1v1": 2,
    "ffa3_open": 3,
}


def _round(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


@dataclass(slots=True)
class _WorkerPreState:
    unit_id: int
    owner: int
    kind: str
    pos: tuple[float, float]
    verb: str
    target: int
    cargo: int
    cargo_kind: str


@dataclass(slots=True)
class _CampGapState:
    camp_id: int
    owner: int
    kind: str
    pos: tuple[float, float]
    accepts: tuple[str, ...]
    origin: str
    foundation_tick: int | None = None
    ready_tick: int | None = None
    removed_tick: int | None = None
    removed_reason: str | None = None
    builder_id: int | None = None
    build_context: dict | None = None
    ready_context: dict | None = None
    service_node_ids: set[int] = field(default_factory=set)
    context_node_ids: set[int] = field(default_factory=set)
    builder_first_post_order: dict | None = None
    builder_first_post_delivery: dict | None = None
    builder_died_after_ready: bool = False
    owner_post_ready_claim_workers: set[int] = field(default_factory=set)
    owner_post_ready_claim_events: int = 0
    owner_deliveries_from_service: list[dict] = field(default_factory=list)
    owner_deliveries_from_context: list[dict] = field(default_factory=list)
    other_seat_deliveries_from_service: list[dict] = field(default_factory=list)
    local_worker_deaths: list[dict] = field(default_factory=list)
    local_worker_shelters: list[dict] = field(default_factory=list)
    local_worker_blocked_events: int = 0
    local_worker_stranded_ticks: int = 0
    local_worker_sidestep_events: int = 0
    local_worker_sidestep_positions: dict[int, list[tuple[int, tuple[float, float]]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    local_worker_sidestep_stall_workers: set[int] = field(default_factory=set)
    local_worker_reassigned_before_delivery: list[dict] = field(default_factory=list)
    end_service_nodes: list[dict] | None = None


class UnusedCampTracker:
    """Read-only sidecar observer for camp delivery gaps built on ``CampLifetimeTracker``."""

    def __init__(
        self,
        world,
        *,
        camp_kinds: tuple[str, ...] = CAMP_KINDS,
        sample_ticks: int = 1,
        camp_distance: float = DEFAULT_CAMP_DISTANCE,
        context_radius: float | None = None,
        danger_radius: float = DEFAULT_DANGER_RADIUS,
        rebuild_radius: float = DEFAULT_REBUILD_RADIUS,
        min_post_window_s: float = DEFAULT_MIN_POST_WINDOW_S,
        mode: str = "scenario",
    ):
        if not world.trace:
            raise ValueError("UnusedCampTracker requires World(trace=True)")
        self.lifetime = CampLifetimeTracker(
            world,
            camp_kinds=camp_kinds,
            sample_ticks=sample_ticks,
            rebuild_radius=rebuild_radius,
            min_post_window_s=min_post_window_s,
            mode=mode,
        )
        self.camp_kinds = self.lifetime.camp_kinds
        self.sample_ticks = self.lifetime.sample_ticks
        self.camp_distance = float(number(camp_distance, 0.001))
        self.context_radius = float(
            number(
                max(self.camp_distance + 3.0, DEFAULT_CONTEXT_RADIUS)
                if context_radius is None
                else context_radius,
                self.camp_distance,
            )
        )
        self.danger_radius = float(number(danger_radius, 0.0))
        self.min_post_window_s = self.lifetime.min_post_window_s
        self.hz = world.hz

        self._event_cursor = 0
        self._comp_cache: dict = {}
        self._camps: dict[int, _CampGapState] = {}
        self._active_camps_by_owner: dict[int, list[int]] = defaultdict(list)
        self._builder_to_camps: dict[int, list[int]] = defaultdict(list)

        # Lightweight pre-issue / pre-step worker trackers
        self._pre_issue_workers: dict[int, _WorkerPreState] = {}
        self._worker_active_gather_node: dict[int, int] = {}
        self._worker_cargo_node: dict[int, int] = {}
        self._worker_last_pos: dict[int, tuple[float, float]] = {}
        self._worker_return_start_pos: dict[int, tuple[float, float]] = {}
        self._worker_was_returning: set[int] = set()
        self._unit_meta: dict[int, tuple[int, str, tuple[float, float]]] = {}

        self.observe(world)

    def _spec_for(self, world, owner: int, kind: str):
        return world.players[owner].types.get(kind) or world.rules.types.get(kind)

    def _worker_spec(self, world, owner: int):
        p = world.players[owner]
        if "villager" in p.types:
            return p.types["villager"]
        for spec in p.types.values():
            if not spec.footprint and spec.gathers and spec.medium == "land":
                return spec
        return next(iter(p.types.values()))

    def _completed_land_depots(self, world, owner: int, accepts: set[str]) -> list:
        return [
            u
            for u in world.units.values()
            if u.owner == owner
            and not u.builders_needed
            and not u.inside
            and world.spec(u).medium == "land"
            and bool(accepts & set(world.spec(u).accepts))
        ]

    def before_issue(self, world) -> None:
        """Capture lightweight read-only worker order state immediately before ``world.issue``."""
        snap: dict[int, _WorkerPreState] = {}
        for u in world.units.values():
            spec = world.spec(u)
            if spec.footprint or not spec.gathers or spec.medium != "land":
                continue
            snap[u.id] = _WorkerPreState(
                unit_id=u.id,
                owner=u.owner,
                kind=u.kind,
                pos=u.pos,
                verb=u.order.verb,
                target=u.order.target,
                cargo=u.cargo,
                cargo_kind=u.cargo_kind,
            )
            if u.order.verb == "gather" and u.order.target in world.nodes:
                self._worker_active_gather_node[u.id] = u.order.target
                self._worker_cargo_node[u.id] = u.order.target
            else:
                self._worker_active_gather_node.pop(u.id, None)
                if not u.cargo:
                    self._worker_cargo_node.pop(u.id, None)
            if not u.inside:
                self._worker_last_pos[u.id] = u.pos
        self._pre_issue_workers = snap

    def before_step(self, world) -> None:
        """Capture worker gather targets and return-start positions right before ``world.step``."""
        for u in world.units.values():
            spec = world.spec(u)
            if spec.footprint or not spec.gathers or spec.medium != "land":
                continue
            if u.order.verb == "gather" and u.order.target in world.nodes:
                self._worker_active_gather_node[u.id] = u.order.target
                self._worker_cargo_node[u.id] = u.order.target
                # Also record live post-ready claims on any active camp's service nodes.
                for cid in self._active_camps_by_owner.get(u.owner, ()):
                    st = self._camps[cid]
                    if st.removed_tick is None and u.order.target in st.service_node_ids:
                        if u.id not in st.owner_post_ready_claim_workers:
                            st.owner_post_ready_claim_workers.add(u.id)
            else:
                self._worker_active_gather_node.pop(u.id, None)
                if not u.cargo:
                    self._worker_cargo_node.pop(u.id, None)
            if not u.inside:
                self._worker_last_pos[u.id] = u.pos
                if u.returning and u.id not in self._worker_was_returning:
                    self._worker_return_start_pos[u.id] = u.pos
                    self._worker_was_returning.add(u.id)
                elif not u.returning and u.id in self._worker_was_returning:
                    self._worker_was_returning.discard(u.id)
                    self._worker_return_start_pos.pop(u.id, None)

    def _snapshot_resources_and_depots(
        self,
        world,
        owner: int,
        camp_id: int,
        camp_kind: str,
        camp_pos: tuple[float, float],
        accepts: tuple[str, ...],
        *,
        phase: str,
        builder_id: int | None = None,
    ) -> tuple[dict, set[int], set[int]]:
        p = world.players[owner]
        accepts_set = set(accepts)
        vspec = self._worker_spec(world, owner)
        camp_spec = self._spec_for(world, owner, camp_kind)
        depots = self._completed_land_depots(world, owner, accepts_set)
        alt_depots = [d for d in depots if d.id != camp_id]

        # Claims source: pre-issue snapshot for foundation phase, live world for ready phase.
        owner_claims: dict[int, list[int]] = defaultdict(list)
        other_claims: dict[int, Counter[str]] = defaultdict(Counter)
        if phase == "build" and self._pre_issue_workers:
            for ws in self._pre_issue_workers.values():
                if ws.verb == "gather" and ws.target in world.nodes:
                    if ws.owner == owner:
                        owner_claims[ws.target].append(ws.unit_id)
                    else:
                        rel = "ally" if world.allied(owner, ws.owner) else "enemy"
                        other_claims[ws.target][rel] += 1
        else:
            for u in world.units.values():
                if u.order.verb == "gather" and u.order.target in world.nodes:
                    if u.owner == owner:
                        owner_claims[u.order.target].append(u.id)
                    else:
                        rel = "ally" if world.allied(owner, u.owner) else "enemy"
                        other_claims[u.order.target][rel] += 1

        service_nids: set[int] = set()
        context_nids: set[int] = set()
        resource_rows: list[dict] = []

        for nid, node in world.nodes.items():
            if node.kind not in accepts_set or node.medium != "land":
                continue
            d_camp = dist(camp_pos, node.pos)
            if d_camp > self.context_radius + 1e-9:
                continue
            in_service = d_camp <= self.camp_distance + 1e-9
            context_nids.add(nid)
            if in_service:
                service_nids.add(nid)

            vis = p.resources.get(nid)
            visible_to_owner = vis is not None
            vis_amount = vis[3] if vis is not None else None
            vis_tick = vis[5] if vis is not None else None

            rel_drops = [d for d in depots if node.kind in world.spec(d).accepts]
            rel_alt = [d for d in alt_depots if node.kind in world.spec(d).accepts]
            planned_id, planned_d = _plan_known_dropoff(world, owner, node.pos, vspec, rel_drops)
            planned_kind = world.units[planned_id].kind if planned_id in world.units else None

            camp_sep = _separation_point(node.pos, vspec, camp_pos, camp_spec)
            alt_planned_id, alt_planned_d = _plan_known_dropoff(world, owner, node.pos, vspec, rel_alt)
            best_alt = None
            if rel_alt:
                alt_ranked = sorted(
                    (
                        (
                            _separation_point(node.pos, vspec, dep.pos, world.spec(dep)),
                            dep.id,
                            dep,
                        )
                        for dep in rel_alt
                    ),
                    key=lambda item: (round(item[0], 9), item[1]),
                )
                sep_a, aid, adep = alt_ranked[0]
                best_alt = {
                    "depot_id": aid,
                    "depot_kind": adep.kind,
                    "pos": [round(float(adep.x), 6), round(float(adep.y), 6)],
                    "separation_from_node": round(float(sep_a), 6),
                    "planned_depot_id": alt_planned_id,
                    "planned_route_distance": _round(alt_planned_d),
                }

            camp_reachable = None
            if phase == "ready" and camp_id in world.units:
                reach_ids, _ = _physically_reachable_depots(
                    world, owner, node.pos, vspec, [world.units[camp_id]], self._comp_cache
                )
                camp_reachable = camp_id in reach_ids

            c_list = sorted(owner_claims.get(nid, ()))
            resource_rows.append(
                {
                    "node_id": nid,
                    "kind": node.kind,
                    "pos": [round(float(node.pos[0]), 6), round(float(node.pos[1]), 6)],
                    "dist_to_camp": round(float(d_camp), 6),
                    "within_camp_distance": in_service,
                    "real_amount": node.amount,
                    "visible_to_owner": visible_to_owner,
                    "visible_amount": vis_amount,
                    "visible_tick": vis_tick,
                    "owner_claimant_count": len(c_list),
                    "owner_claimant_ids": c_list,
                    "builder_was_claimant": bool(builder_id is not None and builder_id in c_list),
                    "builder_was_sole_claimant": bool(builder_id is not None and c_list == [builder_id]),
                    "other_seat_claimants": dict(sorted(other_claims.get(nid, Counter()).items())),
                    "camp_separation_from_node": round(float(camp_sep), 6),
                    "planned_dropoff_from_node": {
                        "depot_id": planned_id,
                        "depot_kind": planned_kind,
                        "route_distance": _round(planned_d),
                    },
                    "best_alternative_depot": best_alt,
                    "camp_physically_reachable": camp_reachable,
                }
            )

        resource_rows.sort(key=lambda r: (r["dist_to_camp"], r["pos"][0], r["pos"][1], r["node_id"]))

        alt_summary = [
            {
                "depot_id": dep.id,
                "depot_kind": dep.kind,
                "pos": [round(float(dep.x), 6), round(float(dep.y), 6)],
                "dist_to_camp": round(float(dist(camp_pos, dep.pos)), 6),
            }
            for dep in sorted(alt_depots, key=lambda u: (dist(camp_pos, u.pos), u.id))[:5]
        ]

        enemies_danger = [
            u
            for u in world.units.values()
            if u.id in p.visible
            and not world.allied(owner, u.owner)
            and not u.inside
            and world.spec(u).attack > 0
            and not world.spec(u).gathers
            and dist(camp_pos, u.pos) <= self.danger_radius + 1e-9
        ]

        builder_prior = None
        if phase == "build" and builder_id is not None and builder_id in self._pre_issue_workers:
            bs = self._pre_issue_workers[builder_id]
            t_node = world.nodes.get(bs.target) if bs.verb == "gather" else None
            builder_prior = {
                "builder_id": builder_id,
                "verb": bs.verb,
                "target": bs.target,
                "target_resource_kind": t_node.kind if t_node is not None else None,
                "target_pos": (
                    [round(float(t_node.pos[0]), 6), round(float(t_node.pos[1]), 6)]
                    if t_node is not None
                    else None
                ),
                "target_dist_to_camp": round(float(dist(camp_pos, t_node.pos)), 6) if t_node is not None else None,
                "cargo": bs.cargo,
                "cargo_kind": bs.cargo_kind,
            }

        seat_workers = [
            u
            for u in world.units.values()
            if u.owner == owner and not world.spec(u).footprint and world.spec(u).gathers and world.spec(u).medium == "land"
        ]
        gather_by_res = Counter()
        for u in seat_workers:
            if u.order.verb == "gather" and u.order.target in world.nodes:
                gather_by_res[world.nodes[u.order.target].kind] += 1

        snapshot = {
            "tick": world.tick,
            "s": round(float(world.time), 6),
            "seat_age": p.age,
            "seat_worker_count": len(seat_workers),
            "seat_gatherers_by_resource": dict(sorted(gather_by_res.items())),
            "builder_prior_order": builder_prior,
            "alternative_depots_nearest": alt_summary,
            "visible_enemy_combat_within_danger": len(enemies_danger),
            "service_resources": [r for r in resource_rows if r["within_camp_distance"]],
            "context_only_resources": [r for r in resource_rows if not r["within_camp_distance"]],
        }
        return snapshot, service_nids, context_nids

    def _snapshot_end_service_nodes(self, world, st: _CampGapState) -> list[dict]:
        p = world.players[st.owner]
        rows = []
        for nid in sorted(st.service_node_ids):
            node = world.nodes.get(nid)
            if node is None:
                continue
            vis = p.resources.get(nid)
            rows.append(
                {
                    "node_id": nid,
                    "kind": node.kind,
                    "pos": [round(float(node.pos[0]), 6), round(float(node.pos[1]), 6)],
                    "dist_to_camp": round(float(dist(st.pos, node.pos)), 6),
                    "remaining_amount": node.amount,
                    "visible_remaining": vis[3] if vis is not None else None,
                }
            )
        rows.sort(key=lambda r: (r["dist_to_camp"], r["pos"][0], r["pos"][1], r["node_id"]))
        return rows

    def observe(self, world) -> None:
        """Observe newly emitted world events and delegate lifetime tracking (read-only)."""
        self.lifetime.observe(world)
        events = world.events

        for idx in range(self._event_cursor, len(events)):
            ev = events[idx]
            etype = ev.get("event")
            tick = ev.get("tick", 0)
            actor = ev.get("actor", 0)

            if etype == "spawn":
                owner = ev["owner"]
                kind = ev["kind_name"]
                pos = (float(ev["pos"][0]), float(ev["pos"][1]))
                self._unit_meta[actor] = (owner, kind, pos)
                foundation = bool(ev.get("foundation"))
                if not foundation and kind in self.camp_kinds:
                    spec = self._spec_for(world, owner, kind)
                    accepts = tuple(sorted(spec.accepts)) if spec is not None else ()
                    st = _CampGapState(
                        camp_id=actor,
                        owner=owner,
                        kind=kind,
                        pos=pos,
                        accepts=accepts,
                        origin="initial" if tick == 0 else "direct_spawn",
                        foundation_tick=None,
                        ready_tick=tick,
                    )
                    build_snap, s_nids, c_nids = self._snapshot_resources_and_depots(
                        world, owner, actor, kind, pos, accepts, phase="build"
                    )
                    ready_snap, rs_nids, rc_nids = self._snapshot_resources_and_depots(
                        world, owner, actor, kind, pos, accepts, phase="ready"
                    )
                    st.build_context = build_snap
                    st.ready_context = ready_snap
                    st.service_node_ids = s_nids | rs_nids
                    st.context_node_ids = c_nids | rc_nids
                    self._camps[actor] = st
                    self._active_camps_by_owner[owner].append(actor)

            elif etype == "foundation":
                u = world.units.get(actor)
                meta = self._unit_meta.get(actor)
                owner = u.owner if u is not None else (meta[0] if meta is not None else None)
                kind = u.kind if u is not None else (meta[1] if meta is not None else None)
                pos = u.pos if u is not None else (meta[2] if meta is not None else None)
                if owner is not None and kind in self.camp_kinds and pos is not None:
                    spec = self._spec_for(world, owner, kind)
                    accepts = tuple(sorted(spec.accepts)) if spec is not None else ()
                    builder_id = ev.get("builder")
                    st = _CampGapState(
                        camp_id=actor,
                        owner=owner,
                        kind=kind,
                        pos=(float(pos[0]), float(pos[1])),
                        accepts=accepts,
                        origin="constructed",
                        foundation_tick=tick,
                        builder_id=builder_id,
                    )
                    build_snap, s_nids, c_nids = self._snapshot_resources_and_depots(
                        world, owner, actor, kind, st.pos, accepts, phase="build", builder_id=builder_id
                    )
                    st.build_context = build_snap
                    st.service_node_ids = set(s_nids)
                    st.context_node_ids = set(c_nids)
                    self._camps[actor] = st

            elif etype == "constructed":
                kind = ev["kind_name"]
                if kind in self.camp_kinds:
                    owner = ev["owner"]
                    pos = (float(ev["pos"][0]), float(ev["pos"][1]))
                    st = self._camps.get(actor)
                    if st is None:
                        spec = self._spec_for(world, owner, kind)
                        accepts = tuple(sorted(spec.accepts)) if spec is not None else ()
                        st = _CampGapState(
                            camp_id=actor,
                            owner=owner,
                            kind=kind,
                            pos=pos,
                            accepts=accepts,
                            origin="constructed",
                        )
                        self._camps[actor] = st
                    st.ready_tick = tick
                    ready_snap, rs_nids, rc_nids = self._snapshot_resources_and_depots(
                        world, owner, actor, kind, st.pos, st.accepts, phase="ready", builder_id=st.builder_id
                    )
                    st.ready_context = ready_snap
                    st.service_node_ids |= rs_nids
                    st.context_node_ids |= rc_nids
                    if actor not in self._active_camps_by_owner[owner]:
                        self._active_camps_by_owner[owner].append(actor)
                    if st.builder_id is not None and actor not in self._builder_to_camps[st.builder_id]:
                        self._builder_to_camps[st.builder_id].append(actor)

            elif etype == "accepted":
                verb = ev.get("verb")
                target = ev.get("target")
                owner = ev.get("owner")
                prev_nid = self._worker_active_gather_node.get(actor)
                if prev_nid is not None and owner is not None and (verb != "gather" or target != prev_nid):
                    for cid in self._active_camps_by_owner.get(owner, ()):
                        st = self._camps[cid]
                        if (
                            st.ready_tick is not None
                            and st.removed_tick is None
                            and prev_nid in st.service_node_ids
                            and not any(r["worker_id"] == actor for r in st.owner_deliveries_from_service)
                        ):
                            st.local_worker_reassigned_before_delivery.append(
                                {
                                    "tick": tick,
                                    "s": round(tick / self.hz, 6),
                                    "worker_id": actor,
                                    "prev_node_id": prev_nid,
                                    "new_verb": verb,
                                    "new_target": target,
                                }
                            )
                for cid in self._builder_to_camps.get(actor, ()):
                    st = self._camps[cid]
                    if st.ready_tick is not None and tick >= st.ready_tick and st.builder_first_post_order is None:
                        t_node = world.nodes.get(target) if verb == "gather" else None
                        st.builder_first_post_order = {
                            "tick": tick,
                            "s": round(tick / self.hz, 6),
                            "verb": verb,
                            "target": target,
                            "item": ev.get("item", ""),
                            "target_resource_kind": t_node.kind if t_node is not None else None,
                            "target_in_camp_service": bool(target in st.service_node_ids) if verb == "gather" else False,
                        }
                if verb == "gather" and target in world.nodes and owner is not None:
                    self._worker_active_gather_node[actor] = target
                    self._worker_cargo_node[actor] = target
                    for cid in self._active_camps_by_owner.get(owner, ()):
                        st = self._camps[cid]
                        if st.ready_tick is not None and st.removed_tick is None and target in st.service_node_ids:
                            st.owner_post_ready_claim_workers.add(actor)
                            st.owner_post_ready_claim_events += 1
                elif verb != "gather":
                    self._worker_active_gather_node.pop(actor, None)
                    u_live = world.units.get(actor)
                    if u_live is None or not u_live.cargo:
                        self._worker_cargo_node.pop(actor, None)

            elif etype == "delivery":
                wid = actor
                did = ev["target"]
                res = ev["resource"]
                amt = ev["amount"]
                meta = self._unit_meta.get(wid)
                w_owner = meta[0] if meta is not None else (wid >> 32)
                d_unit = world.units.get(did)
                d_meta = self._unit_meta.get(did)
                d_kind = d_unit.kind if d_unit is not None else (d_meta[1] if d_meta is not None else None)
                d_pos = d_unit.pos if d_unit is not None else (d_meta[2] if d_meta is not None else None)
                nid = self._worker_cargo_node.get(wid) or self._worker_active_gather_node.get(wid)
                standing_pos = self._worker_return_start_pos.get(wid)
                instant_delivery = False
                if standing_pos is None:
                    u_live = world.units.get(wid)
                    standing_pos = u_live.pos if u_live is not None and not u_live.inside else self._worker_last_pos.get(wid)
                    instant_delivery = standing_pos is not None

                for cid in self._builder_to_camps.get(wid, ()):
                    st = self._camps[cid]
                    if st.ready_tick is not None and tick >= st.ready_tick and st.builder_first_post_delivery is None:
                        st.builder_first_post_delivery = {
                            "tick": tick,
                            "s": round(tick / self.hz, 6),
                            "depot_id": did,
                            "depot_kind": d_kind,
                            "resource": res,
                            "amount": amt,
                        }

                if nid is not None:
                    for cid, st in self._camps.items():
                        if st.ready_tick is None or tick < st.ready_tick:
                            continue
                        if st.removed_tick is not None and tick > st.removed_tick:
                            continue
                        in_service = nid in st.service_node_ids
                        in_context = nid in st.context_node_ids
                        if not in_service and not in_context:
                            continue
                        if w_owner == st.owner:
                            vspec = self._worker_spec(world, st.owner)
                            camp_spec = self._spec_for(world, st.owner, st.kind)
                            d_spec = self._spec_for(world, st.owner, d_kind) if d_kind else None
                            sep_camp = (
                                _separation_point(standing_pos, vspec, st.pos, camp_spec)
                                if standing_pos is not None and camp_spec is not None
                                else None
                            )
                            sep_actual = (
                                _separation_point(standing_pos, vspec, d_pos, d_spec)
                                if standing_pos is not None and d_pos is not None and d_spec is not None
                                else None
                            )
                            rec = {
                                "tick": tick,
                                "s": round(tick / self.hz, 6),
                                "worker_id": wid,
                                "node_id": nid,
                                "resource": res,
                                "amount": amt,
                                "depot_id": did,
                                "depot_kind": d_kind,
                                "depot_pos": (
                                    [round(float(d_pos[0]), 6), round(float(d_pos[1]), 6)]
                                    if d_pos is not None
                                    else None
                                ),
                                "standing_pos": (
                                    [round(float(standing_pos[0]), 6), round(float(standing_pos[1]), 6)]
                                    if standing_pos is not None
                                    else None
                                ),
                                "instant_zero_walk": instant_delivery,
                                "sep_to_camp": _round(sep_camp),
                                "sep_to_actual_depot": _round(sep_actual),
                            }
                            if in_service:
                                st.owner_deliveries_from_service.append(rec)
                            else:
                                st.owner_deliveries_from_context.append(rec)
                        elif in_service:
                            rel = "ally" if world.allied(st.owner, w_owner) else "enemy"
                            st.other_seat_deliveries_from_service.append(
                                {
                                    "tick": tick,
                                    "s": round(tick / self.hz, 6),
                                    "seat": w_owner,
                                    "relation": rel,
                                    "node_id": nid,
                                    "resource": res,
                                    "amount": amt,
                                    "depot_id": did,
                                    "depot_kind": d_kind,
                                }
                            )

            elif etype == "boarded":
                nid = self._worker_active_gather_node.get(actor) or self._worker_cargo_node.get(actor)
                meta = self._unit_meta.get(actor)
                owner = meta[0] if meta is not None else (actor >> 32)
                if nid is not None:
                    for cid in self._active_camps_by_owner.get(owner, ()):
                        st = self._camps[cid]
                        if st.ready_tick is not None and st.removed_tick is None and nid in st.service_node_ids:
                            st.local_worker_shelters.append(
                                {"tick": tick, "worker_id": actor, "carrier_id": ev.get("carrier"), "node_id": nid}
                            )

            elif etype == "blocked":
                nid = self._worker_active_gather_node.get(actor) or self._worker_cargo_node.get(actor)
                meta = self._unit_meta.get(actor)
                owner = meta[0] if meta is not None else (actor >> 32)
                if nid is not None:
                    for cid in self._active_camps_by_owner.get(owner, ()):
                        st = self._camps[cid]
                        if st.ready_tick is not None and st.removed_tick is None and nid in st.service_node_ids:
                            st.local_worker_blocked_events += 1

            elif etype == "sidestep":
                nid = self._worker_active_gather_node.get(actor) or self._worker_cargo_node.get(actor)
                meta = self._unit_meta.get(actor)
                owner = meta[0] if meta is not None else (actor >> 32)
                pos_ev = ev.get("pos")
                if nid is not None and pos_ev is not None:
                    pt = (float(pos_ev[0]), float(pos_ev[1]))
                    for cid in self._active_camps_by_owner.get(owner, ()):
                        st = self._camps[cid]
                        if st.ready_tick is not None and st.removed_tick is None and nid in st.service_node_ids:
                            st.local_worker_sidestep_events += 1
                            pts = st.local_worker_sidestep_positions[actor]
                            pts.append((tick, pt))
                            if (
                                len(pts) >= 3
                                and dist(pts[-1][1], pts[-2][1]) < 0.25
                                and dist(pts[-2][1], pts[-3][1]) < 0.25
                            ):
                                st.local_worker_sidestep_stall_workers.add(actor)

            elif etype in ("death", "removed"):
                if actor in self._camps and self._camps[actor].removed_tick is None:
                    st = self._camps[actor]
                    st.removed_tick = tick
                    st.removed_reason = ev.get("reason", etype)
                    st.end_service_nodes = self._snapshot_end_service_nodes(world, st)
                for cid in self._builder_to_camps.get(actor, ()):
                    st = self._camps[cid]
                    if st.ready_tick is not None and tick >= st.ready_tick:
                        st.builder_died_after_ready = True
                nid = self._worker_active_gather_node.get(actor) or self._worker_cargo_node.get(actor)
                meta = self._unit_meta.get(actor)
                owner = meta[0] if meta is not None else (actor >> 32)
                if nid is not None:
                    for cid in self._active_camps_by_owner.get(owner, ()):
                        st = self._camps[cid]
                        if st.ready_tick is not None and st.removed_tick is None and nid in st.service_node_ids:
                            st.local_worker_deaths.append(
                                {"tick": tick, "worker_id": actor, "node_id": nid, "reason": ev.get("reason", etype)}
                            )
                self._worker_active_gather_node.pop(actor, None)
                self._worker_cargo_node.pop(actor, None)
                self._worker_was_returning.discard(actor)
                self._worker_return_start_pos.pop(actor, None)
                self._worker_last_pos.pop(actor, None)

        self._event_cursor = len(events)

        # Keep live worker claims synced even if caller did not call before_step().
        for u in world.units.values():
            spec = world.spec(u)
            if spec.footprint or not spec.gathers or spec.medium != "land":
                continue
            if u.order.verb == "gather" and u.order.target in world.nodes:
                self._worker_active_gather_node[u.id] = u.order.target
                self._worker_cargo_node[u.id] = u.order.target
                for cid in self._active_camps_by_owner.get(u.owner, ()):
                    st = self._camps[cid]
                    if st.ready_tick is not None and st.removed_tick is None and u.order.target in st.service_node_ids:
                        st.owner_post_ready_claim_workers.add(u.id)
            else:
                self._worker_active_gather_node.pop(u.id, None)
                if not u.cargo:
                    self._worker_cargo_node.pop(u.id, None)
            if not u.inside:
                self._worker_last_pos[u.id] = u.pos

        # Also note any currently terrain-stranded workers whose gather node is in an active camp's service zone.
        for wid, trip in self.lifetime._active_trips.items():
            if trip.terrain_stranded_ticks <= 0:
                continue
            nid = self._worker_cargo_node.get(wid) or self._worker_active_gather_node.get(wid)
            if nid is None:
                continue
            for cid in self._active_camps_by_owner.get(trip.owner, ()):
                st = self._camps[cid]
                if st.ready_tick is not None and st.removed_tick is None and nid in st.service_node_ids:
                    st.local_worker_stranded_ticks += 1

    def _diagnose_camp(self, camp_row: dict, st: _CampGapState) -> dict:
        """Assign an evidence-backed gap cause without speculation."""
        has_delivery = camp_row["has_delivery"]
        ready_ctx = st.ready_context or {}
        build_ctx = st.build_context or {}
        build_service = build_ctx.get("service_resources", [])
        ready_service = ready_ctx.get("service_resources", [])
        ready_visible_nonempty = [
            r for r in ready_service if r["visible_to_owner"] and r["real_amount"] > 0
        ]
        build_visible_nonempty = [
            r for r in build_service if r["visible_to_owner"] and r["real_amount"] > 0
        ]
        end_service = st.end_service_nodes or []

        # Aggregate owner deliveries from service nodes by actual target depot.
        by_depot: dict[tuple[int, str], dict] = {}
        for rec in st.owner_deliveries_from_service:
            key = (rec["depot_id"], rec["depot_kind"] or "unknown")
            bucket = by_depot.setdefault(
                key,
                {
                    "depot_id": rec["depot_id"],
                    "depot_kind": rec["depot_kind"],
                    "depot_pos": rec["depot_pos"],
                    "deliveries": 0,
                    "amount": 0,
                    "instant_zero_walk_count": 0,
                    "closer_to_actual_count": 0,
                    "sep_to_actual_values": [],
                    "sep_to_camp_values": [],
                },
            )
            bucket["deliveries"] += 1
            bucket["amount"] += rec["amount"]
            if rec["instant_zero_walk"]:
                bucket["instant_zero_walk_count"] += 1
            sa = rec["sep_to_actual_depot"]
            sc = rec["sep_to_camp"]
            if sa is not None:
                bucket["sep_to_actual_values"].append(sa)
            if sc is not None:
                bucket["sep_to_camp_values"].append(sc)
            if sa is not None and sc is not None and sa <= sc + 1e-6:
                bucket["closer_to_actual_count"] += 1

        owner_depots_out = []
        for (_, _), b in sorted(by_depot.items(), key=lambda kv: (-kv[1]["deliveries"], kv[0][0])):
            sa_vals = b["sep_to_actual_values"]
            sc_vals = b["sep_to_camp_values"]
            owner_depots_out.append(
                {
                    "depot_id": b["depot_id"],
                    "depot_kind": b["depot_kind"],
                    "depot_pos": b["depot_pos"],
                    "deliveries": b["deliveries"],
                    "amount": b["amount"],
                    "instant_zero_walk_count": b["instant_zero_walk_count"],
                    "closer_to_actual_count": b["closer_to_actual_count"],
                    "mean_sep_to_actual_depot": _round(sum(sa_vals) / len(sa_vals)) if sa_vals else None,
                    "mean_sep_to_camp": _round(sum(sc_vals) / len(sc_vals)) if sc_vals else None,
                }
            )

        other_by_rel = Counter()
        other_amt_by_rel = Counter()
        for rec in st.other_seat_deliveries_from_service:
            other_by_rel[rec["relation"]] += 1
            other_amt_by_rel[rec["relation"]] += rec["amount"]

        alt_deliveries = [r for r in st.owner_deliveries_from_service if r["depot_id"] != st.camp_id]
        alt_context_deliveries = [r for r in st.owner_deliveries_from_context if r["depot_id"] != st.camp_id]
        any_reachable_ready = any(r.get("camp_physically_reachable") is True for r in ready_visible_nonempty)
        all_unreachable_ready = bool(ready_visible_nonempty) and all(
            r.get("camp_physically_reachable") is False for r in ready_visible_nonempty
        )

        # Factual contributing observations (always reported honestly, never guessed).
        factors: list[str] = []
        if any(r["builder_was_sole_claimant"] for r in build_service):
            factors.append("builder_was_sole_pre_build_claimant")
        if (
            st.builder_first_post_order is not None
            and st.builder_first_post_order["verb"] == "gather"
            and not st.builder_first_post_order["target_in_camp_service"]
        ):
            factors.append("builder_reassigned_away_from_service_nodes")
        if any(
            r["best_alternative_depot"] is not None
            and r["best_alternative_depot"]["separation_from_node"] <= r["camp_separation_from_node"] + 0.5
            for r in ready_visible_nonempty
        ):
            factors.append("alternative_depot_near_service_node")
        if alt_deliveries:
            factors.append("owner_delivered_service_nodes_to_alternative_depot")
        if other_by_rel.get("ally", 0) > 0:
            factors.append("ally_harvested_service_nodes")
        if other_by_rel.get("enemy", 0) > 0:
            factors.append("enemy_harvested_service_nodes")
        if ready_visible_nonempty and end_service:
            depleted_by_end = sum(
                1
                for r in end_service
                if r["remaining_amount"] == 0
                and any(rr["node_id"] == r["node_id"] and rr["real_amount"] > 0 for rr in ready_visible_nonempty)
            )
            if depleted_by_end > 0:
                factors.append("service_nodes_depleted_after_ready")
        if st.local_worker_deaths:
            factors.append("local_worker_deaths_observed")
        if st.local_worker_shelters:
            factors.append("local_worker_sheltered_observed")
        if st.local_worker_blocked_events > 0 or st.local_worker_stranded_ticks > 0:
            factors.append("local_worker_blocked_or_stranded")
        if st.local_worker_sidestep_stall_workers:
            factors.append("local_worker_sidestep_stalemate")
        if st.local_worker_reassigned_before_delivery:
            factors.append("local_worker_reassigned_before_delivery")
        if ready_ctx.get("visible_enemy_combat_within_danger", 0) > 0:
            factors.append("enemy_combat_near_at_ready")

        lifespan_s = camp_row["lifespan_s"]
        if has_delivery:
            gap_cause = "none"
            confidence = "observed_trace"
        elif not ready_visible_nonempty:
            if alt_context_deliveries:
                gap_cause = "alternative_depot_preferred"
                confidence = "observed_trace"
            elif build_visible_nonempty:
                gap_cause = "depleted_during_construction"
                confidence = "observed_trace"
            else:
                gap_cause = "no_adjacent_resources_at_ready"
                confidence = "observed_trace"
        elif alt_deliveries:
            gap_cause = "alternative_depot_preferred"
            confidence = "observed_trace"
        elif all_unreachable_ready:
            gap_cause = "unreachable_from_adjacent_resources"
            confidence = "observed_trace"
        elif camp_row["removed_tick"] is not None and lifespan_s < self.min_post_window_s - 1e-9:
            gap_cause = "destroyed_before_delivery"
            confidence = "observed_trace"
        elif camp_row["removed_tick"] is None and lifespan_s < self.min_post_window_s - 1e-9:
            gap_cause = "insufficient_time_before_end"
            confidence = "observed_trace"
        elif len(st.owner_post_ready_claim_workers) > 0 and (
            st.local_worker_deaths
            or st.local_worker_shelters
            or st.local_worker_blocked_events > 0
            or st.local_worker_stranded_ticks > 0
            or bool(st.local_worker_sidestep_stall_workers)
        ):
            gap_cause = "worker_death_or_disruption"
            confidence = "observed_trace"
        elif len(st.owner_post_ready_claim_workers) == 0 and any_reachable_ready:
            gap_cause = "no_owner_post_ready_claims"
            confidence = "observed_trace"
        else:
            gap_cause = "unknown"
            confidence = "unknown"

        return {
            "camp_id": camp_row["camp_id"],
            "owner": camp_row["owner"],
            "kind": camp_row["kind"],
            "ordinal": camp_row["ordinal"],
            "is_subsequent": camp_row["is_subsequent"],
            "origin": camp_row["origin"],
            "pos": camp_row["pos"],
            "foundation_tick": camp_row["foundation_tick"],
            "ready_tick": camp_row["ready_tick"],
            "ready_s": camp_row["ready_s"],
            "removed_tick": camp_row["removed_tick"],
            "removed_s": camp_row["removed_s"],
            "removed_reason": camp_row["removed_reason"],
            "lifespan_s": lifespan_s,
            "has_delivery": has_delivery,
            "delivery_count": camp_row["delivery_count"],
            "delivered_total": camp_row["delivered_total"],
            "lifetime_classification": camp_row["classification"],
            "lifetime_reason": camp_row["classification_reason"],
            "gap_cause": gap_cause,
            "confidence": confidence,
            "contributing_factors": factors,
            "build_context": build_ctx,
            "ready_context": ready_ctx,
            "post_ready": {
                "builder_first_order": st.builder_first_post_order,
                "builder_first_delivery": st.builder_first_post_delivery,
                "builder_died_after_ready": st.builder_died_after_ready,
                "owner_claim_worker_count": len(st.owner_post_ready_claim_workers),
                "owner_claim_events": st.owner_post_ready_claim_events,
                "owner_deliveries_from_service_count": len(st.owner_deliveries_from_service),
                "owner_deliveries_from_service_by_depot": owner_depots_out,
                "owner_deliveries_from_context_count": len(st.owner_deliveries_from_context),
                "owner_delivery_samples": st.owner_deliveries_from_service[:3],
                "other_seat_deliveries_by_relation": dict(sorted(other_by_rel.items())),
                "other_seat_delivered_amount_by_relation": dict(sorted(other_amt_by_rel.items())),
                "local_worker_death_count": len(st.local_worker_deaths),
                "local_worker_shelter_count": len(st.local_worker_shelters),
                "local_worker_blocked_events": st.local_worker_blocked_events,
                "local_worker_stranded_ticks": st.local_worker_stranded_ticks,
                "local_worker_sidestep_events": st.local_worker_sidestep_events,
                "local_worker_sidestep_stall_worker_count": len(st.local_worker_sidestep_stall_workers),
                "local_worker_sidestep_stall_worker_ids": sorted(st.local_worker_sidestep_stall_workers),
                "local_worker_reassigned_before_delivery_count": len(st.local_worker_reassigned_before_delivery),
                "local_worker_reassigned_samples": st.local_worker_reassigned_before_delivery[:3],
                "end_service_nodes": end_service,
            },
        }

    def summarize(
        self,
        world,
        *,
        include_used_camps: bool = False,
        initial_checksum: str | None = None,
        final_checksum: str | None = None,
        extra_meta: dict | None = None,
    ) -> dict:
        """Build a pure, read-only, JSON-serializable unused-camp gap report."""
        self.observe(world)
        for st in self._camps.values():
            if st.end_service_nodes is None:
                st.end_service_nodes = self._snapshot_end_service_nodes(world, st)

        life = self.lifetime.summarize(world)
        acct = accounting.summarize(world)
        wrep = world_report(world)

        diagnosed_all: list[dict] = []
        for crow in life["camps"]:
            st = self._camps.get(crow["camp_id"])
            if st is None:
                continue
            diagnosed_all.append(self._diagnose_camp(crow, st))

        unused_rows = [r for r in diagnosed_all if not r["has_delivery"]]
        used_rows = [r for r in diagnosed_all if r["has_delivery"]]
        cause_counts = dict(sorted(Counter(r["gap_cause"] for r in unused_rows).items()))

        result = {
            "schema": SCHEMA,
            "mode": self.lifetime.mode,
            "hz": self.hz,
            "sample_ticks": self.sample_ticks,
            "camp_distance": self.camp_distance,
            "context_radius": self.context_radius,
            "min_post_window_s": self.min_post_window_s,
            "rules_fingerprint": world.rules.fingerprint,
            "match_state": {
                "initial_checksum": initial_checksum,
                "final_checksum": final_checksum,
                "tick": world.tick,
                "seconds": round(float(world.time), 6),
                "status": wrep["status"],
                "winners": list(wrep["winners"]),
                "reason": wrep.get("reason"),
                "events_digest": digest(world.events),
                "event_counts": dict(sorted(wrep["events"].items())),
                "reconciliation": acct["reconciliation"],
            },
            "lifetime_reconciliation": life["reconciliation"],
            "coverage": {
                "all_completed_camps": life["summary"]["all_completed_camps"],
                "unfinished_camp_foundations": life["summary"]["unfinished_camp_foundations"],
                "first_camps": life["summary"]["first_camps"],
                "subsequent_camps": life["summary"]["subsequent_camps"],
                "unused_total": len(unused_rows),
                "unused_first": sum(1 for r in unused_rows if not r["is_subsequent"]),
                "unused_subsequent": sum(1 for r in unused_rows if r["is_subsequent"]),
                "unused_by_kind": {k: sum(1 for r in unused_rows if r["kind"] == k) for k in self.camp_kinds},
                "unused_causes": cause_counts,
                "unknown_count": sum(1 for r in unused_rows if r["gap_cause"] == "unknown"),
            },
            "unused_camps": unused_rows,
            "used_camps_summary": [
                {
                    "camp_id": r["camp_id"],
                    "owner": r["owner"],
                    "kind": r["kind"],
                    "ordinal": r["ordinal"],
                    "pos": r["pos"],
                    "ready_s": r["ready_s"],
                    "removed_s": r["removed_s"],
                    "delivery_count": r["delivery_count"],
                    "delivered_total": r["delivered_total"],
                    "lifetime_classification": r["lifetime_classification"],
                    "service_nodes_at_ready": len((r["ready_context"] or {}).get("service_resources", [])),
                }
                for r in used_rows
            ],
            "lifetime_report": life,
        }
        if include_used_camps:
            result["used_camps_detail"] = used_rows
        if extra_meta:
            result.update(extra_meta)
        return result


def run_unused_camp_diagnostic(
    cfg: match.Match,
    *,
    seed: int = 17,
    rules: Rules | None = None,
    book: dict | Path | None = None,
    reverse: bool = False,
    sample_ticks: int = 1,
    camp_kinds: tuple[str, ...] = CAMP_KINDS,
    include_used_camps: bool = False,
    verify_parity: bool = False,
    min_post_window_s: float = DEFAULT_MIN_POST_WINDOW_S,
) -> tuple[dict, int]:
    """Run ``Match`` unchanged while collecting unused-camp gap evidence.

    Defaults to ``sim.acceptance.inputs()`` (public ``sim/standard.json`` and
    ``sim/combined.json``) when ``rules`` and ``book`` are omitted.
    """
    defaults = acceptance.inputs()
    rules = defaults["rules"] if rules is None else rules
    book_data = defaults["book"] if book is None else match.openings(book)
    camp_dist = float(book_data["tactics"]["camp_distance"])
    danger_r = float(book_data["tactics"]["danger"])

    w, controllers = match.setup(cfg, seed=seed, rules=rules, book=book_data, trace=True, reverse=reverse)
    initial_checksum = w.checksum()
    every = w.ticks(number(cfg.interval, 0.001))
    end = w.limit
    step_sample = integer(sample_ticks, 1)

    tracker = UnusedCampTracker(
        w,
        camp_kinds=camp_kinds,
        sample_ticks=step_sample,
        camp_distance=camp_dist,
        danger_radius=danger_r,
        min_post_window_s=min_post_window_s,
        mode="match",
    )

    while w.outcome is None and w.tick < end:
        views = {slot: w.observe(slot) for slot in sorted(controllers) if not w.players[slot].defeated}
        tracker.before_issue(w)
        actions = {slot: tuple(controllers[slot](view)) for slot, view in views.items()}
        w.issue(actions)
        tracker.observe(w)
        target = min(w.tick + every, end)
        while w.tick < target and w.outcome is None:
            tracker.before_step(w)
            w.step()
            if step_sample == 1 or w.tick % step_sample == 0 or w.outcome is not None or w.tick == end:
                tracker.observe(w)

    audit(w)
    final_checksum = w.checksum()
    parity = None
    if verify_parity:
        w_ref, c_ref = match.setup(cfg, seed=seed, rules=rules, book=book_data, trace=True, reverse=reverse)
        ref_initial = w_ref.checksum()
        ref_res = world_run(w_ref, c_ref, interval=cfg.interval)
        audit(w_ref)
        ref_events_digest = digest(w_ref.events)
        parity = {
            "exact_match": (
                initial_checksum == ref_initial
                and final_checksum == w_ref.checksum()
                and w.tick == w_ref.tick
                and digest(w.events) == ref_events_digest
                and ref_res["status"] == (w.outcome or {}).get("status", "running")
            ),
            "initial_checksum_match": initial_checksum == ref_initial,
            "final_checksum_match": final_checksum == w_ref.checksum(),
            "tick_match": w.tick == w_ref.tick,
            "events_digest_match": digest(w.events) == ref_events_digest,
            "reference_final_checksum": w_ref.checksum(),
            "reference_events_digest": ref_events_digest,
        }

    report = tracker.summarize(
        w,
        include_used_camps=include_used_camps,
        initial_checksum=initial_checksum,
        final_checksum=final_checksum,
        extra_meta={
            "seed": seed,
            "reverse": reverse,
            "terrain": cfg.terrain,
            "teams": list(cfg.teams),
            "strategies": [controllers[k].name for k in sorted(controllers)],
            "openings_sha256": digest(book_data),
            "grid_width": w.grid.width,
            "grid_height": w.grid.height,
            "parity_check": parity,
        },
    )
    return report, w.grid.width


def _unreflected_point(pt: list[float] | None, width: int) -> list[float] | None:
    if pt is None:
        return None
    return [round(float(width - pt[0]), 6), round(float(pt[1]), 6)]


def normalize_unused_report_for_mirror(report: dict, width: int, reverse: bool) -> dict:
    """Un-reflect spatial coordinates so forward and mirrored unused-camp reports can be compared."""
    out = json.loads(json.dumps(report, allow_nan=False))
    out.pop("reverse", None)
    out.pop("parity_check", None)
    if "match_state" in out:
        out["match_state"].pop("initial_checksum", None)
        out["match_state"].pop("final_checksum", None)
        out["match_state"].pop("events_digest", None)
    if "lifetime_report" in out:
        out["lifetime_report"] = normalize_diagnostic_for_mirror(out["lifetime_report"], width, reverse)

    def _norm_resource_list(rows: list[dict]) -> list[dict]:
        for r in rows:
            if reverse:
                r["pos"] = _unreflected_point(r["pos"], width)
                if r.get("best_alternative_depot"):
                    r["best_alternative_depot"]["pos"] = _unreflected_point(
                        r["best_alternative_depot"]["pos"], width
                    )
            r.pop("node_id", None)
        rows.sort(key=lambda r: (r["dist_to_camp"], r["pos"][0], r["pos"][1], r["kind"]))
        return rows

    def _norm_camp_gap(row: dict) -> None:
        if reverse:
            row["pos"] = _unreflected_point(row["pos"], width)
        for ctx_key in ("build_context", "ready_context"):
            ctx = row.get(ctx_key)
            if not ctx:
                continue
            if reverse:
                for dep in ctx.get("alternative_depots_nearest", ()):
                    dep["pos"] = _unreflected_point(dep["pos"], width)
                bp = ctx.get("builder_prior_order")
                if bp and bp.get("target_pos") is not None:
                    bp["target_pos"] = _unreflected_point(bp["target_pos"], width)
            if ctx.get("builder_prior_order") is not None:
                ctx["builder_prior_order"].pop("target", None)
            _norm_resource_list(ctx.get("service_resources", []))
            _norm_resource_list(ctx.get("context_only_resources", []))
        post = row.get("post_ready") or {}
        if post.get("builder_first_order") is not None:
            post["builder_first_order"].pop("target", None)
        for dep in post.get("owner_deliveries_from_service_by_depot", ()):
            if reverse:
                dep["depot_pos"] = _unreflected_point(dep["depot_pos"], width)
        for sample in post.get("owner_delivery_samples", ()):
            sample.pop("node_id", None)
            if reverse:
                sample["depot_pos"] = _unreflected_point(sample["depot_pos"], width)
                sample["standing_pos"] = _unreflected_point(sample["standing_pos"], width)
        for sample in post.get("local_worker_reassigned_samples", ()):
            sample.pop("prev_node_id", None)
            sample.pop("new_target", None)
        end_nodes = post.get("end_service_nodes", [])
        for r in end_nodes:
            r.pop("node_id", None)
            if reverse:
                r["pos"] = _unreflected_point(r["pos"], width)
        end_nodes.sort(key=lambda r: (r["dist_to_camp"], r["pos"][0], r["pos"][1], r["kind"]))

    for row in out.get("unused_camps", ()):
        _norm_camp_gap(row)
    for row in out.get("used_camps_detail", ()):
        _norm_camp_gap(row)
    for row in out.get("used_camps_summary", ()):
        if reverse:
            row["pos"] = _unreflected_point(row["pos"], width)
    return out


def compare_mirror_unused_reports(forward: dict, mirrored: dict, width: int, *, tol: float = 1e-6) -> dict:
    """Compare forward and mirrored unused-camp gap reports after spatial un-reflection."""
    a = normalize_unused_report_for_mirror(forward, width, False)
    b = normalize_unused_report_for_mirror(mirrored, width, True)
    life_cmp = compare_mirror_diagnostics(forward["lifetime_report"], mirrored["lifetime_report"], width, tol=tol)
    a.pop("lifetime_report", None)
    b.pop("lifetime_report", None)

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

    walk("unused_report", a, b)
    return {
        "exact_match": len(diffs) == 0 and life_cmp["exact_match"],
        "gap_diff_count": len(diffs),
        "lifetime_diff_count": life_cmp["diff_count"],
        "first_diffs": (diffs + life_cmp["first_diffs"])[:10],
    }


def acceptance_case_match(case_name: str, seconds: int = 4200) -> match.Match:
    """Return one of the public ``sim.acceptance.skirmishes(seconds)`` cases by name."""
    if case_name not in ACCEPTANCE_CASE_INDEX:
        raise ValueError(f"unknown acceptance case: {case_name!r}")
    skirmishes = list(acceptance.skirmishes(seconds))
    return skirmishes[ACCEPTANCE_CASE_INDEX[case_name]]


def run_batch(
    *,
    cases: list[str] | None = None,
    seeds: list[int] | None = None,
    seconds: int = 4200,
    rules: Rules | None = None,
    book: dict | Path | None = None,
    sample_ticks: int = 1,
    mirror: bool = False,
    verify_parity: bool = False,
    include_used_camps: bool = False,
) -> dict:
    """Run bounded single-process unused-camp diagnostics across selected cases and seeds."""
    defaults = acceptance.inputs()
    rules = defaults["rules"] if rules is None else rules
    book_data = defaults["book"] if book is None else match.openings(book)
    selected_cases = list(cases or ("coast_112", "ffa3_open"))
    selected_seeds = list(seeds or (17,))

    t_all = perf_counter()
    runs = []
    mirror_checks = {}
    for case_name in selected_cases:
        cfg = acceptance_case_match(case_name, seconds=seconds)
        for seed in selected_seeds:
            t0 = perf_counter()
            fwd, width = run_unused_camp_diagnostic(
                cfg,
                seed=seed,
                rules=rules,
                book=book_data,
                reverse=False,
                sample_ticks=sample_ticks,
                include_used_camps=include_used_camps,
                verify_parity=verify_parity,
            )
            wall_s = round(perf_counter() - t0, 3)
            tag = f"{case_name}:s{seed}"
            entry = {
                "tag": tag,
                "case": case_name,
                "seed": seed,
                "wall_s": wall_s,
                "report": fwd,
            }
            if mirror:
                t1 = perf_counter()
                rev, _ = run_unused_camp_diagnostic(
                    cfg,
                    seed=seed,
                    rules=rules,
                    book=book_data,
                    reverse=True,
                    sample_ticks=sample_ticks,
                    include_used_camps=include_used_camps,
                    verify_parity=False,
                )
                cmp = compare_mirror_unused_reports(fwd, rev, width)
                mirror_checks[tag] = cmp
                entry["mirror_wall_s"] = round(perf_counter() - t1, 3)
                entry["mirror"] = cmp
                entry["mirror_match_state"] = rev["match_state"]
            runs.append(entry)

    all_unused = [c for r in runs for c in r["report"]["unused_camps"]]
    return {
        "schema": BATCH_SCHEMA,
        "rules_fingerprint": rules.fingerprint,
        "openings_sha256": digest(book_data),
        "seconds": seconds,
        "sample_ticks": sample_ticks,
        "mirror_checked": mirror,
        "parity_checked": verify_parity,
        "all_reconciled": all(
            r["report"]["match_state"]["reconciliation"]["ok"]
            and r["report"]["lifetime_reconciliation"]["ok"]
            for r in runs
        ),
        "all_parity_match": (
            all(r["report"]["parity_check"]["exact_match"] for r in runs) if verify_parity else None
        ),
        "all_mirrors_match": all(v["exact_match"] for v in mirror_checks.values()) if mirror else None,
        "wall_total_s": round(perf_counter() - t_all, 3),
        "run_count": len(runs),
        "aggregate": {
            "completed_camps": sum(r["report"]["coverage"]["all_completed_camps"] for r in runs),
            "unfinished_camp_foundations": sum(
                r["report"]["coverage"]["unfinished_camp_foundations"] for r in runs
            ),
            "unused_total": len(all_unused),
            "unused_first": sum(1 for c in all_unused if not c["is_subsequent"]),
            "unused_subsequent": sum(1 for c in all_unused if c["is_subsequent"]),
            "unused_causes": dict(sorted(Counter(c["gap_cause"] for c in all_unused).items())),
            "unknown_count": sum(1 for c in all_unused if c["gap_cause"] == "unknown"),
        },
        "mirror_checks": mirror_checks,
        "runs": runs,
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
    write_new_file(path, text)


def _compact_run(entry: dict) -> dict:
    rep = entry["report"]
    out = {
        "tag": entry["tag"],
        "case": entry["case"],
        "seed": entry["seed"],
        "wall_s": entry["wall_s"],
        "terrain": rep["terrain"],
        "teams": rep["teams"],
        "strategies": rep["strategies"],
        "status": rep["match_state"]["status"],
        "winners": rep["match_state"]["winners"],
        "tick": rep["match_state"]["tick"],
        "seconds": rep["match_state"]["seconds"],
        "final_checksum": rep["match_state"]["final_checksum"],
        "events_digest": rep["match_state"]["events_digest"],
        "reconciliation_ok": (
            rep["match_state"]["reconciliation"]["ok"] and rep["lifetime_reconciliation"]["ok"]
        ),
        "coverage": rep["coverage"],
        "unused_camps": [
            {
                "camp_id": c["camp_id"],
                "owner": c["owner"],
                "kind": c["kind"],
                "ordinal": c["ordinal"],
                "pos": c["pos"],
                "ready_s": c["ready_s"],
                "removed_s": c["removed_s"],
                "lifespan_s": c["lifespan_s"],
                "gap_cause": c["gap_cause"],
                "confidence": c["confidence"],
                "contributing_factors": c["contributing_factors"],
                "owner_deliveries_from_service_by_depot": c["post_ready"]["owner_deliveries_from_service_by_depot"],
                "other_seat_deliveries_by_relation": c["post_ready"]["other_seat_deliveries_by_relation"],
            }
            for c in rep["unused_camps"]
        ],
    }
    if rep.get("parity_check") is not None:
        out["parity_check"] = rep["parity_check"]
    if "mirror" in entry:
        out["mirror"] = entry["mirror"]
    return out


def main(argv=None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--cases",
        nargs="+",
        choices=tuple(ACCEPTANCE_CASE_INDEX),
        default=["coast_112", "ffa3_open"],
    )
    cli.add_argument("--seeds", type=int, nargs="+", default=[17])
    cli.add_argument("--seconds", type=int, default=4200)
    cli.add_argument("--sample-ticks", type=int, default=1)
    cli.add_argument("--rules", type=Path, help="rules JSON path (defaults to public sim/standard.json)")
    cli.add_argument("--openings", type=Path, help="openings JSON path (defaults to public sim/combined.json)")
    cli.add_argument("--mirror", action="store_true", help="also run reverse=True and verify mirror symmetry")
    cli.add_argument(
        "--verify-parity",
        action="store_true",
        help="also run uninstrumented baseline match to verify exact final checksum and events digest",
    )
    cli.add_argument(
        "--include-used-camps",
        action="store_true",
        help="include full gap context for used camps as counterexamples in --output",
    )
    cli.add_argument("--output", type=Path, help="optional new JSON path (refuses existing files or symlinks)")
    args = cli.parse_args(argv)
    try:
        if args.output is not None:
            _check_new_output(args.output)
        if args.seconds < 1 or any(s < 0 for s in args.seeds):
            raise ValueError("seconds must be positive and seeds must be nonnegative")
        defaults = acceptance.inputs()
        rules = defaults["rules"] if args.rules is None else Rules.load(args.rules)
        book = defaults["book"] if args.openings is None else match.openings(args.openings)
        payload = run_batch(
            cases=args.cases,
            seeds=args.seeds,
            seconds=args.seconds,
            rules=rules,
            book=book,
            sample_ticks=args.sample_ticks,
            mirror=args.mirror,
            verify_parity=args.verify_parity,
            include_used_camps=args.include_used_camps,
        )
        if args.output is not None:
            _write_new_json(args.output, payload)
        compact = {k: v for k, v in payload.items() if k != "runs"}
        compact["runs"] = [_compact_run(r) for r in payload["runs"]]
        print(json.dumps(compact, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
