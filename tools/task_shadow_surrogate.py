"""Public offline short surrogate scenarios for Stage 2 PER/XS read-only shadow bypass.

This module exercises ``tools/task_host_adapter.py`` (and unmodified ``tools/task_model.py``)
against the public fixed ``sim`` rules (``reference.json``) and unmodified
``tools/command_control.py``.

Strict boundaries:
- Paired Off vs Shadow runs on identical initial rules, map, units, base controller, and
  seed MUST produce bit-for-bit identical real worlds, base orders, resource ledgers, and
  tick-by-tick trajectories.
- Every shadow candidate logged in ``ShadowJournal.shadow_candidates`` is explicitly marked
  ``executed_on_host=False`` and ``execution_stage="shadow_candidate_only"``.
- Does NOT touch ``training/loop``, frozen studies, ``sim`` gitlink, or real PER/XS
  production packages, and does NOT launch AoE2 DE or claim live host verification.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.util import find_spec
import json
from math import hypot
from typing import Any, Callable, Sequence

from sim import Order, Rules, Slot, View, World
from sim.economy import audit
from sim.map import Grid
from tools.command_control import CommandControl
from tools.task_host_adapter import (
    ADAPTER_SCHEMA_VERSION,
    CorrelationStatus,
    HostRawSnapshot,
    ObservationSource,
    RawContactSample,
    RawGroupSlotSample,
    RawOwnUnitSample,
    RawThreatSample,
    ReadbackEvidence,
    ReadbackSourceKind,
    ShadowBypassSession,
    build_host_capability_report,
    inspect_readonly_per_xs_fragment,
)
from tools.task_model import (
    DecisionKind,
    EvaluationContext,
    EvaluationDecision,
    EventKind,
    Goal,
    InterruptCause,
    LeaseKind,
    LeaseState,
    PlanCandidate,
    TaskConfig,
    TaskEvent,
    TaskProposalRequest,
    TaskState,
    TransitionKind,
    UnitOrderSpec,
    canonical_digest,
)

DEFENSES = frozenset(("town_center", "castle", "tower"))


def _producer_kinds(rules: Rules) -> frozenset[str]:
    return frozenset(v.producer for v in (*rules.types.values(), *rules.techs.values()))


def _to_unit_order_spec(order: Order) -> UnitOrderSpec:
    return UnitOrderSpec(
        unit_id=int(order.actor),
        verb=str(order.verb),
        target_id=int(order.target),
        point=(
            (float(order.point[0]), float(order.point[1]))
            if order.point is not None
            else None
        ),
        item=str(order.item),
    )


def snapshot_from_view(
    match_id: str,
    view: View,
    rules: Rules,
    *,
    tick_override: int | None = None,
    time_ms_override: int | None = None,
    group_slots: Sequence[RawGroupSlotSample] = (),
    unit_group_map: dict[int, int] | None = None,
    unit_unknown_overrides: dict[int, Sequence[str]] | None = None,
    unit_path_blocked: dict[int, bool] | None = None,
    active_hazards: Sequence[str] = (),
    cleared_causes: Sequence[str] = (),
) -> HostRawSnapshot:
    """Project ONE seat's public ``sim.View`` into a seat-local ``HostRawSnapshot``.

    Never reads ``World.units``, referee state, or another seat's view. Explicitly tags
    missing native host channels in ``unknown_fields``.
    """
    producers = _producer_kinds(rules)
    tick = view.tick if tick_override is None else tick_override
    time_ms = (tick * 1000 // view.hz) if time_ms_override is None else time_ms_override

    frame_unknown: list[str] = ["real_per_xs_execution_receipt"]
    if not hasattr(view, "threats"):
        frame_unknown.append("host_threat_channel")
    if not hasattr(view, "warnings"):
        frame_unknown.append("host_warning_channel")
    if not hasattr(view, "activity"):
        frame_unknown.append("host_activity_channel")

    u_groups = unit_group_map or {}
    u_unknowns = unit_unknown_overrides or {}
    u_blocked = unit_path_blocked or {}

    own_samples: list[RawOwnUnitSample] = []
    for u in view.own:
        extra_u = tuple(u_unknowns.get(u.id, ()))
        order_verb = None if "order_verb" in extra_u else str(u.order.verb)
        order_target = None if "order_target" in extra_u else int(u.order.target)
        queue_val = None if "queue" in extra_u else tuple(u.queue)
        own_samples.append(RawOwnUnitSample(
            unit_id=u.id,
            kind=u.kind,
            pos=(float(u.pos[0]), float(u.pos[1])),
            hp=float(u.hp),
            max_hp=float(rules.types[u.kind].hp),
            finished=bool(u.finished),
            inside=bool(u.inside),
            is_producer=bool(rules.types[u.kind].footprint) and (u.kind in producers),
            order_verb=order_verb,
            order_target=order_target,
            order_point=(
                (float(u.order.point[0]), float(u.order.point[1]))
                if u.order.point is not None
                else None
            ),
            order_item=str(u.order.item),
            queue=queue_val,
            group_slot=u_groups.get(u.id),
            path_blocked_flag=u_blocked.get(u.id),
            source=ObservationSource.OFFLINE_SIMULATOR_SURROGATE,
            unknown_fields=extra_u,
        ))

    contact_samples: list[RawContactSample] = []
    for visible_flag, contacts in ((True, view.visible), (False, view.memory)):
        for c in contacts:
            spec = rules.types[c.kind]
            is_def = (c.kind in DEFENSES) and (spec.attack > 0) and bool(c.finished)
            contact_samples.append(RawContactSample(
                contact_id=c.id,
                owner=c.owner,
                kind=c.kind,
                pos=(float(c.pos[0]), float(c.pos[1])),
                visible=visible_flag,
                finished=bool(c.finished),
                hp=(float(c.hp) if visible_flag and getattr(c, "hp", None) is not None else None),
                is_defense_hazard=is_def,
                threat_radius=(float(spec.reach) + float(spec.footprint) / 2.0) if is_def else None,
                source=ObservationSource.OFFLINE_SIMULATOR_SURROGATE,
                unknown_fields=("enemy_garrison", "enemy_techs"),
            ))

    threat_samples: list[RawThreatSample] = []
    for th in getattr(view, "threats", ()):
        th_tick, sender, source_kind, _target_kind, _pos, own_id = th
        threat_samples.append(RawThreatSample(
            tick=int(th_tick),
            victim_unit_id=int(own_id) if own_id is not None else None,
            attacker_seat=(int(sender) if isinstance(sender, int) and sender >= 0 else None),
            attacker_kind=(str(source_kind) if source_kind else None),
            source=ObservationSource.OFFLINE_SIMULATOR_SURROGATE,
        ))

    return HostRawSnapshot(
        match_id=match_id,
        seat=view.owner,
        tick=tick,
        hz=view.hz,
        time_ms=time_ms,
        own_units=tuple(own_samples),
        contacts=tuple(contact_samples),
        group_slots=tuple(group_slots),
        threats=tuple(threat_samples),
        allies=tuple(view.allies),
        stock=tuple(int(x) for x in view.stock),
        pop=int(view.pop),
        pop_limit=int(view.limit),
        active_hazards=tuple(active_hazards),
        cleared_causes=tuple(cleared_causes),
        source=ObservationSource.OFFLINE_SIMULATOR_SURROGATE,
        unknown_fields=tuple(frame_unknown),
    )


def world_state_fingerprint(world: World) -> dict[str, Any]:
    """Deterministic referee fingerprint used ONLY to assert Off vs Shadow world parity."""
    units_rows: list[dict[str, Any]] = []
    players_rows: dict[str, Any] = {}
    for seat, p in sorted(world.players.items()):
        v = world.observe(seat)
        players_rows[str(seat)] = {
            "stock": [int(x) for x in v.stock],
            "pop": int(v.pop),
            "limit": int(v.limit),
            "totals": {k: [int(x) for x in val] for k, val in sorted(p.totals.items())},
        }
        for u in sorted(v.own, key=lambda x: x.id):
            units_rows.append({
                "id": int(u.id),
                "owner": int(seat),
                "kind": str(u.kind),
                "pos": [round(float(u.pos[0]), 6), round(float(u.pos[1]), 6)],
                "hp": round(float(u.hp), 6),
                "finished": bool(u.finished),
                "inside": int(u.inside) if isinstance(u.inside, int) else bool(u.inside),
                "order": [
                    str(u.order.verb),
                    int(u.order.target),
                    [round(float(u.order.point[0]), 6), round(float(u.order.point[1]), 6)]
                    if u.order.point is not None else None,
                    str(u.order.item),
                ],
                "queue": list(u.queue),
            })
    return {
        "tick": int(world.tick),
        "checksum": world.checksum(),
        "counts": {k: int(v) for k, v in sorted(world.counts.items())},
        "units": units_rows,
        "players": players_rows,
    }


def _issue_base_orders(
    world: World,
    orders_by_seat: dict[int, list[Order]],
    orders_log: list[dict[str, Any]],
) -> tuple[tuple[int, int, str], ...]:
    """Issue real base-controller orders and record them in the parity trace."""
    serialized = {
        str(seat): [_to_unit_order_spec(o).to_dict() for o in seq]
        for seat, seq in sorted(orders_by_seat.items())
    }
    orders_log.append({"tick": int(world.tick), "orders": serialized})
    if not orders_by_seat:
        return ()
    return tuple(world.issue(orders_by_seat))


class ShadowReferenceEvaluator:
    """Reference pluggable evaluator for shadow scenarios (NO fixed tactical weights).

    Demonstrates that events ONLY trigger re-evaluation:
    - ``UNDER_ATTACK`` without defense hazard or blockage -> ``CONTINUE`` (no hardcoded retreat!).
    - Visible defense hazard or route blockage -> ``INTERRUPT_PAUSE`` (or optional unexecuted
      ``ADJUST`` candidate when configured), then blocks unsafe replay while paused, then
      abandons or yields to base.
    - ``TARGET_NOT_VISIBLE`` -> ``YIELD_TO_BASE``.
    """

    def __init__(
        self,
        *,
        propose_unexecuted_adjust_on_block: bool = False,
        attempt_illegal_replay_once: bool = False,
        abandon_after_blocked_checks: int | None = 2,
    ) -> None:
        self.propose_unexecuted_adjust_on_block = propose_unexecuted_adjust_on_block
        self.attempt_illegal_replay_once = attempt_illegal_replay_once
        self.abandon_after_blocked_checks = abandon_after_blocked_checks
        self.under_attack_continues = 0
        self.hazard_pauses = 0
        self.block_evaluations = 0
        self.target_invisible_yields = 0
        self.illegal_replay_attempted = False
        self.blocked_resume_checks = 0
        self.unexecuted_adjust_emitted = False

    def evaluate(self, ctx: EvaluationContext) -> EvaluationDecision:
        obs = ctx.observation
        task = ctx.task
        unit = obs.own_unit(task.unit_ids[0])
        if unit is None:
            return EvaluationDecision(kind=DecisionKind.YIELD_TO_BASE, reason="unit_missing")

        if ctx.is_resume_attempt:
            if not ctx.cause_cleared:
                self.blocked_resume_checks += 1
                if self.attempt_illegal_replay_once and not self.illegal_replay_attempted:
                    self.illegal_replay_attempted = True
                    old_target = ctx.goal.target_contact_id or 0
                    return EvaluationDecision(
                        kind=DecisionKind.RESUME,
                        candidate=PlanCandidate(
                            plan_id=task.plan_id,
                            plan_signature=task.suspended_plan_signature or task.plan_signature,
                            orders=(UnitOrderSpec(unit.unit_id, "attack", target_id=old_target),),
                            route_tag=task.suspended_route_tag or task.route_tag,
                            route_safe=True,
                        ),
                        compared_plan_ids=(task.plan_id, "abandon"),
                        reason="probe_illegal_old_replay",
                    )
                if (
                    self.abandon_after_blocked_checks is not None
                    and self.blocked_resume_checks >= self.abandon_after_blocked_checks
                ):
                    return EvaluationDecision(
                        kind=DecisionKind.ABANDON,
                        reason="blockage_unresolved",
                    )
                return EvaluationDecision(kind=DecisionKind.CONTINUE, reason="wait_for_clearance")
            return EvaluationDecision(kind=DecisionKind.YIELD_TO_BASE, reason="cleared_yield_in_shadow")

        kinds = {e.kind for e in ctx.trigger_events}
        unit_hazard_key = f"route_hazard:defense:unit:{unit.unit_id}"
        has_defense_hazard = (
            EventKind.HAZARD_DETECTED in kinds
            or unit_hazard_key in obs.active_hazards
            or "route_hazard:defense" in obs.active_hazards
        )
        if has_defense_hazard:
            self.hazard_pauses += 1
            ev0 = next((e for e in ctx.trigger_events if e.kind == EventKind.HAZARD_DETECTED), None)
            cause_key = (
                ev0.cause_key
                if ev0 is not None
                else (unit_hazard_key if unit_hazard_key in obs.active_hazards else "route_hazard:defense")
            )
            return EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause(
                    cause_key=cause_key,
                    event_kind=EventKind.HAZARD_DETECTED,
                    event_id=ev0.event_id if ev0 is not None else f"haz:{obs.tick}",
                    detected_tick=obs.tick,
                    summary="visible enemy defense within threat radius",
                    hazardous_route_tag=task.route_tag,
                ),
                reason="defense_hazard_detected",
            )

        if EventKind.ROUTE_BLOCKED in kinds or EventKind.PROGRESS_STALLED in kinds:
            self.block_evaluations += 1
            if self.propose_unexecuted_adjust_on_block and not self.unexecuted_adjust_emitted:
                self.unexecuted_adjust_emitted = True
                return EvaluationDecision(
                    kind=DecisionKind.ADJUST,
                    candidate=PlanCandidate(
                        plan_id="shadow_detour_candidate",
                        orders=(UnitOrderSpec(unit.unit_id, "move", point=(unit.pos[0], max(1.0, unit.pos[1] - 4.0))),),
                        route_tag="route_detour_candidate",
                        route_safe=True,
                    ),
                    reason="shadow_detour_on_block",
                )
            ev0 = ctx.trigger_events[0] if ctx.trigger_events else None
            return EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause(
                    cause_key=ev0.cause_key if ev0 is not None else f"route_blocked:unit:{unit.unit_id}",
                    event_kind=ev0.kind if ev0 is not None else EventKind.ROUTE_BLOCKED,
                    event_id=ev0.event_id if ev0 is not None else f"blk:{obs.tick}",
                    detected_tick=obs.tick,
                    summary="observable route blockage or stalled progress",
                    hazardous_route_tag=task.route_tag,
                ),
                reason="route_blocked_pause",
            )

        if EventKind.TARGET_NOT_VISIBLE in kinds:
            self.target_invisible_yields += 1
            return EvaluationDecision(
                kind=DecisionKind.YIELD_TO_BASE,
                reason="target_not_visible_yield",
            )

        if EventKind.UNDER_ATTACK in kinds:
            self.under_attack_continues += 1
            return EvaluationDecision(
                kind=DecisionKind.CONTINUE,
                progress_metric=float(obs.tick),
                reason="under_attack_favorable_continue_no_retreat",
            )

        return EvaluationDecision(
            kind=DecisionKind.CONTINUE,
            progress_metric=float(obs.tick),
            reason="continue_observed_plan",
        )


@dataclass(frozen=True, slots=True)
class ShadowSurrogateReport:
    scenario: str
    passed: bool
    parity: dict[str, Any]
    summary: dict[str, Any]


def _run_paired(
    runner: Callable[[bool], tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one scenario twice (shadow_enabled=False vs True) and verify exact parity."""
    off_trace, _ = runner(False)
    on_trace, shadow_meta = runner(True)

    world_identical = off_trace["final_world"] == on_trace["final_world"]
    orders_identical = off_trace["base_orders"] == on_trace["base_orders"]
    ledger_identical = (
        off_trace["final_world"]["players"] == on_trace["final_world"]["players"]
        and off_trace["final_world"]["counts"] == on_trace["final_world"]["counts"]
    )
    trajectory_identical = off_trace["trajectory"] == on_trace["trajectory"]

    parity = {
        "world_identical": world_identical,
        "orders_identical": orders_identical,
        "ledger_identical": ledger_identical,
        "trajectory_identical": trajectory_identical,
        "all_identical": world_identical and orders_identical and ledger_identical and trajectory_identical,
        "ticks_recorded": len(off_trace["trajectory"]),
        "off_final_digest": canonical_digest(off_trace),
        "shadow_final_digest": canonical_digest(on_trace),
    }
    return parity, shadow_meta


def _find_visible_contact_near(
    view: View,
    *,
    kind: str,
    near: tuple[float, float],
    max_dist: float = 1.5,
) -> int:
    """Locate a seat-visible contact handle strictly from seat-local View (never referee IDs)."""
    for c in view.visible:
        if c.owner not in view.allies and c.kind == kind:
            if hypot(float(c.pos[0]) - near[0], float(c.pos[1]) - near[1]) <= max_dist:
                return int(c.id)
    raise ValueError(f"expected visible enemy {kind!r} near {near}")


def run_visible_threat_and_no_hardcoded_retreat(
    rules: Rules | None = None, *, seed: int = 11
) -> ShadowSurrogateReport:
    """Scenario 1: Isolated villager hit -> CONTINUE (no retreat); visible tower -> PAUSE shadow."""
    rules = rules or Rules.load()
    match_id = f"shadow-threat-{seed}"

    def _run(shadow_enabled: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        world = World(
            Grid.plain(44, 26),
            [Slot(2, team=1, age=3, stock=(100, 0, 0, 0)), Slot(7, team=2, age=3)],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=20.0,
        )
        # Squad 1 (slot 1): knight fighting an isolated guard villager (no defense threat -> CONTINUE)
        k_duel = world.spawn(2, "knight", (10.0, 6.0))
        v_guard = world.spawn(7, "villager", (11.3, 6.0))
        # Squad 2 (slot 2): knight approaching bait near visible enemy tower (threat -> PAUSE)
        k_raid = world.spawn(2, "knight", (12.0, 18.0))
        scout = world.spawn(2, "scout", (19.0, 21.0))
        v_bait = world.spawn(7, "villager", (19.0, 18.0))
        world.spawn(7, "tower", (24.0, 18.0))

        base_orders_log: list[dict[str, Any]] = []
        trajectory: list[str] = []
        v2_0 = world.observe(2)
        c_guard = _find_visible_contact_near(v2_0, kind="villager", near=(11.3, 6.0))
        c_bait = _find_visible_contact_near(v2_0, kind="villager", near=(19.0, 18.0))

        k_duel_ord = Order(k_duel, "attack", c_guard)
        k_raid_ord = Order(k_raid, "attack", c_bait)
        scout_ord = Order(scout, "guard")
        _issue_base_orders(
            world,
            {2: [k_duel_ord, k_raid_ord, scout_ord], 7: [Order(v_guard, "guard"), Order(v_bait, "idle")]},
            base_orders_log,
        )
        trajectory.append(world.checksum())

        session = None
        evaluator = None
        t_duel_id = t_raid_id = None
        if shadow_enabled:
            evaluator = ShadowReferenceEvaluator(abandon_after_blocked_checks=None)
            session = ShadowBypassSession(
                match_id,
                2,
                task_config=TaskConfig(event_debounce_ticks=1),
                evaluator=evaluator,
                max_readback_delay_ticks=2,
            )
            gmap = {k_duel: 1, k_raid: 2}
            snap0 = snapshot_from_view(match_id, v2_0, rules, unit_group_map=gmap)
            rep0 = session.observe_step(snap0, auto_correlate_frame=False)
            session.register_goal(Goal("g-duel", match_id, 2, "duel", target_contact_id=c_guard, preferred_units=(k_duel,)))
            session.register_goal(Goal("g-raid", match_id, 2, "raid", target_contact_id=c_bait, preferred_units=(k_raid,)))
            o1 = session.propose_observed_base_task(
                TaskProposalRequest(
                    "g-duel", "shadow_duel", (k_duel,), LeaseKind.SQUAD,
                    PlanCandidate("duel_direct", (_to_unit_order_spec(k_duel_ord),), route_tag="duel"),
                    lease_ttl_ticks=60, commitment_ticks=6,
                ),
                rep0.frame,
                base_orders=(_to_unit_order_spec(k_duel_ord),),
            )
            o2 = session.propose_observed_base_task(
                TaskProposalRequest(
                    "g-raid", "shadow_raid", (k_raid,), LeaseKind.SQUAD,
                    PlanCandidate("raid_direct", (_to_unit_order_spec(k_raid_ord),), route_tag="raid"),
                    lease_ttl_ticks=60, commitment_ticks=6,
                ),
                rep0.frame,
                base_orders=(_to_unit_order_spec(k_raid_ord),),
            )
            assert o1.accepted and o2.accepted and o1.task and o2.task
            t_duel_id, t_raid_id = o1.task.task_id, o2.task.task_id

        for _ in range(28):
            world.step()
            trajectory.append(world.checksum())
            if shadow_enabled and session is not None:
                v2 = world.observe(2)
                snap = snapshot_from_view(match_id, v2, rules, unit_group_map={k_duel: 1, k_raid: 2})
                session.observe_step(snap)

        audit(world)
        trace = {
            "final_world": world_state_fingerprint(world),
            "base_orders": base_orders_log,
            "trajectory": trajectory,
        }
        meta: dict[str, Any] = {}
        if shadow_enabled and session is not None and evaluator is not None:
            session.journal.verify_separation_invariants()
            t_duel = session.machine.get_task(t_duel_id)
            t_raid = session.machine.get_task(t_raid_id)
            duel_corr = session.journal.correlate(match_id=match_id, seat=2, unit_id=k_duel, unit_generation=1)
            raid_corr = session.journal.correlate(match_id=match_id, seat=2, unit_id=k_raid, unit_generation=1)
            duel_under_attack = sum(
                1 for e in duel_corr["events"] if e["kind"] == EventKind.UNDER_ATTACK.value
            )
            duel_hazards = sum(
                1 for e in duel_corr["events"] if e["kind"] == EventKind.HAZARD_DETECTED.value
            )
            raid_hazards = sum(
                1 for e in raid_corr["events"] if e["kind"] == EventKind.HAZARD_DETECTED.value
            )
            proven_count = sum(
                1 for r in session.journal.readback_correlations
                if r["status"] == CorrelationStatus.PROVEN_EFFECTIVE.value
            )
            real_source_count = sum(
                1 for r in session.journal.readback_correlations
                if r["source_kind"] == ReadbackSourceKind.REAL_HOST_READBACK.value
            )
            meta = {
                "duel_under_attack_events": duel_under_attack,
                "duel_hazard_events": duel_hazards,
                "raid_hazard_events": raid_hazards,
                "duel_villager_killed": v_guard not in world.units,
                "duel_knight_survived": k_duel in world.units,
                "duel_task_state": t_duel.state.value if t_duel else None,
                "raid_task_state": t_raid.state.value if t_raid else None,
                "duel_events": len(duel_corr["events"]),
                "raid_events": len(raid_corr["events"]),
                "base_orders_logged": len(session.journal.base_actual_orders),
                "shadow_candidates_logged": len(session.journal.shadow_candidates),
                "all_shadow_unexecuted": all(
                    r["executed_on_host"] is False for r in session.journal.shadow_candidates
                ),
                "proven_base_readbacks": proven_count,
                "real_host_readback_records": real_source_count,
            }
        return trace, meta

    parity, meta = _run_paired(_run)
    passed = (
        parity["all_identical"]
        and meta["duel_under_attack_events"] >= 1
        and meta["duel_hazard_events"] == 0
        and meta["raid_hazard_events"] >= 1
        and meta["duel_villager_killed"]
        and meta["duel_knight_survived"]
        and meta["duel_task_state"] == TaskState.OUT_OF_CONTROL.value
        and meta["raid_task_state"] == TaskState.OUT_OF_CONTROL.value
        and meta["proven_base_readbacks"] == 0
        and meta["real_host_readback_records"] == 0
        and meta["all_shadow_unexecuted"]
    )
    return ShadowSurrogateReport("visible_threat_and_no_hardcoded_retreat", passed, parity, meta)


def run_task_blocked_and_progress_stalled(
    rules: Rules | None = None, *, seed: int = 11
) -> ShadowSurrogateReport:
    """Scenario 2: Physical barrier blocks knight -> ROUTE_BLOCKED & PROGRESS_STALLED -> pause/block replay/abandon + unexecuted adjust."""
    rules = rules or Rules.load()
    match_id = f"shadow-blocked-{seed}"

    def _make_walled_grid() -> Grid:
        rows = []
        for y in range(20):
            row = list("." * 32)
            row[16] = "#"
            rows.append("".join(row))
        return Grid(rows)

    def _run(shadow_enabled: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        world = World(
            _make_walled_grid(),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=20.0,
        )
        # Knight on left of solid '#' barrier ordered to attack visible enemy on right side!
        k1 = world.spawn(2, "knight", (14.5, 10.0))
        k2 = world.spawn(2, "knight", (14.5, 6.0))
        v1 = world.spawn(7, "villager", (18.5, 10.0))
        v2 = world.spawn(7, "villager", (18.5, 6.0))

        base_orders_log: list[dict[str, Any]] = []
        trajectory: list[str] = []
        v2_0 = world.observe(2)
        c1 = _find_visible_contact_near(v2_0, kind="villager", near=(18.5, 10.0))
        c2 = _find_visible_contact_near(v2_0, kind="villager", near=(18.5, 6.0))
        o1_sim = Order(k1, "attack", c1)
        o2_sim = Order(k2, "attack", c2)
        _issue_base_orders(
            world,
            {2: [o1_sim, o2_sim], 7: [Order(v1, "idle"), Order(v2, "idle")]},
            base_orders_log,
        )
        trajectory.append(world.checksum())

        session = None
        ev_pause = None
        ev_adjust = None
        t1_id = t2_id = None
        if shadow_enabled:
            ev_pause = ShadowReferenceEvaluator(
                attempt_illegal_replay_once=True, abandon_after_blocked_checks=2
            )
            ev_adjust = ShadowReferenceEvaluator(propose_unexecuted_adjust_on_block=True)
            session = ShadowBypassSession(
                match_id,
                2,
                task_config=TaskConfig(event_debounce_ticks=1, receipt_timeout_ticks=2),
                evaluator=ev_pause,
                max_readback_delay_ticks=2,
                route_blocked_ticks=3,
                progress_stall_ticks=5,
            )
            snap0 = snapshot_from_view(match_id, v2_0, rules, unit_group_map={k1: 3, k2: 4})
            rep0 = session.observe_step(snap0, auto_correlate_frame=False)
            session.register_goal(Goal("g-blk-1", match_id, 2, "raid", target_contact_id=c1, preferred_units=(k1,)))
            session.register_goal(Goal("g-blk-2", match_id, 2, "raid", target_contact_id=c2, preferred_units=(k2,)))
            r1 = session.propose_observed_base_task(
                TaskProposalRequest(
                    "g-blk-1", "shadow_blk_1", (k1,), LeaseKind.SQUAD,
                    PlanCandidate("blk_direct_1", (_to_unit_order_spec(o1_sim),), route_tag="wall_direct"),
                    lease_ttl_ticks=60,
                ),
                rep0.frame,
                base_orders=(_to_unit_order_spec(o1_sim),),
            )
            r2 = session.propose_shadow_candidate(
                TaskProposalRequest(
                    "g-blk-2", "shadow_blk_2", (k2,), LeaseKind.SQUAD,
                    PlanCandidate("blk_direct_2", (_to_unit_order_spec(o2_sim),), route_tag="wall_direct_2"),
                    lease_ttl_ticks=60,
                ),
                rep0.frame,
            )
            assert r1.accepted and r2.accepted and r1.task and r2.task
            t1_id, t2_id = r1.task.task_id, r2.task.task_id

        route_blocked_seen = False
        stalled_seen = False

        for step_idx in range(24):
            world.step()
            trajectory.append(world.checksum())
            if shadow_enabled and session is not None:
                v2_now = world.observe(2)
                snap = snapshot_from_view(match_id, v2_now, rules, unit_group_map={k1: 3, k2: 4})
                rep = session.observe_step(snap)
                if any(e.event.kind == EventKind.ROUTE_BLOCKED for e in rep.events):
                    route_blocked_seen = True
                if any(e.event.kind == EventKind.PROGRESS_STALLED for e in rep.events):
                    stalled_seen = True

        audit(world)
        trace = {
            "final_world": world_state_fingerprint(world),
            "base_orders": base_orders_log,
            "trajectory": trajectory,
        }
        meta: dict[str, Any] = {}
        if shadow_enabled and session is not None:
            session.journal.verify_separation_invariants()
            t1 = session.machine.get_task(t1_id)
            t2 = session.machine.get_task(t2_id)
            unexec_corrs = [
                r for r in session.journal.readback_correlations
                if r["reason"] == "shadow_candidate_not_executed_on_host"
            ]
            proven_count = sum(
                1 for r in session.journal.readback_correlations
                if r["status"] == CorrelationStatus.PROVEN_EFFECTIVE.value
            )
            meta = {
                "route_blocked_seen": route_blocked_seen,
                "stalled_seen": stalled_seen,
                "t1_final_state": t1.state.value if t1 else None,
                "t2_final_state": t2.state.value if t2 else None,
                "unexecuted_shadow_correlations": len(unexec_corrs),
                "proven_base_readbacks": proven_count,
                "all_shadow_unexecuted": all(
                    r["executed_on_host"] is False for r in session.journal.shadow_candidates
                ),
            }
        return trace, meta

    parity, meta = _run_paired(_run)
    passed = (
        parity["all_identical"]
        and meta["route_blocked_seen"]
        and meta["stalled_seen"]
        and meta["t1_final_state"] == TaskState.OUT_OF_CONTROL.value
        and meta["unexecuted_shadow_correlations"] >= 1
        and meta["t2_final_state"] == TaskState.OUT_OF_CONTROL.value
        and meta["proven_base_readbacks"] == 0
        and meta["all_shadow_unexecuted"]
    )
    return ShadowSurrogateReport("task_blocked_and_progress_stalled", passed, parity, meta)


def run_target_not_visible(
    rules: Rules | None = None, *, seed: int = 11
) -> ShadowSurrogateReport:
    """Scenario 3: Fast enemy scout flees into fog -> TARGET_NOT_VISIBLE without hidden coordinates."""
    rules = rules or Rules.load()
    match_id = f"shadow-invisible-{seed}"

    def _run(shadow_enabled: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        world = World(
            Grid.plain(56, 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=20.0,
        )
        knight = world.spawn(2, "knight", (12.0, 12.0))
        fast_scout = world.spawn(7, "scout", (18.2, 12.0))

        base_orders_log: list[dict[str, Any]] = []
        trajectory: list[str] = []
        v2_0 = world.observe(2)
        c_scout = _find_visible_contact_near(v2_0, kind="scout", near=(18.2, 12.0))
        k_ord = Order(knight, "attack", c_scout)
        _issue_base_orders(
            world,
            {2: [k_ord], 7: [Order(fast_scout, "move", point=(52.0, 12.0))]},
            base_orders_log,
        )
        trajectory.append(world.checksum())

        session = None
        evaluator = None
        tid = None
        if shadow_enabled:
            evaluator = ShadowReferenceEvaluator(abandon_after_blocked_checks=None)
            session = ShadowBypassSession(
                match_id,
                2,
                task_config=TaskConfig(event_debounce_ticks=1),
                evaluator=evaluator,
            )
            snap0 = snapshot_from_view(match_id, v2_0, rules, unit_group_map={knight: 5})
            rep0 = session.observe_step(snap0, auto_correlate_frame=False)
            session.register_goal(Goal("g-chase", match_id, 2, "raid", target_contact_id=c_scout, preferred_units=(knight,)))
            out = session.propose_observed_base_task(
                TaskProposalRequest(
                    "g-chase", "shadow_chase", (knight,), LeaseKind.SQUAD,
                    PlanCandidate("chase_direct", (_to_unit_order_spec(k_ord),), route_tag="direct"),
                    lease_ttl_ticks=80,
                ),
                rep0.frame,
                base_orders=(_to_unit_order_spec(k_ord),),
            )
            assert out.accepted and out.task
            tid = out.task.task_id

        not_vis_event_seen = False
        unknown_target_fields_marked = False
        for _ in range(44):
            world.step()
            trajectory.append(world.checksum())
            if shadow_enabled and session is not None:
                v2 = world.observe(2)
                snap = snapshot_from_view(match_id, v2, rules, unit_group_map={knight: 5})
                rep = session.observe_step(snap)
                for ae in rep.events:
                    if ae.event.kind == EventKind.TARGET_NOT_VISIBLE:
                        not_vis_event_seen = True
                        if "target_live_pos" in ae.unknown_fields:
                            unknown_target_fields_marked = True

        audit(world)
        trace = {
            "final_world": world_state_fingerprint(world),
            "base_orders": base_orders_log,
            "trajectory": trajectory,
        }
        meta: dict[str, Any] = {}
        if shadow_enabled and session is not None and evaluator is not None:
            session.journal.verify_separation_invariants()
            t = session.machine.get_task(tid)
            proven_count = sum(
                1 for r in session.journal.readback_correlations
                if r["status"] == CorrelationStatus.PROVEN_EFFECTIVE.value
            )
            meta = {
                "not_vis_event_seen": not_vis_event_seen,
                "unknown_target_fields_marked": unknown_target_fields_marked,
                "task_state": t.state.value if t else None,
                "proven_base_readbacks": proven_count,
                "all_shadow_unexecuted": all(
                    r["executed_on_host"] is False for r in session.journal.shadow_candidates
                ),
            }
        return trace, meta

    parity, meta = _run_paired(_run)
    passed = (
        parity["all_identical"]
        and meta["not_vis_event_seen"]
        and meta["unknown_target_fields_marked"]
        and meta["task_state"] == TaskState.OUT_OF_CONTROL.value
        and meta["proven_base_readbacks"] == 0
        and meta["all_shadow_unexecuted"]
    )
    return ShadowSurrogateReport("target_not_visible", passed, parity, meta)


def run_unit_death_and_group_slot_reuse(
    rules: Rules | None = None, *, seed: int = 11
) -> ShadowSurrogateReport:
    """Scenario 4: Unit A in group slot 6 dies -> invalidated; Unit B reuses slot 6 -> gen 2, stale readback rejected."""
    rules = rules or Rules.load()
    match_id = f"shadow-death-reuse-{seed}"

    def _run(shadow_enabled: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        world = World(
            Grid.plain(44, 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=20.0,
        )
        # Weak archer A in group slot 6 sent right next to garrisoned TC -> dies quickly!
        unit_a = world.spawn(2, "archer", (18.0, 12.0))
        unit_b = world.spawn(2, "knight", (8.0, 12.0))
        tc = world.spawn(7, "town_center", (21.0, 12.0), garrison=8)

        base_orders_log: list[dict[str, Any]] = []
        trajectory: list[str] = []
        v2_0 = world.observe(2)
        c_tc = _find_visible_contact_near(v2_0, kind="town_center", near=(21.0, 12.0))
        ord_a = Order(unit_a, "attack", c_tc)
        _issue_base_orders(
            world,
            {2: [ord_a, Order(unit_b, "guard")], 7: [Order(tc, "guard")]},
            base_orders_log,
        )
        trajectory.append(world.checksum())

        session = None
        tid_a = tid_b = None
        lease_a_id = lease_a_gseq = None
        slot_reused_tick = None
        stale_readback_rejected = False

        if shadow_enabled:
            session = ShadowBypassSession(
                match_id,
                2,
                task_config=TaskConfig(event_debounce_ticks=0, receipt_timeout_ticks=20),
                max_readback_delay_ticks=20,
            )
            snap0 = snapshot_from_view(
                match_id, v2_0, rules,
                group_slots=(RawGroupSlotSample(group_slot=6, member_unit_ids=(unit_a,)),),
            )
            rep0 = session.observe_step(snap0, auto_correlate_frame=False)
            session.register_goal(Goal("g-a", match_id, 2, "raid", target_contact_id=c_tc, preferred_units=(unit_a,)))
            session.register_goal(Goal("g-b", match_id, 2, "escort", preferred_units=(unit_b,)))
            oa = session.propose_observed_base_task(
                TaskProposalRequest(
                    "g-a", "shadow_slot6_gen1", (unit_a,), LeaseKind.SQUAD,
                    PlanCandidate("attack_tc", (_to_unit_order_spec(ord_a),), route_tag="direct"),
                    lease_ttl_ticks=60,
                ),
                rep0.frame,
                base_orders=(_to_unit_order_spec(ord_a),),
            )
            assert oa.accepted and oa.task and oa.lease
            tid_a = oa.task.task_id
            lease_a_id, lease_a_gseq = oa.lease.lease_id, oa.lease.grant_seq

        ord_b_issued = False
        for step_idx in range(36):
            world.step()
            trajectory.append(world.checksum())
            a_alive = unit_a in world.units
            if not a_alive and not ord_b_issued:
                ord_b_issued = True
                ord_b = Order(unit_b, "move", point=(12.0, 12.0))
                _issue_base_orders(world, {2: [ord_b]}, base_orders_log)
            if shadow_enabled and session is not None:
                v2 = world.observe(2)
                if a_alive:
                    gslots = (RawGroupSlotSample(group_slot=6, member_unit_ids=(unit_a,)),)
                else:
                    # Group slot 6 reused for Unit B after Unit A died!
                    gslots = (RawGroupSlotSample(group_slot=6, member_unit_ids=(unit_b,)),)
                snap = snapshot_from_view(match_id, v2, rules, group_slots=gslots)

                extra_rbs = ()
                if not a_alive and slot_reused_tick is not None and not stale_readback_rejected:
                    # Inject stale readback referencing retired (unit_a, gen=1) / (slot=6, gen=1)!
                    extra_rbs = (ReadbackEvidence(
                        readback_id=f"stale-rb-a-{step_idx}",
                        source_kind=ReadbackSourceKind.REAL_HOST_READBACK,
                        match_id=match_id,
                        match_generation=session.match_generation,
                        seat=2,
                        tick=snap.tick,
                        unit_id=unit_a,
                        unit_generation=1,
                        group_slot=6,
                        group_generation=1,
                        lease_id=lease_a_id,
                        lease_grant_seq=lease_a_gseq,
                        command_seq=1,
                        observed_order=_to_unit_order_spec(ord_a),
                    ),)

                rep = session.observe_step(snap, extra_readbacks=extra_rbs)
                if extra_rbs and any(
                    r.readback_id == extra_rbs[0].readback_id
                    and r.status == CorrelationStatus.UNKNOWN
                    for r in rep.readback_correlations
                ):
                    stale_readback_rejected = True

                if not a_alive and slot_reused_tick is None:
                    slot_reused_tick = snap.tick
                    ob_spec = UnitOrderSpec(unit_b, "move", point=(12.0, 12.0))
                    ob = session.propose_observed_base_task(
                        TaskProposalRequest(
                            "g-b", "shadow_slot6_gen2", (unit_b,), LeaseKind.SQUAD,
                            PlanCandidate("move_b", (ob_spec,), route_tag="safe"),
                            lease_ttl_ticks=60,
                        ),
                        rep.frame,
                        base_orders=(ob_spec,),
                    )
                    assert ob.accepted and ob.task
                    tid_b = ob.task.task_id

        audit(world)
        trace = {
            "final_world": world_state_fingerprint(world),
            "base_orders": base_orders_log,
            "trajectory": trajectory,
        }
        meta: dict[str, Any] = {}
        if shadow_enabled and session is not None:
            session.journal.verify_separation_invariants()
            ta = session.machine.get_task(tid_a)
            tb = session.machine.get_task(tid_b) if tid_b else None
            g6 = session.tracker.group_track(6)
            ua = session.tracker.unit_track(unit_a)
            slot6_gen1 = session.journal.correlate(match_id=match_id, seat=2, group_slot=6, group_generation=1)
            slot6_gen2 = session.journal.correlate(match_id=match_id, seat=2, group_slot=6, group_generation=2)
            proven_count = sum(
                1 for r in session.journal.readback_correlations
                if r["status"] == CorrelationStatus.PROVEN_EFFECTIVE.value
            )
            meta = {
                "unit_a_alive_in_tracker": ua.alive if ua else None,
                "task_a_state": ta.state.value if ta else None,
                "task_b_state": tb.state.value if tb else None,
                "group_slot_6_final_gen": g6.group_generation if g6 else None,
                "stale_readback_rejected": stale_readback_rejected,
                "slot6_gen1_base_orders": len(slot6_gen1["base_actual_orders"]),
                "slot6_gen2_base_orders": len(slot6_gen2["base_actual_orders"]),
                "proven_base_readbacks": proven_count,
                "all_shadow_unexecuted": all(
                    r["executed_on_host"] is False for r in session.journal.shadow_candidates
                ),
            }
        return trace, meta

    parity, meta = _run_paired(_run)
    passed = (
        parity["all_identical"]
        and meta["unit_a_alive_in_tracker"] is False
        and meta["task_a_state"] == TaskState.INVALIDATED.value
        and meta["group_slot_6_final_gen"] == 2
        and meta["task_b_state"] in (TaskState.PROPOSED.value, TaskState.OUT_OF_CONTROL.value)
        and meta["stale_readback_rejected"]
        and meta["slot6_gen1_base_orders"] == 1
        and meta["slot6_gen2_base_orders"] == 1
        and meta["proven_base_readbacks"] == 0
        and meta["all_shadow_unexecuted"]
    )
    return ShadowSurrogateReport("unit_death_and_group_slot_reuse", passed, parity, meta)


def run_contention_and_non_preemption(
    rules: Rules | None = None, *, seed: int = 11
) -> ShadowSurrogateReport:
    """Scenario 5: Same-tick squad contention & UNKNOWN_HOLD queue contention never preempt."""
    rules = rules or Rules.load()
    match_id = f"shadow-contention-{seed}"

    def _run(shadow_enabled: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        world = World(
            Grid.plain(36, 24),
            [Slot(2, team=1, age=3, stock=(200, 0, 0, 0)), Slot(7, team=2, age=3)],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=15.0,
        )
        tc = world.spawn(2, "town_center", (8.0, 12.0))
        knight = world.spawn(2, "knight", (13.0, 12.0))
        world.spawn(7, "villager", (20.0, 12.0))
        bus = CommandControl(world)
        base_sq = bus.grant(2, "base_squad", [knight], kind="squad", ttl=40)
        base_q = bus.grant(2, "base_eco", [tc], kind="queue", ttl=40)

        base_orders_log: list[dict[str, Any]] = []
        trajectory: list[str] = []
        v2_0 = world.observe(2)
        k_ord = Order(knight, "move", point=(16.0, 12.0))
        q_ord = Order(tc, "train", item="villager")
        bus.send(base_sq, 1, [k_ord], observed_tick=v2_0.tick)
        bus.send(base_q, 1, [q_ord], observed_tick=v2_0.tick)
        base_orders_log.append({
            "tick": int(world.tick),
            "orders": {"2": [_to_unit_order_spec(k_ord).to_dict(), _to_unit_order_spec(q_ord).to_dict()]},
        })
        trajectory.append(world.checksum())

        session = None
        sq_loser_reason = ""
        q_unknown_loser_reason = ""
        offline_release_rejected = False
        q_after_offline_release_reason = ""
        q1_lease_id = q1_grant_seq = None

        if shadow_enabled:
            session = ShadowBypassSession(
                match_id,
                2,
                task_config=TaskConfig(receipt_timeout_ticks=2),
                max_readback_delay_ticks=2,
            )
            snap0 = snapshot_from_view(match_id, v2_0, rules)
            rep0 = session.observe_step(snap0, auto_correlate_frame=False)
            session.register_goal(Goal("g-sq-a", match_id, 2, "raid", preferred_units=(knight,)))
            session.register_goal(Goal("g-sq-b", match_id, 2, "escort", preferred_units=(knight,)))
            session.register_goal(Goal("g-q-1", match_id, 2, "eco_1", lease_kind=LeaseKind.QUEUE, preferred_units=(tc,)))
            session.register_goal(Goal("g-q-2", match_id, 2, "eco_2", lease_kind=LeaseKind.QUEUE, preferred_units=(tc,)))

            sq_a = session.propose_observed_base_task(
                TaskProposalRequest(
                    "g-sq-a", "shadow_sq_a", (knight,), LeaseKind.SQUAD,
                    PlanCandidate("move_a", (_to_unit_order_spec(k_ord),)),
                ),
                rep0.frame,
                base_orders=(_to_unit_order_spec(k_ord),),
            )
            sq_b = session.propose_shadow_candidate(
                TaskProposalRequest(
                    "g-sq-b", "shadow_sq_b", (knight,), LeaseKind.SQUAD,
                    PlanCandidate("move_b", (UnitOrderSpec(knight, "move", point=(10.0, 12.0)),)),
                ),
                rep0.frame,
            )
            assert sq_a.accepted and not sq_b.accepted
            sq_loser_reason = sq_b.reason

            # Shadow candidate on TC (unexecuted, never dispatched -> times out to UNKNOWN_HOLD)
            q1 = session.propose_shadow_candidate(
                TaskProposalRequest(
                    "g-q-1", "shadow_q1", (tc,), LeaseKind.QUEUE,
                    PlanCandidate("train_q1", (UnitOrderSpec(tc, "train", item="villager"),)),
                ),
                rep0.frame,
            )
            assert q1.accepted and q1.lease
            q1_lease_id, q1_grant_seq = q1.lease.lease_id, q1.lease.grant_seq

        for step_idx in range(6):
            bus.step()
            trajectory.append(world.checksum())
            if shadow_enabled and session is not None:
                v2 = world.observe(2)
                snap = snapshot_from_view(match_id, v2, rules)
                extra_rbs = ()
                if step_idx == 2:
                    # Explicit host release readback ONLY after testing UNKNOWN_HOLD denial on step 1
                    extra_rbs = (ReadbackEvidence(
                        readback_id="rb-q1-release",
                        source_kind=ReadbackSourceKind.REAL_HOST_READBACK,
                        match_id=match_id,
                        match_generation=session.match_generation,
                        seat=2,
                        tick=snap.tick,
                        unit_id=tc,
                        unit_generation=1,
                        lease_id=q1_lease_id,
                        lease_grant_seq=q1_grant_seq,
                        explicit_release_reason="preserve_queue",
                    ),)
                rep = session.observe_step(snap, extra_readbacks=extra_rbs)
                if step_idx == 1:
                    # q1 timed out to UNKNOWN_HOLD -> competing q2 MUST be denied without preemption!
                    q2_denied = session.propose_shadow_candidate(
                        TaskProposalRequest(
                            "g-q-2", "shadow_q2", (tc,), LeaseKind.QUEUE,
                            PlanCandidate("train_q2", (UnitOrderSpec(tc, "train", item="villager"),)),
                        ),
                        rep.frame,
                    )
                    q_unknown_loser_reason = q2_denied.reason
                elif step_idx == 2:
                    offline_release_rejected = any(
                        r.readback_id == "rb-q1-release"
                        and r.status == CorrelationStatus.UNKNOWN
                        and r.reason == "host_cannot_prove_real_execution"
                        for r in rep.readback_correlations
                    )
                    q2_still_denied = session.propose_shadow_candidate(
                        TaskProposalRequest(
                            "g-q-2", "shadow_q2", (tc,), LeaseKind.QUEUE,
                            PlanCandidate("train_q2_after", (UnitOrderSpec(tc, "train", item="villager"),)),
                        ),
                        rep.frame,
                    )
                    q_after_offline_release_reason = q2_still_denied.reason

        audit(world)
        trace = {
            "final_world": world_state_fingerprint(world),
            "base_orders": base_orders_log,
            "trajectory": trajectory,
        }
        meta: dict[str, Any] = {}
        if shadow_enabled and session is not None:
            session.journal.verify_separation_invariants()
            proven_count = sum(
                1 for r in session.journal.readback_correlations
                if r["status"] == CorrelationStatus.PROVEN_EFFECTIVE.value
            )
            meta = {
                "sq_loser_reason": sq_loser_reason,
                "q_unknown_loser_reason": q_unknown_loser_reason,
                "offline_release_rejected": offline_release_rejected,
                "q_after_offline_release_reason": q_after_offline_release_reason,
                "base_owner_unchanged": bus.owner(2, knight) is base_sq and bus.owner(2, tc) is base_q,
                "proven_base_readbacks": proven_count,
                "all_shadow_unexecuted": all(
                    r["executed_on_host"] is False for r in session.journal.shadow_candidates
                ),
            }
        return trace, meta

    parity, meta = _run_paired(_run)
    passed = (
        parity["all_identical"]
        and meta["sq_loser_reason"] == "lease_denied:unit_already_owned"
        and meta["q_unknown_loser_reason"] == "lease_denied:unknown_hold"
        and meta["offline_release_rejected"]
        and meta["q_after_offline_release_reason"] == "lease_denied:unknown_hold"
        and meta["base_owner_unchanged"]
        and meta["proven_base_readbacks"] == 0
        and meta["all_shadow_unexecuted"]
    )
    return ShadowSurrogateReport("contention_and_non_preemption", passed, parity, meta)


def run_readback_anomalies_delayed_missing_duplicate_unproven(
    rules: Rules | None = None, *, seed: int = 11
) -> ShadowSurrogateReport:
    """Scenario 6: Delayed (valid) vs missing/duplicate/unknown-field/rule-only/xs-ack/sync-surrogate readbacks."""
    rules = rules or Rules.load()
    match_id = f"shadow-readbacks-{seed}"

    def _run(shadow_enabled: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        world = World(
            Grid.plain(40, 24),
            [Slot(2, team=1, age=3, stock=(150, 0, 0, 0)), Slot(7, team=2, age=3)],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=15.0,
        )
        k_delayed = world.spawn(2, "knight", (10.0, 8.0))
        k_missing = world.spawn(2, "knight", (10.0, 12.0))
        k_dup = world.spawn(2, "knight", (10.0, 16.0))
        k_unproven = world.spawn(2, "knight", (10.0, 20.0))
        world.spawn(7, "villager", (30.0, 12.0))

        base_orders_log: list[dict[str, Any]] = []
        trajectory: list[str] = []
        v2_0 = world.observe(2)
        ord_delayed = Order(k_delayed, "move", point=(18.0, 8.0))
        ord_missing = Order(k_missing, "move", point=(18.0, 12.0))
        ord_dup = Order(k_dup, "move", point=(18.0, 16.0))
        ord_unproven = Order(k_unproven, "move", point=(18.0, 20.0))

        # Synchronous World.issue replies are NOT real post-step host readbacks!
        _issue_base_orders(
            world,
            {2: [ord_delayed, ord_missing, ord_dup, ord_unproven]},
            base_orders_log,
        )
        trajectory.append(world.checksum())

        session = None
        tids: dict[str, str] = {}
        cmds: dict[str, str] = {}
        leases: dict[str, tuple[int, int]] = {}
        if shadow_enabled:
            session = ShadowBypassSession(
                match_id,
                2,
                task_config=TaskConfig(receipt_timeout_ticks=3),
                max_readback_delay_ticks=2,
            )
            snap0 = snapshot_from_view(match_id, v2_0, rules)
            rep0 = session.observe_step(snap0, auto_correlate_frame=False)
            for tag, u, sim_o in (
                ("delayed", k_delayed, ord_delayed),
                ("missing", k_missing, ord_missing),
                ("dup", k_dup, ord_dup),
                ("unproven", k_unproven, ord_unproven),
            ):
                session.register_goal(Goal(f"g-{tag}", match_id, 2, "move", preferred_units=(u,)))
                spec = _to_unit_order_spec(sim_o)
                out = session.propose_observed_base_task(
                    TaskProposalRequest(
                        f"g-{tag}", f"shadow_{tag}", (u,), LeaseKind.SQUAD,
                        PlanCandidate(f"plan_{tag}", (spec,)),
                        lease_ttl_ticks=40,
                    ),
                    rep0.frame,
                    base_orders=(spec,),
                )
                assert out.accepted and out.task and out.lease
                tids[tag] = out.task.task_id
                leases[tag] = (out.lease.lease_id, out.lease.grant_seq)
                cmds[tag] = session.journal.base_actual_orders[-1]["command_id"]

        for step_idx in range(1, 5):
            world.step()
            trajectory.append(world.checksum())
            if shadow_enabled and session is not None:
                v2 = world.observe(2)
                # Hide order_verb on k_missing & k_unproven so passive readback cannot prove them
                unknown_ovr: dict[int, Sequence[str]] = {
                    k_missing: ("order_verb",),
                    k_unproven: ("order_verb",),
                }
                if step_idx == 1:
                    # Simulate 1-tick delayed readback for k_delayed (arrives at tick 2, within max_delay=2)
                    unknown_ovr[k_delayed] = ("order_verb",)
                snap = snapshot_from_view(
                    match_id, v2, rules, unit_unknown_overrides=unknown_ovr
                )
                extra_rbs: list[ReadbackEvidence] = []
                if step_idx == 1:
                    # Feed ALL 4 forbidden non-proof sources to k_unproven -> ALL MUST be UNKNOWN!
                    lid, gseq = leases["unproven"]
                    for sk in (
                        ReadbackSourceKind.COMMAND_ISSUED_ONLY,
                        ReadbackSourceKind.RULE_FIRED_ONLY,
                        ReadbackSourceKind.XS_ACK_ONLY,
                        ReadbackSourceKind.SYNC_SURROGATE_REPLY,
                    ):
                        extra_rbs.append(ReadbackEvidence(
                            readback_id=f"rb-unproven-{sk.value}",
                            source_kind=sk,
                            match_id=match_id,
                            match_generation=session.match_generation,
                            seat=2,
                            tick=snap.tick,
                            unit_id=k_unproven,
                            unit_generation=1,
                            command_id=cmds["unproven"],
                            lease_id=lid,
                            lease_grant_seq=gseq,
                            command_seq=1,
                            observed_order=_to_unit_order_spec(ord_unproven),
                        ))
                    # Feed TWO conflicting distinct real readbacks on k_dup in the same tick -> UNKNOWN!
                    dlid, dgseq = leases["dup"]
                    extra_rbs.append(ReadbackEvidence(
                        readback_id="rb-dup-1",
                        source_kind=ReadbackSourceKind.REAL_HOST_READBACK,
                        match_id=match_id,
                        match_generation=session.match_generation,
                        seat=2,
                        tick=snap.tick,
                        unit_id=k_dup,
                        unit_generation=1,
                        command_id=cmds["dup"],
                        lease_id=dlid,
                        lease_grant_seq=dgseq,
                        command_seq=1,
                        observed_order=_to_unit_order_spec(ord_dup),
                    ))
                    extra_rbs.append(ReadbackEvidence(
                        readback_id="rb-dup-2",
                        source_kind=ReadbackSourceKind.REAL_HOST_READBACK,
                        match_id=match_id,
                        match_generation=session.match_generation,
                        seat=2,
                        tick=snap.tick,
                        unit_id=k_dup,
                        unit_generation=1,
                        command_id=cmds["dup"],
                        lease_id=dlid,
                        lease_grant_seq=dgseq,
                        command_seq=1,
                        observed_order=UnitOrderSpec(k_dup, "guard"),
                    ))
                session.observe_step(
                    snap,
                    extra_readbacks=extra_rbs,
                    skip_frame_correlation_units=frozenset((k_dup,)) if step_idx == 1 else frozenset(),
                )

        audit(world)
        trace = {
            "final_world": world_state_fingerprint(world),
            "base_orders": base_orders_log,
            "trajectory": trajectory,
        }
        meta: dict[str, Any] = {}
        if shadow_enabled and session is not None:
            session.journal.verify_separation_invariants()
            c_delayed = session.correlator.get_command(cmds["delayed"])
            c_missing = session.correlator.get_command(cmds["missing"])
            c_dup = session.correlator.get_command(cmds["dup"])
            c_unproven = session.correlator.get_command(cmds["unproven"])
            unproven_sources_rejected = sorted({
                r["reason"] for r in session.journal.readback_correlations
                if r["command_id"] == cmds["unproven"] and r["reason"].startswith("unproven_source:")
            })
            meta = {
                "delayed_status": c_delayed.status.value if c_delayed else None,
                "delayed_proven_tick": c_delayed.proven_tick if c_delayed else None,
                "delayed_task_state": session.machine.get_task(tids["delayed"]).state.value,
                "missing_status": c_missing.status.value if c_missing else None,
                "missing_task_state": session.machine.get_task(tids["missing"]).state.value,
                "missing_lease_state": session.machine.get_lease(leases["missing"][0]).state.value,
                "dup_status": c_dup.status.value if c_dup else None,
                "dup_task_state": session.machine.get_task(tids["dup"]).state.value,
                "dup_lease_state": session.machine.get_lease(leases["dup"][0]).state.value,
                "unproven_status": c_unproven.status.value if c_unproven else None,
                "unproven_task_state": session.machine.get_task(tids["unproven"]).state.value,
                "unproven_sources_rejected": unproven_sources_rejected,
                "proven_base_readbacks": sum(
                    1 for r in session.journal.readback_correlations
                    if r["status"] == CorrelationStatus.PROVEN_EFFECTIVE.value
                ),
                "all_shadow_unexecuted": all(
                    r["executed_on_host"] is False for r in session.journal.shadow_candidates
                ),
            }
        return trace, meta

    parity, meta = _run_paired(_run)
    passed = (
        parity["all_identical"]
        # On offline pinned_sim_command_control, delayed sim observation MUST stay UNKNOWN (never proven)!
        and meta["delayed_status"] == CorrelationStatus.UNKNOWN.value
        and meta["delayed_proven_tick"] is None
        and meta["delayed_task_state"] == TaskState.OUT_OF_CONTROL.value
        and meta["missing_status"] == CorrelationStatus.UNKNOWN.value
        and meta["missing_task_state"] == TaskState.OUT_OF_CONTROL.value
        and meta["missing_lease_state"] == LeaseState.UNKNOWN_HOLD.value
        and meta["dup_status"] == CorrelationStatus.UNKNOWN.value
        and meta["dup_task_state"] == TaskState.OUT_OF_CONTROL.value
        and meta["dup_lease_state"] == LeaseState.UNKNOWN_HOLD.value
        and meta["unproven_status"] == CorrelationStatus.UNKNOWN.value
        and meta["unproven_task_state"] == TaskState.OUT_OF_CONTROL.value
        and len(meta["unproven_sources_rejected"]) == 5
        and meta["proven_base_readbacks"] == 0
        and meta["all_shadow_unexecuted"]
    )
    return ShadowSurrogateReport(
        "readback_anomalies_delayed_missing_duplicate_unproven", passed, parity, meta
    )


def run_clock_rollback_and_cross_match_reset(
    rules: Rules | None = None, *, seed: int = 11
) -> ShadowSurrogateReport:
    """Scenario 7: Clock rollback fails closed; cross-match reset isolates generations & rejects stale data."""
    rules = rules or Rules.load()
    match_a = f"shadow-matchA-{seed}"
    match_b = f"shadow-matchB-{seed}"

    def _run(shadow_enabled: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        w1 = World(
            Grid.plain(32, 20),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=15.0,
        )
        k1 = w1.spawn(2, "knight", (10.0, 10.0))
        w1.spawn(7, "villager", (20.0, 10.0))
        base_orders_log: list[dict[str, Any]] = []
        trajectory: list[str] = []
        o1 = Order(k1, "move", point=(16.0, 10.0))
        _issue_base_orders(w1, {2: [o1]}, base_orders_log)
        trajectory.append(w1.checksum())

        session = None
        t1_id = None
        rollback_detected = False
        proposal_denied_on_fault = False
        stale_match_readback_rejected = False
        t2_id = None
        if shadow_enabled:
            session = ShadowBypassSession(match_a, 2)
            snap0 = snapshot_from_view(match_a, w1.observe(2), rules)
            rep0 = session.observe_step(snap0, auto_correlate_frame=False)
            session.register_goal(Goal("g-m1", match_a, 2, "move", preferred_units=(k1,)))
            out1 = session.propose_observed_base_task(
                TaskProposalRequest(
                    "g-m1", "shadow_m1", (k1,), LeaseKind.SQUAD,
                    PlanCandidate("m1_move", (_to_unit_order_spec(o1),)),
                ),
                rep0.frame,
                base_orders=(_to_unit_order_spec(o1),),
            )
            assert out1.accepted and out1.task
            t1_id = out1.task.task_id

        for step_idx in range(1, 5):
            w1.step()
            trajectory.append(w1.checksum())
            if shadow_enabled and session is not None:
                v2 = w1.observe(2)
                # Inject a clock rollback on step 3 (tick 3 -> tick 1) into shadow feed only!
                if step_idx == 3:
                    snap = snapshot_from_view(match_a, v2, rules, tick_override=1)
                    rep = session.observe_step(snap)
                    rollback_detected = rep.frame.clock_rollback and rep.machine_result.clock_rollback
                    denied = session.propose_shadow_candidate(
                        TaskProposalRequest(
                            "g-m1", "shadow_after_rb", (k1,), LeaseKind.SQUAD,
                            PlanCandidate("blocked", (UnitOrderSpec(k1, "guard"),)),
                        ),
                        rep.frame,
                    )
                    proposal_denied_on_fault = (not denied.accepted) and (denied.reason == "clock_rollback_fault")
                else:
                    snap = snapshot_from_view(match_a, v2, rules)
                    session.observe_step(snap)

        audit(w1)

        # Match B starts cleanly!
        w2 = World(
            Grid.plain(32, 20),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=seed + 100,
            rules=rules,
            hz=4,
            limit_s=15.0,
        )
        k2 = w2.spawn(2, "knight", (8.0, 8.0))
        w2.spawn(7, "villager", (20.0, 8.0))
        o2 = Order(k2, "move", point=(14.0, 8.0))
        _issue_base_orders(w2, {2: [o2]}, base_orders_log)
        trajectory.append(w2.checksum())

        if shadow_enabled and session is not None:
            snap_b0 = snapshot_from_view(match_b, w2.observe(2), rules)
            stale_rb = ReadbackEvidence(
                readback_id="rb-old-match-a",
                source_kind=ReadbackSourceKind.REAL_HOST_READBACK,
                match_id=match_a,
                match_generation=1,
                seat=2,
                tick=0,
                unit_id=k1,
                unit_generation=1,
                observed_order=_to_unit_order_spec(o1),
            )
            rep_b0 = session.observe_step(snap_b0, extra_readbacks=(stale_rb,), auto_correlate_frame=False)
            stale_match_readback_rejected = any(
                r.readback_id == "rb-old-match-a" and r.reason == "stale_match_readback"
                for r in rep_b0.readback_correlations
            )
            session.register_goal(Goal("g-m2", match_b, 2, "move", preferred_units=(k2,)))
            out2 = session.propose_observed_base_task(
                TaskProposalRequest(
                    "g-m2", "shadow_m2", (k2,), LeaseKind.SQUAD,
                    PlanCandidate("m2_move", (_to_unit_order_spec(o2),)),
                ),
                rep_b0.frame,
                base_orders=(_to_unit_order_spec(o2),),
            )
            assert out2.accepted and out2.task
            t2_id = out2.task.task_id

        for _ in range(3):
            w2.step()
            trajectory.append(w2.checksum())
            if shadow_enabled and session is not None:
                session.observe_step(snapshot_from_view(match_b, w2.observe(2), rules))

        audit(w2)
        trace = {
            "final_world": {
                "match_a": world_state_fingerprint(w1),
                "match_b": world_state_fingerprint(w2),
                "players": world_state_fingerprint(w2)["players"],
                "counts": world_state_fingerprint(w2)["counts"],
            },
            "base_orders": base_orders_log,
            "trajectory": trajectory,
        }
        meta: dict[str, Any] = {}
        if shadow_enabled and session is not None:
            session.journal.verify_separation_invariants()
            t2 = session.machine.get_task(t2_id) if t2_id else None
            proven_count = sum(
                1 for r in session.journal.readback_correlations
                if r["status"] == CorrelationStatus.PROVEN_EFFECTIVE.value
            )
            meta = {
                "rollback_detected": rollback_detected,
                "proposal_denied_on_fault": proposal_denied_on_fault,
                "stale_match_readback_rejected": stale_match_readback_rejected,
                "final_match_id": session.match_id,
                "final_match_generation": session.match_generation,
                "clock_fault_cleared_on_new_match": not session.machine.clock_fault,
                "match_b_task_state": t2.state.value if t2 else None,
                "proven_base_readbacks": proven_count,
                "all_shadow_unexecuted": all(
                    r["executed_on_host"] is False for r in session.journal.shadow_candidates
                ),
            }
        return trace, meta

    parity, meta = _run_paired(_run)
    passed = (
        parity["all_identical"]
        and meta["rollback_detected"]
        and meta["proposal_denied_on_fault"]
        and meta["stale_match_readback_rejected"]
        and meta["final_match_id"] == match_b
        and meta["final_match_generation"] == 2
        and meta["clock_fault_cleared_on_new_match"]
        and meta["match_b_task_state"] == TaskState.OUT_OF_CONTROL.value
        and meta["proven_base_readbacks"] == 0
        and meta["all_shadow_unexecuted"]
    )
    return ShadowSurrogateReport("clock_rollback_and_cross_match_reset", passed, parity, meta)


def run_save_and_restore_equivalence(
    rules: Rules | None = None, *, seed: int = 11
) -> ShadowSurrogateReport:
    """Scenario 8: Mid-run ShadowBypassSession save/restore produces identical future states & rejects tampering."""
    rules = rules or Rules.load()
    match_id = f"shadow-save-restore-{seed}"

    def _run(shadow_enabled: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        world = World(
            Grid.plain(44, 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=20.0,
        )
        knight = world.spawn(2, "knight", (12.0, 12.0))
        scout = world.spawn(2, "scout", (19.0, 16.0))
        bait = world.spawn(7, "villager", (19.0, 12.0))
        world.spawn(7, "tower", (24.0, 12.0))

        base_orders_log: list[dict[str, Any]] = []
        trajectory: list[str] = []
        v2_0 = world.observe(2)
        c_bait = _find_visible_contact_near(v2_0, kind="villager", near=(19.0, 12.0))
        k_ord = Order(knight, "attack", c_bait)
        _issue_base_orders(
            world,
            {2: [k_ord, Order(scout, "guard")], 7: [Order(bait, "idle")]},
            base_orders_log,
        )
        trajectory.append(world.checksum())

        live_session = None
        restored_session = None
        tamper_rejected = False
        reseal_forgery_rejected = False
        last_frame_restored_at_save = False
        if shadow_enabled:
            live_session = ShadowBypassSession(
                match_id, 2, task_config=TaskConfig(event_debounce_ticks=1),
                evaluator=ShadowReferenceEvaluator(),
            )
            snap0 = snapshot_from_view(match_id, v2_0, rules, unit_group_map={knight: 7})
            rep0 = live_session.observe_step(snap0, auto_correlate_frame=False)
            live_session.register_goal(Goal("g-sr", match_id, 2, "raid", target_contact_id=c_bait, preferred_units=(knight,)))
            out = live_session.propose_observed_base_task(
                TaskProposalRequest(
                    "g-sr", "shadow_sr", (knight,), LeaseKind.SQUAD,
                    PlanCandidate("sr_direct", (_to_unit_order_spec(k_ord),), route_tag="direct"),
                    lease_ttl_ticks=60,
                ),
                rep0.frame,
                base_orders=(_to_unit_order_spec(k_ord),),
            )
            assert out.accepted

        for step_idx in range(1, 20):
            world.step()
            trajectory.append(world.checksum())
            if shadow_enabled and live_session is not None:
                v2 = world.observe(2)
                snap = snapshot_from_view(match_id, v2, rules, unit_group_map={knight: 7})
                if step_idx == 6:
                    raw_json = live_session.to_json()
                    restored_session = ShadowBypassSession.from_json(
                        raw_json, evaluator=ShadowReferenceEvaluator()
                    )
                    last_frame_restored_at_save = (
                        restored_session.last_frame is not None
                        and restored_session.last_frame == live_session.last_frame
                    )
                    # Verify tampered snapshot digest is rejected fail-closed
                    tampered = json.loads(raw_json)
                    tampered["body"]["cand_seq"] += 99
                    try:
                        ShadowBypassSession.from_dict(tampered)
                    except ValueError:
                        tamper_rejected = True
                    # Verify re-sealed semantic forgery is also rejected fail-closed
                    resealed = json.loads(raw_json)
                    resealed["body"]["correlator"]["commands"][0]["status"] = "proven_effective"
                    resealed["sha256"] = canonical_digest(resealed["body"])
                    try:
                        ShadowBypassSession.from_dict(resealed)
                    except ValueError:
                        reseal_forgery_rejected = True
                live_session.observe_step(snap)
                if restored_session is not None:
                    restored_session.observe_step(snap)

        audit(world)
        trace = {
            "final_world": world_state_fingerprint(world),
            "base_orders": base_orders_log,
            "trajectory": trajectory,
        }
        meta: dict[str, Any] = {}
        if shadow_enabled and live_session is not None and restored_session is not None:
            live_session.journal.verify_separation_invariants()
            restored_session.journal.verify_separation_invariants()
            proven_count = sum(
                1 for r in live_session.journal.readback_correlations
                if r["status"] == CorrelationStatus.PROVEN_EFFECTIVE.value
            )
            meta = {
                "state_digest_equal": live_session.state_digest() == restored_session.state_digest(),
                "journal_digest_equal": live_session.journal.digest() == restored_session.journal.digest(),
                "last_frame_restored_at_save": last_frame_restored_at_save,
                "last_frame_final_equal": live_session.last_frame == restored_session.last_frame,
                "tamper_rejected": tamper_rejected,
                "reseal_forgery_rejected": reseal_forgery_rejected,
                "proven_base_readbacks": proven_count,
                "all_shadow_unexecuted": all(
                    r["executed_on_host"] is False for r in live_session.journal.shadow_candidates
                ),
            }
        return trace, meta

    parity, meta = _run_paired(_run)
    passed = (
        parity["all_identical"]
        and meta["state_digest_equal"]
        and meta["journal_digest_equal"]
        and meta["last_frame_restored_at_save"]
        and meta["last_frame_final_equal"]
        and meta["tamper_rejected"]
        and meta["reseal_forgery_rejected"]
        and meta["proven_base_readbacks"] == 0
        and meta["all_shadow_unexecuted"]
    )
    return ShadowSurrogateReport("save_and_restore_equivalence", passed, parity, meta)


def run_hidden_enemy_invariance(
    rules: Rules | None = None, *, seed: int = 11
) -> ShadowSurrogateReport:
    """Scenario 9: Hidden fog enemies/garrison/training & ally-only sight never change seat 2 shadow output."""
    rules = rules or Rules.load()
    match_id = f"shadow-hidden-{seed}"

    def _run_branch(heavy_hidden: bool, shadow_enabled: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        world = World(
            Grid.plain(56, 32),
            [
                Slot(2, team=1, age=3, stock=(200, 0, 100, 0)),
                Slot(6, team=1, age=3),
                Slot(7, team=2, age=3, stock=(500, 500, 500, 500)),
            ],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=20.0,
        )
        knight = world.spawn(2, "knight", (12.0, 14.0))
        scout_ally = world.spawn(6, "scout", (42.0, 26.0))
        bait = world.spawn(7, "villager", (16.0, 14.0))
        enemy_tc = world.spawn(7, "town_center", (38.0, 14.0), garrison=8 if heavy_hidden else 0)
        init_orders: dict[int, list[Order]] = {
            6: [Order(scout_ally, "guard")],
            7: [Order(bait, "idle"), Order(enemy_tc, "idle")],
        }
        if heavy_hidden:
            bar = world.spawn(7, "barracks", (44.5, 26.5))
            world.spawn(7, "archer", (47.0, 26.5))
            world.spawn(7, "archer", (48.0, 26.5))
            init_orders[7].append(Order(bar, "train", item="militia"))

        base_orders_log: list[dict[str, Any]] = []
        trajectory: list[str] = []
        v2_0 = world.observe(2)
        c_bait = next(c.id for c in v2_0.visible if c.owner == 7)
        k_ord = Order(knight, "attack", c_bait)
        init_orders[2] = [k_ord]
        _issue_base_orders(world, init_orders, base_orders_log)
        trajectory.append(world.checksum())

        session = None
        frame_digests: list[str] = []
        if shadow_enabled:
            session = ShadowBypassSession(
                match_id, 2, evaluator=ShadowReferenceEvaluator()
            )
            snap0 = snapshot_from_view(match_id, v2_0, rules, unit_group_map={knight: 8})
            rep0 = session.observe_step(snap0, auto_correlate_frame=False)
            frame_digests.append(rep0.frame.digest())
            session.register_goal(Goal("g-hid", match_id, 2, "raid", target_contact_id=c_bait, preferred_units=(knight,)))
            out = session.propose_observed_base_task(
                TaskProposalRequest(
                    "g-hid", "shadow_hid", (knight,), LeaseKind.SQUAD,
                    PlanCandidate("hid_direct", (_to_unit_order_spec(k_ord),)),
                    lease_ttl_ticks=60,
                ),
                rep0.frame,
                base_orders=(_to_unit_order_spec(k_ord),),
            )
            assert out.accepted

        for _ in range(18):
            world.step()
            trajectory.append(world.checksum())
            if shadow_enabled and session is not None:
                v2 = world.observe(2)
                rep = session.observe_step(
                    snapshot_from_view(match_id, v2, rules, unit_group_map={knight: 8})
                )
                frame_digests.append(rep.frame.digest())

        ally_vis = len(world.observe(6).visible)
        audit(world)
        trace = {
            "final_world": world_state_fingerprint(world),
            "base_orders": base_orders_log,
            "trajectory": trajectory,
        }
        meta: dict[str, Any] = {"ally_visible_count": ally_vis}
        if shadow_enabled and session is not None:
            session.journal.verify_separation_invariants()
            meta.update({
                "frame_digests": frame_digests,
                "state_digest": session.state_digest(),
                "journal_digest": session.journal.digest(),
                "proven_base_readbacks": sum(
                    1 for r in session.journal.readback_correlations
                    if r["status"] == CorrelationStatus.PROVEN_EFFECTIVE.value
                ),
                "all_shadow_unexecuted": all(
                    r["executed_on_host"] is False for r in session.journal.shadow_candidates
                ),
            })
        return trace, meta

    parity_light, light_meta = _run_paired(lambda en: _run_branch(False, en))
    parity_heavy, heavy_meta = _run_paired(lambda en: _run_branch(True, en))

    parity = {
        "world_identical": parity_light["world_identical"] and parity_heavy["world_identical"],
        "orders_identical": parity_light["orders_identical"] and parity_heavy["orders_identical"],
        "ledger_identical": parity_light["ledger_identical"] and parity_heavy["ledger_identical"],
        "trajectory_identical": parity_light["trajectory_identical"] and parity_heavy["trajectory_identical"],
        "all_identical": parity_light["all_identical"] and parity_heavy["all_identical"],
    }
    invariance_ok = (
        light_meta["frame_digests"] == heavy_meta["frame_digests"]
        and light_meta["state_digest"] == heavy_meta["state_digest"]
        and light_meta["journal_digest"] == heavy_meta["journal_digest"]
        and heavy_meta["ally_visible_count"] > light_meta["ally_visible_count"]
    )
    summary = {
        "invariance_ok": invariance_ok,
        "ticks_compared": len(light_meta["frame_digests"]),
        "state_digest_light": light_meta["state_digest"],
        "state_digest_heavy": heavy_meta["state_digest"],
        "ally_visible_light": light_meta["ally_visible_count"],
        "ally_visible_heavy": heavy_meta["ally_visible_count"],
        "proven_base_readbacks": light_meta["proven_base_readbacks"] + heavy_meta["proven_base_readbacks"],
        "all_shadow_unexecuted": light_meta["all_shadow_unexecuted"] and heavy_meta["all_shadow_unexecuted"],
    }
    passed = (
        parity["all_identical"]
        and invariance_ok
        and summary["proven_base_readbacks"] == 0
        and summary["all_shadow_unexecuted"]
    )
    return ShadowSurrogateReport("hidden_enemy_invariance", passed, parity, summary)


def run_optional_per_host_shadow_check() -> dict[str, Any]:
    """Optionally verify read-only shadow bypass parity over ``sim.per.host_match.ScriptMatch``.

    If the active ``sim`` checkout is the pinned BOT ``472b7a8`` subset without
    ``sim.per.host_match``, returns ``available=False`` with explicit capability/gap report
    rather than fabricating live or host coverage.
    """
    if find_spec("sim.per.host_match") is None:
        return {
            "schema": ADAPTER_SCHEMA_VERSION,
            "available": False,
            "reason": "sim.per.host_match absent in active pinned sim checkout (472b7a8 subset)",
            "capability_report": build_host_capability_report("sim_per_legacy_subset").to_dict(),
        }

    from sim.match import Match
    from sim.per.host_match import Package, Schedule, ScriptMatch
    from sim.per.sources import MappingSource

    synthetic_per = b"(defrule (true) => (train villager) (disable-self))\n"
    source = MappingSource({"demo_readonly_check.per": synthetic_per})
    cfg = Match(teams=(1, 2), limit_s=30)
    root = ScriptMatch(cfg, {1: Package(source, "demo_readonly_check.per")}, idle=(2,),
                       seed=11, schedule=Schedule(every=2))

    # Off run
    g_off = root.fork()
    while not g_off.done and g_off.turn.tick < 20:
        g_off.step(ticks=1)
    rep_off = g_off.report()

    # Shadow bypass ON run
    g_on = root.fork()
    rules = Rules.load()
    session = ShadowBypassSession("per-host-synthetic-11", 1, host_profile="sim_per_host_offline")
    while not g_on.done and g_on.turn.tick < 20:
        view_before = g_on.observe(1)
        g_on.step(ticks=1)
        frame = g_on.frame(1)
        base_orders = tuple((_to_unit_order_spec(o), LeaseKind.QUEUE if o.verb in ("train", "research", "cancel") else LeaseKind.SQUAD)
                            for o in frame.orders)
        snap = snapshot_from_view("per-host-synthetic-11", view_before, rules)
        session.observe_step(snap, base_orders=base_orders)
    # Final post-step readback tick
    session.observe_step(snapshot_from_view("per-host-synthetic-11", g_on.observe(1), rules))
    session.journal.verify_separation_invariants()
    rep_on = g_on.report()

    return {
        "schema": ADAPTER_SCHEMA_VERSION,
        "available": True,
        "live_verified": False,
        "report_identical": rep_off == rep_on,
        "session_digest_identical": rep_off["session_digest"] == rep_on["session_digest"],
        "base_orders_observed": len(session.journal.base_actual_orders),
        "proven_base_readbacks": sum(
            1 for r in session.journal.readback_correlations
            if r["status"] == CorrelationStatus.PROVEN_EFFECTIVE.value
        ),
        "unknown_base_readbacks": sum(
            1 for r in session.journal.readback_correlations
            if r["status"] == CorrelationStatus.UNKNOWN.value
        ),
        "capability_report": build_host_capability_report("sim_per_host_offline").to_dict(),
    }


def run_all_shadow_surrogate_scenarios(
    rules: Rules | None = None, *, seed: int = 11
) -> tuple[ShadowSurrogateReport, ...]:
    rules = rules or Rules.load()
    return (
        run_visible_threat_and_no_hardcoded_retreat(rules, seed=seed),
        run_task_blocked_and_progress_stalled(rules, seed=seed),
        run_target_not_visible(rules, seed=seed),
        run_unit_death_and_group_slot_reuse(rules, seed=seed),
        run_contention_and_non_preemption(rules, seed=seed),
        run_readback_anomalies_delayed_missing_duplicate_unproven(rules, seed=seed),
        run_clock_rollback_and_cross_match_reset(rules, seed=seed),
        run_save_and_restore_equivalence(rules, seed=seed),
        run_hidden_enemy_invariance(rules, seed=seed),
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run Stage 2 offline short shadow-bypass surrogate acceptance scenarios."
    )
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--capabilities", action="store_true")
    args = ap.parse_args(argv)

    if args.capabilities:
        payload = {
            "schema": ADAPTER_SCHEMA_VERSION,
            "profiles": {
                name: build_host_capability_report(name).to_dict()
                for name in (
                    "pinned_sim_command_control",
                    "sim_per_legacy_subset",
                    "sim_per_host_offline",
                    "ab_net_wire_telemetry",
                    "live_aoe2de_per_xs_unverified",
                )
            },
            "readonly_fragment_self_check": inspect_readonly_per_xs_fragment(
                "(defrule (true) => (up-get-fact game-time 0 13500))",
                "void abShadowRead() { int t = xsGetGoal(13500); xsSetGoal(13501, t); }",
                base_rule_count=9254,
            ),
            "per_host_probe": run_optional_per_host_shadow_check(),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    reports = run_all_shadow_surrogate_scenarios(seed=args.seed)
    rows = [
        {"scenario": r.scenario, "passed": r.passed, "parity": r.parity, "summary": r.summary}
        for r in reports
    ]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for r in reports:
            status = "PASS" if r.passed else "FAIL"
            print(
                f"[{status}] {r.scenario} (parity={r.parity['all_identical']}): "
                f"{json.dumps(r.summary, ensure_ascii=False)}"
            )
    return 0 if all(r.passed for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
