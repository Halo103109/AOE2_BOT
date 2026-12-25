"""Public offline short surrogate scenarios bridging tools.task_model and tools.command_control.

This module is an offline reference harness ONLY:
- It runs short deterministic scenarios on the public ``sim`` reference rules
  and reuses ``tools/command_control.py`` unmodified.
- ``TaskStateMachine`` never touches ``World`` or ``CommandControl``; all
  inputs pass through seat-visible ``SeatObservation`` and authentic
  ``HostReceipt`` translations.
- It does NOT perform live game takeover, generate PER/XS scripts, touch
  frozen ``training/loop`` files, or use private K0/K1 packages.
"""
from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
from math import hypot
from typing import Sequence
from unittest.mock import patch

from sim import Order, Rules, Slot, View, World
from sim.economy import audit
from sim.map import Grid
from tools.command_control import CommandControl, Lease as CCLease, Receipt as CCReceipt
from tools.task_model import (
    DecisionKind,
    EvaluationContext,
    EvaluationDecision,
    EventKind,
    Goal,
    HostReceipt,
    InterruptCause,
    LeaseDirective,
    LeaseKind,
    ObservedContact,
    ObservedOwnUnit,
    OrderProposal,
    PlanCandidate,
    ReceiptStatus,
    SeatObservation,
    TaskConfig,
    TaskEvent,
    TaskProposalRequest,
    TaskState,
    TaskStateMachine,
    TransitionKind,
    UnitOrderSpec,
)

DEFENSES = frozenset(("town_center", "castle", "tower"))


def _edge_dist(pa: tuple[float, float], sa, pb: tuple[float, float], sb) -> float:
    w = (sa.footprint + sb.footprint) / 2.0
    r = (0.0 if sa.footprint else sa.radius) + (0.0 if sb.footprint else sb.radius)
    dx = max(0.0, abs(pa[0] - pb[0]) - w)
    dy = max(0.0, abs(pa[1] - pb[1]) - w)
    return max(0.0, hypot(dx, dy) - r)


def producer_kinds(rules: Rules) -> frozenset[str]:
    return frozenset(v.producer for v in (*rules.types.values(), *rules.techs.values()))


def observe_seat(
    match_id: str,
    view: View,
    rules: Rules,
    *,
    active_hazards: Sequence[str] = (),
    cleared_causes: Sequence[str] = (),
) -> SeatObservation:
    """Project one seat's public sim.View into a seat-isolated SeatObservation."""
    producers = producer_kinds(rules)
    own_units = tuple(
        ObservedOwnUnit(
            unit_id=u.id,
            kind=u.kind,
            pos=(float(u.pos[0]), float(u.pos[1])),
            hp=float(u.hp),
            max_hp=float(rules.types[u.kind].hp),
            finished=bool(u.finished),
            inside=bool(u.inside),
            is_producer=bool(rules.types[u.kind].footprint) and (u.kind in producers),
            order_verb=u.order.verb,
            order_target=int(u.order.target),
            order_point=(
                (float(u.order.point[0]), float(u.order.point[1]))
                if u.order.point is not None else None
            ),
            order_item=str(u.order.item),
            queue=tuple(u.queue),
        )
        for u in view.own
    )
    visible = tuple(
        ObservedContact(
            contact_id=c.id,
            owner=c.owner,
            kind=c.kind,
            pos=(float(c.pos[0]), float(c.pos[1])),
            finished=bool(c.finished),
            hp=float(c.hp) if getattr(c, "hp", None) is not None else None,
        )
        for c in view.visible
    )
    memory = tuple(
        ObservedContact(
            contact_id=c.id,
            owner=c.owner,
            kind=c.kind,
            pos=(float(c.pos[0]), float(c.pos[1])),
            finished=bool(c.finished),
            hp=None,
        )
        for c in view.memory
    )
    return SeatObservation(
        match_id=match_id,
        seat=view.owner,
        tick=view.tick,
        hz=view.hz,
        own_units=own_units,
        visible_contacts=visible,
        memory_contacts=memory,
        allies=tuple(view.allies),
        stock=tuple(int(x) for x in view.stock),
        pop=int(view.pop),
        pop_limit=int(view.limit),
        active_hazards=tuple(active_hazards),
        cleared_causes=tuple(cleared_causes),
    )


def _to_sim_order(spec: UnitOrderSpec) -> Order:
    return Order(
        spec.unit_id,
        spec.verb,
        spec.target_id,
        spec.point,
        spec.item,
    )


class CommandControlHostBridge:
    """Thin external adapter mapping reference directives/proposals onto CommandControl.

    Lives strictly OUTSIDE ``TaskStateMachine`` so the state machine never sees
    ``World`` or ``CommandControl`` and never mistakes a proposal for execution.
    """

    def __init__(self, match_id: str, seat: int, bus: CommandControl) -> None:
        self.match_id = match_id
        self.seat = seat
        self.bus = bus
        self._ref_to_cc: dict[int, CCLease] = {}
        self._cc_to_ref: dict[CCLease, tuple[int, int]] = {}
        self._next_receipt_seq = 1
        self.sent_proposals: list[OrderProposal] = []
        self.grant_errors: list[tuple[int, str]] = []

    def apply_directives(self, directives: Sequence[LeaseDirective]) -> None:
        for d in directives:
            if d.seat != self.seat or d.match_id != self.match_id:
                continue
            if d.directive_kind == "grant":
                if d.lease_id in self._ref_to_cc:
                    continue
                try:
                    cc_lease = self.bus.grant(
                        self.seat,
                        d.controller,
                        d.unit_ids,
                        kind=d.lease_kind.value,
                        ttl=d.ttl_ticks,
                    )
                except ValueError as exc:
                    self.grant_errors.append((d.lease_id, str(exc)))
                    continue
                self._ref_to_cc[d.lease_id] = cc_lease
                self._cc_to_ref[cc_lease] = (d.lease_id, d.grant_seq)
            elif d.directive_kind == "revoke":
                cc_lease = self._ref_to_cc.get(d.lease_id)
                if cc_lease is None:
                    continue
                try:
                    self.bus.revoke(cc_lease)
                except ValueError:
                    # Already closing/expired/revoked on the host side.
                    pass

    def submit_proposals(self, proposals: Sequence[OrderProposal]) -> None:
        for prop in proposals:
            if prop.seat != self.seat or prop.match_id != self.match_id:
                continue
            cc_lease = self._ref_to_cc.get(prop.lease_id)
            if cc_lease is None:
                continue
            orders = tuple(_to_sim_order(o) for o in prop.orders)
            self.bus.send(cc_lease, prop.command_seq, orders, observed_tick=prop.observed_tick)
            self.sent_proposals.append(prop)

    def translate_receipts(self, cc_receipts: Sequence[CCReceipt]) -> tuple[HostReceipt, ...]:
        out: list[HostReceipt] = []
        for r in cc_receipts:
            if r.lease.slot != self.seat:
                continue
            ref = self._cc_to_ref.get(r.lease)
            if ref is None:
                continue
            ref_lease_id, ref_grant_seq = ref
            rid = f"rcpt-{self.seat}-{self._next_receipt_seq}"
            self._next_receipt_seq += 1
            out.append(HostReceipt(
                receipt_id=rid,
                match_id=self.match_id,
                seat=self.seat,
                tick=r.tick,
                lease_id=ref_lease_id,
                lease_grant_seq=ref_grant_seq,
                command_seq=r.sequence,
                status=ReceiptStatus(r.status),
                unit_id=r.order.actor if r.order is not None else None,
                order_verb=r.order.verb if r.order is not None else "",
                reason=r.reason,
            ))
            if r.status == "released":
                self._ref_to_cc.pop(ref_lease_id, None)
                self._cc_to_ref.pop(r.lease, None)
        return tuple(out)


def detect_visible_defense_hazard(obs: SeatObservation, rules: Rules, unit_id: int) -> bool:
    """Pure seat-visible hazard detector using only SeatObservation and public Rules."""
    unit = obs.own_unit(unit_id)
    if unit is None:
        return False
    us = rules.types[unit.kind]
    margin = us.speed / obs.hz * 2.5 + 1.0
    for c in (*obs.visible_contacts, *obs.memory_contacts):
        if c.owner in obs.allies or not c.finished or c.kind not in DEFENSES:
            continue
        ds = rules.types[c.kind]
        if ds.attack <= 0:
            continue
        if _edge_dist(unit.pos, us, c.pos, ds) <= ds.reach + margin:
            return True
    return False


class SurrogateRaidEvaluator:
    """Reference evaluator for short surrogate scenarios (NOT fixed tactical weights)."""

    def __init__(
        self,
        rules: Rules,
        *,
        attempt_illegal_replay_once: bool = False,
        abandon_after_blocked_checks: int | None = None,
        resume_target_contact_id: int | None = None,
    ) -> None:
        self.rules = rules
        self.attempt_illegal_replay_once = attempt_illegal_replay_once
        self.abandon_after_blocked_checks = abandon_after_blocked_checks
        self.resume_target_contact_id = resume_target_contact_id
        self.illegal_replay_attempted = False
        self.blocked_checks = 0
        self.under_attack_evaluations = 0

    def evaluate(self, ctx: EvaluationContext) -> EvaluationDecision:
        obs = ctx.observation
        task = ctx.task
        unit = obs.own_unit(task.unit_ids[0])
        if unit is None:
            return EvaluationDecision(kind=DecisionKind.YIELD_TO_BASE, reason="unit_missing")

        has_defense_hazard = "route_hazard:defense" in obs.active_hazards
        target_id = ctx.goal.target_contact_id
        target = obs.visible_contact(target_id) if target_id is not None else None

        if ctx.is_resume_attempt:
            if not ctx.cause_cleared:
                self.blocked_checks += 1
                if self.attempt_illegal_replay_once and not self.illegal_replay_attempted:
                    self.illegal_replay_attempted = True
                    old_target = target_id or 0
                    return EvaluationDecision(
                        kind=DecisionKind.RESUME,
                        candidate=PlanCandidate(
                            plan_id="raid_direct",
                            plan_signature=task.suspended_plan_signature or "raid_direct",
                            orders=(UnitOrderSpec(unit.unit_id, "attack", target_id=old_target),),
                            route_tag=task.suspended_route_tag or "route_direct",
                            route_safe=True,
                        ),
                        compared_plan_ids=("raid_direct", "abandon"),
                        reason="probe_illegal_old_replay",
                    )
                if (
                    self.abandon_after_blocked_checks is not None
                    and self.blocked_checks >= self.abandon_after_blocked_checks
                ):
                    return EvaluationDecision(
                        kind=DecisionKind.ABANDON,
                        reason="blockage_unresolved",
                    )
                return EvaluationDecision(kind=DecisionKind.CONTINUE, reason="wait_for_clearance")

            # Interrupt cause cleared: freshly re-compare candidates and re-plan!
            enemy_id = self.resume_target_contact_id
            if enemy_id is None:
                enemies = sorted(
                    (c for c in obs.visible_contacts if c.owner not in obs.allies),
                    key=lambda c: c.contact_id,
                )
                enemy_id = enemies[0].contact_id if enemies else None
            if enemy_id is None:
                return EvaluationDecision(
                    kind=DecisionKind.YIELD_TO_BASE,
                    reason="no_visible_target_on_resume",
                )
            fresh = PlanCandidate(
                plan_id="raid_replanned_safe",
                orders=(UnitOrderSpec(unit.unit_id, "attack", target_id=enemy_id),),
                route_tag="route_cleared_safe",
                route_safe=True,
            )
            return EvaluationDecision(
                kind=DecisionKind.RESUME,
                candidate=fresh,
                compared_plan_ids=("raid_direct", "raid_replanned_safe", "abandon"),
                reason="cause_cleared_replanned",
            )

        # Executing task evaluation
        if any(e.kind == EventKind.UNDER_ATTACK for e in ctx.trigger_events):
            self.under_attack_evaluations += 1

        if has_defense_hazard:
            return EvaluationDecision(
                kind=DecisionKind.INTERRUPT_PAUSE,
                interrupt_cause=InterruptCause(
                    cause_key="route_hazard:defense",
                    event_kind=EventKind.HAZARD_DETECTED,
                    event_id=(ctx.trigger_events[0].event_id
                              if ctx.trigger_events else f"haz:{obs.tick}"),
                    detected_tick=obs.tick,
                    summary="visible enemy defense blocks direct raid route",
                    hazardous_route_tag=task.route_tag,
                ),
                reason="defense_hazard_detected",
            )

        if target is None:
            in_memory = any(c.contact_id == target_id for c in obs.memory_contacts)
            if unit.order_verb == "idle" and not in_memory:
                return EvaluationDecision(kind=DecisionKind.COMPLETE, reason="target_eliminated")
            if unit.order_verb == "attack" and not in_memory:
                # Target disappeared right in vision; wait one tick for attack->idle settle without re-issuing.
                return EvaluationDecision(kind=DecisionKind.CONTINUE, reason="await_attack_settle")
            return EvaluationDecision(kind=DecisionKind.YIELD_TO_BASE, reason="target_out_of_sight")

        # No defense hazard & target visible: continue original plan without re-issuing!
        return EvaluationDecision(
            kind=DecisionKind.CONTINUE,
            progress_metric=float(obs.tick),
            reason="favorable_continue_no_reissue",
        )


@dataclass(frozen=True, slots=True)
class SurrogateReport:
    scenario: str
    passed: bool
    summary: dict


def run_continue_without_reissue(rules: Rules | None = None, *, seed: int = 11) -> SurrogateReport:
    """Scenario 1: Continue original plan without re-issuing even when hit by an isolated villager."""
    rules = rules or Rules.load()
    match_id = f"surrogate-continue-{seed}"
    world = World(
        Grid.plain(36, 24),
        [Slot(2, team=1, age=3, stock=(100, 0, 0, 0)), Slot(7, team=2, age=3)],
        seed=seed,
        rules=rules,
        hz=4,
        limit_s=20.0,
    )
    knight = world.spawn(2, "knight", (12.0, 12.0))
    villager = world.spawn(7, "villager", (13.4, 12.0))
    world.issue({7: [Order(villager, "guard")]})
    bus = CommandControl(world)
    bridge = CommandControlHostBridge(match_id, 2, bus)
    evaluator = SurrogateRaidEvaluator(rules)
    machine = TaskStateMachine(match_id, 2, config=TaskConfig(event_debounce_ticks=1), evaluator=evaluator)

    obs0 = observe_seat(match_id, world.observe(2), rules)
    target_id = obs0.visible_contacts[0].contact_id
    machine.register_goal(Goal(
        goal_id="g-raid",
        match_id=match_id,
        seat=2,
        kind="raid",
        target_contact_id=target_id,
        preferred_units=(knight,),
        lease_kind=LeaseKind.SQUAD,
    ))
    cand = PlanCandidate(
        plan_id="raid_direct",
        orders=(UnitOrderSpec(knight, "attack", target_id=target_id),),
        route_tag="route_direct",
        route_safe=True,
    )
    outcome = machine.propose_task(
        TaskProposalRequest(
            goal_id="g-raid",
            controller="surrogate_raid",
            unit_ids=(knight,),
            lease_kind=LeaseKind.SQUAD,
            candidate=cand,
            lease_ttl_ticks=60,
            commitment_ticks=8,
        ),
        obs0,
    )
    assert outcome.accepted and outcome.lease_directive and outcome.order_proposal
    task_id = outcome.task.task_id
    bridge.apply_directives((outcome.lease_directive,))
    bridge.submit_proposals((outcome.order_proposal,))

    prev_hp = obs0.own_unit(knight).hp
    under_attack_events = 0
    total_proposals = 1
    receipts: tuple[HostReceipt, ...] = ()

    for step_idx in range(36):
        cc_receipts = bus.step()
        receipts = bridge.translate_receipts(cc_receipts)
        obs = observe_seat(match_id, world.observe(2), rules)
        u = obs.own_unit(knight)
        events: list[TaskEvent] = []
        if u is not None and u.hp < prev_hp:
            under_attack_events += 1
            events.append(TaskEvent(
                event_id=f"ev-hit-{step_idx}",
                match_id=match_id,
                seat=2,
                tick=obs.tick,
                kind=EventKind.UNDER_ATTACK,
                cause_key=f"under_attack:unit:{knight}",
                subject_units=(knight,),
                task_id=task_id,
            ))
            prev_hp = u.hp
        res = machine.step(obs, events=events, receipts=receipts)
        bridge.apply_directives(res.lease_directives)
        bridge.submit_proposals(res.order_proposals)
        total_proposals += len(res.order_proposals)
        if machine.get_task(task_id).state == TaskState.COMPLETED:
            # Settle final lease release
            cc_rel = bus.step()
            machine.step(observe_seat(match_id, world.observe(2), rules),
                         receipts=bridge.translate_receipts(cc_rel))
            break

    audit(world)
    task = machine.get_task(task_id)
    passed = (
        task.state == TaskState.COMPLETED
        and under_attack_events >= 1
        and evaluator.under_attack_evaluations >= 1
        and total_proposals == 1
        and len(bridge.sent_proposals) == 1
        and villager not in world.units
        and knight in world.units
    )
    return SurrogateReport(
        scenario="continue_without_reissue",
        passed=passed,
        summary={
            "task_state": task.state.value,
            "under_attack_events": under_attack_events,
            "under_attack_evaluations": evaluator.under_attack_evaluations,
            "total_proposals": total_proposals,
            "host_sent_proposals": len(bridge.sent_proposals),
            "bait_killed": villager not in world.units,
            "knight_hp": world.units[knight].hp if knight in world.units else 0.0,
        },
    )


def run_pause_and_resume_after_change(rules: Rules | None = None, *, seed: int = 11) -> SurrogateReport:
    """Scenario 2: Pause on defense hazard, block unsafe old replay, re-plan & resume after clearance."""
    rules = rules or Rules.load()
    match_id = f"surrogate-pause-resume-{seed}"
    world = World(
        Grid.plain(44, 24),
        [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
        seed=seed,
        rules=rules,
        hz=4,
        limit_s=30.0,
    )
    knight = world.spawn(2, "knight", (12.0, 12.0))
    scout = world.spawn(2, "scout", (19.0, 16.0))
    world.issue({2: [Order(scout, "guard")]})
    bait = world.spawn(7, "villager", (19.0, 12.0))
    tower = world.spawn(7, "tower", (24.0, 12.0))
    world.issue({7: [Order(bait, "idle")]})

    bus = CommandControl(world)
    bridge = CommandControlHostBridge(match_id, 2, bus)
    evaluator = SurrogateRaidEvaluator(rules, attempt_illegal_replay_once=True)
    machine = TaskStateMachine(match_id, 2, config=TaskConfig(event_debounce_ticks=1), evaluator=evaluator)

    obs0 = observe_seat(match_id, world.observe(2), rules)
    bait_contact = next(c.contact_id for c in obs0.visible_contacts if c.kind == "villager")
    machine.register_goal(Goal(
        goal_id="g-raid",
        match_id=match_id,
        seat=2,
        kind="raid",
        target_contact_id=bait_contact,
        preferred_units=(knight,),
        lease_kind=LeaseKind.SQUAD,
    ))
    cand0 = PlanCandidate(
        plan_id="raid_direct",
        orders=(UnitOrderSpec(knight, "attack", target_id=bait_contact),),
        route_tag="route_direct",
        route_safe=True,
    )
    outcome = machine.propose_task(
        TaskProposalRequest(
            goal_id="g-raid",
            controller="surrogate_raid",
            unit_ids=(knight,),
            lease_kind=LeaseKind.SQUAD,
            candidate=cand0,
            lease_ttl_ticks=80,
            commitment_ticks=12,
        ),
        obs0,
    )
    assert outcome.accepted and outcome.lease_directive and outcome.order_proposal
    task_id = outcome.task.task_id
    first_lease_id = outcome.lease.lease_id
    first_grant_seq = outcome.lease.grant_seq
    bridge.apply_directives((outcome.lease_directive,))
    bridge.submit_proposals((outcome.order_proposal,))

    paused_tick = None
    blocked_resume_seen = False
    resumed_lease_id = None
    resumed_grant_seq = None
    hazard_cleared_sent = False
    tower_cleared = False

    for step_idx in range(60):
        cc_receipts = bus.step()
        receipts = bridge.translate_receipts(cc_receipts)
        view = world.observe(2)
        base_obs = observe_seat(match_id, view, rules)
        hazard_now = detect_visible_defense_hazard(base_obs, rules, knight)
        active_haz = ("route_hazard:defense",) if hazard_now else ()
        cleared = ("route_hazard:defense",) if (tower_cleared and not hazard_now) else ()
        obs = observe_seat(match_id, view, rules, active_hazards=active_haz, cleared_causes=cleared)

        events: list[TaskEvent] = []
        task = machine.get_task(task_id)
        if task.state == TaskState.EXECUTING and hazard_now:
            events.append(TaskEvent(
                event_id=f"ev-haz-{step_idx}",
                match_id=match_id,
                seat=2,
                tick=obs.tick,
                kind=EventKind.HAZARD_DETECTED,
                cause_key="route_hazard:defense",
                subject_units=(knight,),
                task_id=task_id,
            ))
        elif task.state == TaskState.PAUSED and paused_tick is not None:
            if not blocked_resume_seen and obs.tick >= paused_tick + 2:
                # Probe resume while hazard is STILL active -> must be blocked!
                events.append(TaskEvent(
                    event_id=f"ev-resume-probe-{step_idx}",
                    match_id=match_id,
                    seat=2,
                    tick=obs.tick,
                    kind=EventKind.RESUME_CHECK,
                    cause_key="route_hazard:defense",
                    subject_units=(knight,),
                    task_id=task_id,
                ))
            elif blocked_resume_seen and not tower_cleared and obs.tick >= paused_tick + 4:
                # Battlefield condition changes: blocking tower destroyed!
                if tower in world.units:
                    world.kill(world.units[tower], 0)
                tower_cleared = True
            elif tower_cleared and not hazard_cleared_sent:
                hazard_cleared_sent = True
                events.append(TaskEvent(
                    event_id=f"ev-clear-{step_idx}",
                    match_id=match_id,
                    seat=2,
                    tick=obs.tick,
                    kind=EventKind.HAZARD_CLEARED,
                    cause_key="route_hazard:defense",
                    subject_units=(knight,),
                    task_id=task_id,
                ))

        res = machine.step(obs, events=events, receipts=receipts)
        bridge.apply_directives(res.lease_directives)
        bridge.submit_proposals(res.order_proposals)

        if any(t.kind == TransitionKind.PAUSE for t in res.transitions):
            paused_tick = obs.tick
        if any(t.kind == TransitionKind.RESUME_BLOCKED for t in res.transitions):
            blocked_resume_seen = True
        if any(t.kind == TransitionKind.RESUME for t in res.transitions):
            t_now = machine.get_task(task_id)
            resumed_lease_id = t_now.active_lease_id
            resumed_grant_seq = t_now.active_lease_grant_seq

        if machine.get_task(task_id).state == TaskState.COMPLETED:
            cc_rel = bus.step()
            machine.step(observe_seat(match_id, world.observe(2), rules),
                         receipts=bridge.translate_receipts(cc_rel))
            break

    audit(world)
    task = machine.get_task(task_id)
    first_lease = machine.get_lease(first_lease_id)
    passed = (
        paused_tick is not None
        and blocked_resume_seen
        and resumed_lease_id is not None
        and resumed_lease_id > first_lease_id
        and first_lease.revoke_seq is not None
        and resumed_grant_seq > first_lease.revoke_seq > first_grant_seq
        and task.resume_count == 1
        and task.plan_id == "raid_replanned_safe"
        and len(task.last_recomparison_candidates) >= 2
        and task.state == TaskState.COMPLETED
        and knight in world.units
        and bait not in world.units
    )
    return SurrogateReport(
        scenario="pause_and_resume_after_change",
        passed=passed,
        summary={
            "paused_tick": paused_tick,
            "blocked_resume_seen": blocked_resume_seen,
            "first_lease_id": first_lease_id,
            "first_grant_seq": first_grant_seq,
            "first_revoke_seq": first_lease.revoke_seq,
            "resumed_lease_id": resumed_lease_id,
            "resumed_grant_seq": resumed_grant_seq,
            "resume_count": task.resume_count,
            "final_plan_id": task.plan_id,
            "compared_candidates": task.last_recomparison_candidates,
            "task_state": task.state.value,
            "knight_hp": world.units[knight].hp if knight in world.units else 0.0,
            "bait_killed": bait not in world.units,
        },
    )


def run_abandon_when_blocked(rules: Rules | None = None, *, seed: int = 11) -> SurrogateReport:
    """Scenario 3: Pause on persistent defense hazard, block replay, abandon & yield to base."""
    rules = rules or Rules.load()
    match_id = f"surrogate-abandon-blocked-{seed}"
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
    world.issue({2: [Order(scout, "guard")]})
    bait = world.spawn(7, "villager", (19.0, 12.0))
    world.spawn(7, "town_center", (24.0, 12.0), garrison=8)
    world.issue({7: [Order(bait, "idle")]})

    bus = CommandControl(world)
    bridge = CommandControlHostBridge(match_id, 2, bus)
    evaluator = SurrogateRaidEvaluator(
        rules, attempt_illegal_replay_once=True, abandon_after_blocked_checks=2
    )
    machine = TaskStateMachine(match_id, 2, config=TaskConfig(event_debounce_ticks=1), evaluator=evaluator)

    obs0 = observe_seat(match_id, world.observe(2), rules)
    bait_contact = next(c.contact_id for c in obs0.visible_contacts if c.kind == "villager")
    machine.register_goal(Goal(
        goal_id="g-raid",
        match_id=match_id,
        seat=2,
        kind="raid",
        target_contact_id=bait_contact,
        preferred_units=(knight,),
        lease_kind=LeaseKind.SQUAD,
    ))
    cand0 = PlanCandidate(
        plan_id="raid_direct",
        orders=(UnitOrderSpec(knight, "attack", target_id=bait_contact),),
        route_tag="route_direct",
        route_safe=True,
    )
    outcome = machine.propose_task(
        TaskProposalRequest(
            goal_id="g-raid",
            controller="surrogate_raid",
            unit_ids=(knight,),
            lease_kind=LeaseKind.SQUAD,
            candidate=cand0,
            lease_ttl_ticks=80,
        ),
        obs0,
    )
    assert outcome.accepted and outcome.lease_directive and outcome.order_proposal
    task_id = outcome.task.task_id
    bridge.apply_directives((outcome.lease_directive,))
    bridge.submit_proposals((outcome.order_proposal,))

    init_hp = world.units[knight].hp
    blocked_resume_seen = False
    yields_seen = []

    for step_idx in range(30):
        cc_receipts = bus.step()
        receipts = bridge.translate_receipts(cc_receipts)
        view = world.observe(2)
        base_obs = observe_seat(match_id, view, rules)
        hazard_now = detect_visible_defense_hazard(base_obs, rules, knight)
        obs = observe_seat(
            match_id, view, rules,
            active_hazards=("route_hazard:defense",) if hazard_now else (),
        )
        events: list[TaskEvent] = []
        task = machine.get_task(task_id)
        if task.state == TaskState.EXECUTING and hazard_now:
            events.append(TaskEvent(
                event_id=f"ev-haz-{step_idx}",
                match_id=match_id,
                seat=2,
                tick=obs.tick,
                kind=EventKind.HAZARD_DETECTED,
                cause_key="route_hazard:defense",
                subject_units=(knight,),
                task_id=task_id,
            ))
        elif task.state == TaskState.PAUSED:
            events.append(TaskEvent(
                event_id=f"ev-check-{step_idx}",
                match_id=match_id,
                seat=2,
                tick=obs.tick,
                kind=EventKind.RESUME_CHECK,
                cause_key="route_hazard:defense",
                subject_units=(knight,),
                task_id=task_id,
            ))
        res = machine.step(obs, events=events, receipts=receipts)
        bridge.apply_directives(res.lease_directives)
        bridge.submit_proposals(res.order_proposals)
        yields_seen.extend(res.base_yields)
        if any(t.kind == TransitionKind.RESUME_BLOCKED for t in res.transitions):
            blocked_resume_seen = True
        if machine.get_task(task_id).state == TaskState.ABANDONED:
            break

    audit(world)
    task = machine.get_task(task_id)
    passed = (
        blocked_resume_seen
        and task.state == TaskState.ABANDONED
        and task.last_reason == "blockage_unresolved"
        and len(bridge.sent_proposals) == 1
        and knight in world.units
        and world.units[knight].hp == init_hp
        and any(y.task_id == task_id and y.reason == "blockage_unresolved" for y in yields_seen)
        and machine.owner_of(knight) is None
    )
    return SurrogateReport(
        scenario="abandon_when_blocked",
        passed=passed,
        summary={
            "blocked_resume_seen": blocked_resume_seen,
            "task_state": task.state.value,
            "last_reason": task.last_reason,
            "host_sent_proposals": len(bridge.sent_proposals),
            "knight_hp_lost": init_hp - (world.units[knight].hp if knight in world.units else 0.0),
            "owner_after_abandon": machine.owner_of(knight),
        },
    )


def run_no_preemption_contention_and_unknown(rules: Rules | None = None, *, seed: int = 11) -> SurrogateReport:
    """Scenario 4: Neither competing authorization nor unknown host receipts allow preemption."""
    rules = rules or Rules.load()
    match_id = f"surrogate-no-preemption-{seed}"
    world = World(
        Grid.plain(36, 24),
        [Slot(2, team=1, age=3, stock=(200, 0, 0, 0)), Slot(7, team=2, age=3)],
        seed=seed,
        rules=rules,
        hz=4,
        limit_s=20.0,
    )
    tc = world.spawn(2, "town_center", (8.0, 12.0))
    knight = world.spawn(2, "knight", (13.0, 12.0))
    world.spawn(7, "villager", (18.0, 12.0))
    bus = CommandControl(world)
    bridge = CommandControlHostBridge(match_id, 2, bus)
    machine = TaskStateMachine(match_id, 2)

    obs0 = observe_seat(match_id, world.observe(2), rules)
    machine.register_goal(Goal("g-sq-a", match_id, 2, "raid", preferred_units=(knight,)))
    machine.register_goal(Goal("g-sq-b", match_id, 2, "escort", preferred_units=(knight,)))
    machine.register_goal(Goal("g-q-1", match_id, 2, "produce", lease_kind=LeaseKind.QUEUE, preferred_units=(tc,)))
    machine.register_goal(Goal("g-q-2", match_id, 2, "produce_rival", lease_kind=LeaseKind.QUEUE, preferred_units=(tc,)))

    # Part A: Competing squad proposals on same tick -> at most one owner, loser denied!
    sq_a, sq_b = machine.propose_batch((
        TaskProposalRequest(
            goal_id="g-sq-a",
            controller="raid_a",
            unit_ids=(knight,),
            lease_kind=LeaseKind.SQUAD,
            candidate=PlanCandidate("move_a", (UnitOrderSpec(knight, "move", point=(15.0, 12.0)),)),
        ),
        TaskProposalRequest(
            goal_id="g-sq-b",
            controller="escort_b",
            unit_ids=(knight,),
            lease_kind=LeaseKind.SQUAD,
            candidate=PlanCandidate("move_b", (UnitOrderSpec(knight, "move", point=(10.0, 12.0)),)),
        ),
    ), obs0)
    assert sq_a.accepted and not sq_b.accepted and sq_b.reason == "lease_denied:unit_already_owned"

    # Part B: Queue training order gets commit-then-TimeoutError -> unknown_hold blocks preemption!
    q1 = machine.propose_task(
        TaskProposalRequest(
            goal_id="g-q-1",
            controller="eco_1",
            unit_ids=(tc,),
            lease_kind=LeaseKind.QUEUE,
            candidate=PlanCandidate("train_v1", (UnitOrderSpec(tc, "train", item="villager"),)),
        ),
        obs0,
    )
    assert q1.accepted and q1.lease_directive and q1.order_proposal
    bridge.apply_directives((sq_a.lease_directive, q1.lease_directive))
    bridge.submit_proposals((sq_a.order_proposal, q1.order_proposal))

    real_issue = world.issue

    def commit_then_timeout(batch):
        real_issue(batch)
        raise TimeoutError("lost reply")

    with patch.object(world, "issue", side_effect=commit_then_timeout):
        cc_r1 = bus.step()

    obs1 = observe_seat(match_id, world.observe(2), rules)
    res1 = machine.step(obs1, receipts=bridge.translate_receipts(cc_r1))
    bridge.apply_directives(res1.lease_directives)

    # Attempt immediate competing acquisition on TC while unknown_hold is active -> MUST BE DENIED!
    q2_denied = machine.propose_task(
        TaskProposalRequest(
            goal_id="g-q-2",
            controller="eco_2",
            unit_ids=(tc,),
            lease_kind=LeaseKind.QUEUE,
            candidate=PlanCandidate("train_v2", (UnitOrderSpec(tc, "train", item="villager"),)),
        ),
        obs1,
    )

    # Next tick: host settles preserve_queue and emits released -> now ownership clears!
    cc_r2 = bus.step()
    obs2 = observe_seat(match_id, world.observe(2), rules)
    res2 = machine.step(obs2, receipts=bridge.translate_receipts(cc_r2))
    bridge.apply_directives(res2.lease_directives)

    # After host confirmed release, fresh lease succeeds with grant_seq > old revoke_seq!
    q2_after = machine.propose_task(
        TaskProposalRequest(
            goal_id="g-q-2",
            controller="eco_2",
            unit_ids=(tc,),
            lease_kind=LeaseKind.QUEUE,
            candidate=PlanCandidate("train_v2_after", (UnitOrderSpec(tc, "train", item="villager"),)),
        ),
        obs2,
    )
    assert q2_after.accepted and q2_after.lease_directive and q2_after.order_proposal
    bridge.apply_directives((q2_after.lease_directive,))
    bridge.submit_proposals((q2_after.order_proposal,))
    cc_r3 = bus.step()
    obs3 = observe_seat(match_id, world.observe(2), rules)
    machine.step(obs3, receipts=bridge.translate_receipts(cc_r3))

    audit(world)
    q1_lease = machine.get_lease(q1.lease.lease_id)
    spent_food = world.players[2].totals.get("spent", [0, 0, 0, 0])[0]
    passed = (
        sq_a.accepted
        and not sq_b.accepted
        and sq_b.reason == "lease_denied:unit_already_owned"
        and machine.get_task(q1.task.task_id).state == TaskState.OUT_OF_CONTROL
        and not q2_denied.accepted
        and q2_denied.reason == "lease_denied:unknown_hold"
        and any(y.lease_id == q1.lease.lease_id and not y.ownership_settled for y in res1.base_yields)
        and any(y.lease_id == q1.lease.lease_id and y.ownership_settled for y in res2.base_yields)
        and q2_after.accepted
        and q1_lease.revoke_seq is not None
        and q2_after.lease.grant_seq > q1_lease.revoke_seq > q1_lease.grant_seq
        # 50 food for committed q1 + 50 food for freshly acquired q2_after, zero duplicate replay of q1!
        and spent_food == 100
        and world.counts["queued"] == 2
    )
    return SurrogateReport(
        scenario="no_preemption_contention_and_unknown",
        passed=passed,
        summary={
            "squad_contention_reason": sq_b.reason,
            "unknown_hold_denial_reason": q2_denied.reason,
            "q1_state": machine.get_task(q1.task.task_id).state.value,
            "q1_grant_seq": q1_lease.grant_seq,
            "q1_revoke_seq": q1_lease.revoke_seq,
            "q2_grant_seq": q2_after.lease.grant_seq,
            "queued_count": world.counts["queued"],
            "spent_food": spent_food,
        },
    )


def run_hidden_opponent_invariance(rules: Rules | None = None, *, seed: int = 11) -> SurrogateReport:
    """Scenario 5: Hidden opponent state changes (and ally-only sight) do not alter this seat's decisions."""
    rules = rules or Rules.load()
    match_id = f"surrogate-hidden-invariance-{seed}"

    def _run_branch(heavy_hidden: bool) -> dict:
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
        world.issue({6: [Order(scout_ally, "guard")]})
        bait = world.spawn(7, "villager", (16.0, 14.0))
        world.issue({7: [Order(bait, "idle")]})
        # Enemy TC inside fog of war; heavy branch boards 8 hidden villagers and spawns hidden army + tech!
        enemy_tc = world.spawn(7, "town_center", (38.0, 14.0), garrison=8 if heavy_hidden else 0)
        world.issue({7: [Order(enemy_tc, "idle")]})
        if heavy_hidden:
            hidden_bar = world.spawn(7, "barracks", (44.5, 26.5))
            world.spawn(7, "archer", (47.0, 26.5))
            world.spawn(7, "archer", (48.0, 26.5))
            world.issue({7: [Order(hidden_bar, "train", item="militia")]})

        bus = CommandControl(world)
        bridge = CommandControlHostBridge(match_id, 2, bus)
        evaluator = SurrogateRaidEvaluator(rules)
        machine = TaskStateMachine(match_id, 2, evaluator=evaluator)

        obs0 = observe_seat(match_id, world.observe(2), rules)
        bait_contact = next(c.contact_id for c in obs0.visible_contacts if c.owner == 7)
        machine.register_goal(Goal(
            goal_id="g-raid",
            match_id=match_id,
            seat=2,
            kind="raid",
            target_contact_id=bait_contact,
            preferred_units=(knight,),
            lease_kind=LeaseKind.SQUAD,
        ))
        outcome = machine.propose_task(
            TaskProposalRequest(
                goal_id="g-raid",
                controller="surrogate_raid",
                unit_ids=(knight,),
                lease_kind=LeaseKind.SQUAD,
                candidate=PlanCandidate(
                    plan_id="raid_direct",
                    orders=(UnitOrderSpec(knight, "attack", target_id=bait_contact),),
                    route_tag="route_direct",
                    route_safe=True,
                ),
                lease_ttl_ticks=60,
            ),
            obs0,
        )
        assert outcome.accepted and outcome.lease_directive and outcome.order_proposal
        bridge.apply_directives((outcome.lease_directive,))
        bridge.submit_proposals((outcome.order_proposal,))

        obs_digests = [obs0.digest()]
        proposal_trace = [(outcome.order_proposal.proposal_id, outcome.order_proposal.command_seq)]
        for _ in range(18):
            cc_receipts = bus.step()
            obs = observe_seat(match_id, world.observe(2), rules)
            obs_digests.append(obs.digest())
            res = machine.step(obs, receipts=bridge.translate_receipts(cc_receipts))
            bridge.apply_directives(res.lease_directives)
            bridge.submit_proposals(res.order_proposals)
            for p in res.order_proposals:
                proposal_trace.append((p.proposal_id, p.command_seq))

        ally_visible_count = len(world.observe(6).visible)
        audit(world)
        return {
            "obs_digests": obs_digests,
            "proposal_trace": proposal_trace,
            "state_digest": machine.state_digest(),
            "ally_visible_count": ally_visible_count,
        }

    light = _run_branch(False)
    heavy = _run_branch(True)
    passed = (
        light["obs_digests"] == heavy["obs_digests"]
        and light["proposal_trace"] == heavy["proposal_trace"]
        and light["state_digest"] == heavy["state_digest"]
        and heavy["ally_visible_count"] > light["ally_visible_count"]
    )
    return SurrogateReport(
        scenario="hidden_opponent_invariance",
        passed=passed,
        summary={
            "ticks_compared": len(light["obs_digests"]),
            "obs_identical": light["obs_digests"] == heavy["obs_digests"],
            "state_digest_light": light["state_digest"],
            "state_digest_heavy": heavy["state_digest"],
            "ally_visible_light": light["ally_visible_count"],
            "ally_visible_heavy": heavy["ally_visible_count"],
        },
    )


def run_all_surrogate_scenarios(rules: Rules | None = None, *, seed: int = 11) -> tuple[SurrogateReport, ...]:
    rules = rules or Rules.load()
    return (
        run_continue_without_reissue(rules, seed=seed),
        run_pause_and_resume_after_change(rules, seed=seed),
        run_abandon_when_blocked(rules, seed=seed),
        run_no_preemption_contention_and_unknown(rules, seed=seed),
        run_hidden_opponent_invariance(rules, seed=seed),
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run offline short surrogate task-model acceptance scenarios.")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    reports = run_all_surrogate_scenarios(seed=args.seed)
    rows = [{"scenario": r.scenario, "passed": r.passed, "summary": r.summary} for r in reports]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for r in reports:
            status = "PASS" if r.passed else "FAIL"
            print(f"[{status}] {r.scenario}: {json.dumps(r.summary, ensure_ascii=False)}")
    return 0 if all(r.passed for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
