"""Public offline short surrogate harness & same-parent counterfactual audit for training.tasks.

Offline reference harness ONLY:
- Runs short deterministic scenarios over the public ``sim`` reference rules and unmodified
  ``tools/command_control.py``, reusing ``tools/task_surrogate.py`` and
  ``tools/task_shadow_surrogate.py`` helpers.
- Provides reversible same-parent branching comparisons preserving match/seat/task/squad/event
  identity, legal candidate menus, Layer 1 suggestions, Layer 2 requests, Layer 3 host
  acceptances, Layer 4 state transitions, and Layer 5 independent seat-visible factual effects.
- Pure tactical actions do NOT require resource payments; this module NEVER modifies the
  frozen production Q payment gates in ``training/loop/comparison.py``, NEVER emits formal
  tactical Q labels (``FORMAL_TACTICAL_Q_LABELS = False``), NEVER treats short-horizon HP
  delta as a full-match outcome, NEVER claims trained AI or live game verification
  (``USES_TRAINED_WEIGHTS = False``, ``LIVE_HOST_VERIFIED = False``).
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, replace
import json
from math import hypot
from typing import Any, Callable, Mapping, Sequence

from sim import Order, Rules, Slot, View, World
from sim.economy import audit
from sim.map import Grid
from tools.command_control import CommandControl
from tools.task_model import (
    DecisionKind,
    EventKind,
    Goal,
    HostReceipt,
    LeaseDirective,
    LeaseKind,
    OrderProposal,
    ReceiptStatus,
    SeatObservation,
    TaskConfig,
    TaskEvent,
    TaskState,
    TransitionKind,
    canonical_digest,
)
from tools.task_shadow_surrogate import snapshot_from_view
from tools.task_surrogate import CommandControlHostBridge

from .controller import SeatTaskDecisionController, SquadProposalReport, TaskStepReport
from .evidence import (
    DIRECTIVE_REQUEST_KINDS,
    AcceptanceRecord,
    ActionRequestRecord,
    CausalBoundary,
    ExecutionProof,
    ObservedEffectRecord,
    StateTransitionEvidence,
    SuggestionRecord,
    request_effect_visible,
    units_visibly_holding,
)
from .menu import TaskMenuConfig
from .schema import (
    FORMAL_TACTICAL_Q_LABELS,
    LIVE_HOST_VERIFIED,
    SURROGATE_SCHEMA_VERSION,
    USES_TRAINED_WEIGHTS,
    AcceptanceProvenance,
    CausalAttributionStatus,
    TaskDecisionMoment,
    require,
)
from .scorers import (
    CandidateScorer,
    ContinueHoldBaselineScorer,
    DeterministicFeatureScorer,
    ForcedCandidateScorer,
    ScorerOutput,
)

DEFENSES = frozenset(("town_center", "castle", "tower"))


def _find_visible_contact_near(
    view: View,
    *,
    kind: str,
    near: tuple[float, float],
    max_dist: float = 2.0,
) -> int:
    for c in view.visible:
        if c.owner not in view.allies and c.kind == kind:
            if hypot(float(c.pos[0]) - near[0], float(c.pos[1]) - near[1]) <= max_dist:
                return int(c.id)
    raise ValueError(f"expected visible enemy {kind!r} near {near}")


def _seat_visible_enemies_count(view: View) -> int:
    friendly = set(view.allies) | {view.owner}
    return sum(1 for c in view.visible if c.owner not in friendly)


def _squad_positions_and_hp(
    view: View,
    unit_ids: Sequence[int],
) -> tuple[dict[int, tuple[float, float]], float, int]:
    own_map = {u.id: u for u in view.own}
    pos: dict[int, tuple[float, float]] = {}
    total_hp = 0.0
    alive = 0
    for uid in unit_ids:
        u = own_map.get(uid)
        if u is not None and u.hp > 0:
            pos[uid] = (round(float(u.pos[0]), 4), round(float(u.pos[1]), 4))
            total_hp += float(u.hp)
            alive += 1
    return pos, round(total_hp, 4), alive


def _request_effect_observed(
    ctrl: SeatTaskDecisionController,
    proof: ExecutionProof,
    unit_ids: Sequence[int],
    later_frames: Sequence[SeatObservation],
) -> bool:
    """Whether a frame at or after the proving receipts shows the request in force."""
    if not proof.proven:
        return False
    request = next(r for r in ctrl.ledger.action_requests if r.record_id == proof.request_record_id)
    proving = set(proof.acceptance_record_ids)
    since = max(a.recorded_tick for a in ctrl.ledger.acceptances if a.record_id in proving)
    frames = [obs for obs in later_frames if obs.tick >= since]
    if request.request_kind in DIRECTIVE_REQUEST_KINDS:
        return any(units_visibly_holding(unit_ids, obs) for obs in frames)
    return any(request_effect_visible(request, obs) for obs in frames)


class TaskSurrogateEnv:
    """Reversible offline short-scenario harness over World + CommandControl + Controllers."""

    def __init__(
        self,
        match_id: str,
        world: World,
        rules: Rules,
        controllers: Mapping[int, SeatTaskDecisionController],
        *,
        unit_group_maps: Mapping[int, Mapping[int, int]] | None = None,
    ) -> None:
        self.match_id = match_id
        self.world = world
        self.rules = rules
        self.bus = CommandControl(world)
        self.controllers: dict[int, SeatTaskDecisionController] = dict(controllers)
        self.bridges: dict[int, CommandControlHostBridge] = {
            seat: CommandControlHostBridge(match_id, seat, self.bus)
            for seat in self.controllers
        }
        self.unit_group_maps: dict[int, dict[int, int]] = {
            seat: dict((unit_group_maps or {}).get(seat, {}))
            for seat in self.controllers
        }

    def fork(self) -> TaskSurrogateEnv:
        """Create an independent, bit-for-bit reversible clone of the entire surrogate state."""
        return copy.deepcopy(self)

    def parent_fingerprint(self) -> dict[str, Any]:
        body = {
            "schema": SURROGATE_SCHEMA_VERSION,
            "match_id": self.match_id,
            "tick": int(self.world.tick),
            "world_checksum": self.world.checksum(),
            "controllers": {
                str(seat): ctrl.state_digest()
                for seat, ctrl in sorted(self.controllers.items())
            },
        }
        return {
            **body,
            "digest": canonical_digest(body),
        }

    def snapshot_for_seat(
        self,
        seat: int,
        *,
        tick_override: int | None = None,
        time_ms_override: int | None = None,
        active_hazards: Sequence[str] = (),
        cleared_causes: Sequence[str] = (),
    ):
        view = self.world.observe(seat)
        return snapshot_from_view(
            self.match_id,
            view,
            self.rules,
            tick_override=tick_override,
            time_ms_override=time_ms_override,
            unit_group_map=self.unit_group_maps.get(seat),
            active_hazards=active_hazards,
            cleared_causes=cleared_causes,
        )

    def propose_squad_task(
        self,
        seat: int,
        *,
        goal_id: str,
        squad_id: str,
        unit_ids: Sequence[int],
        lease_kind: LeaseKind = LeaseKind.SQUAD,
        scorer: CandidateScorer | None = None,
        execute_on_host: bool = True,
        lease_ttl_ticks: int | None = 80,
        commitment_ticks: int | None = 8,
    ) -> SquadProposalReport:
        ctrl = self.controllers[seat]
        snap = self.snapshot_for_seat(seat)
        rep = ctrl.propose_squad_task(
            goal_id=goal_id,
            squad_id=squad_id,
            unit_ids=unit_ids,
            lease_kind=lease_kind,
            observation_or_frame=snap,
            scorer=scorer,
            lease_ttl_ticks=lease_ttl_ticks,
            commitment_ticks=commitment_ticks,
        )
        outcome = rep.proposal_outcome
        if outcome is not None and outcome.accepted:
            if execute_on_host:
                self._dispatch(
                    seat,
                    (outcome.lease_directive,) if outcome.lease_directive is not None else (),
                    (outcome.order_proposal,) if outcome.order_proposal is not None else (),
                    tick=snap.tick,
                )
            elif outcome.order_proposal is not None:
                ctrl.record_unexecuted_proposals(
                    (outcome.order_proposal.proposal_id,),
                    tick=snap.tick,
                    provenance=AcceptanceProvenance.SHADOW_UNEXECUTED,
                    reason="not_submitted_to_host",
                )
        return rep

    def _dispatch(
        self,
        seat: int,
        directives: Sequence[LeaseDirective],
        proposals: Sequence[OrderProposal],
        *,
        tick: int,
    ) -> None:
        """Hand requests to the host and mark as submitted only what the bridge really sent."""
        ctrl, bridge = self.controllers[seat], self.bridges[seat]
        bridge.apply_directives(directives)
        ungranted = {lease_id for lease_id, _ in bridge.grant_errors}
        ctrl.mark_directives_submitted([d for d in directives if d.lease_id not in ungranted])
        already = len(bridge.sent_proposals)
        bridge.submit_proposals(proposals)
        sent = {p.proposal_id for p in bridge.sent_proposals[already:]}
        ctrl.mark_proposals_submitted([p.proposal_id for p in proposals if p.proposal_id in sent])
        unsent = [p.proposal_id for p in proposals if p.proposal_id not in sent]
        if unsent:
            ctrl.record_unexecuted_proposals(
                unsent,
                tick=tick,
                provenance=AcceptanceProvenance.NOT_SUBMITTED_TO_HOST,
                reason="host_lease_unavailable",
            )

    def step_all(
        self,
        *,
        seat_events: Mapping[int, Sequence[TaskEvent]] | None = None,
        seat_scorers: Mapping[int, CandidateScorer] | None = None,
        execute_on_host_by_seat: Mapping[int, bool] | None = None,
        tick_overrides: Mapping[int, int] | None = None,
        time_ms_overrides: Mapping[int, int] | None = None,
        advance_world: bool = True,
        receipt_filter: Callable[[int, tuple[HostReceipt, ...]], tuple[HostReceipt, ...]] | None = None,
    ) -> dict[int, TaskStepReport]:
        cc_receipts = self.bus.step() if advance_world else ()
        reports: dict[int, TaskStepReport] = {}
        exec_map = execute_on_host_by_seat or {}
        for seat in sorted(self.controllers):
            ctrl = self.controllers[seat]
            bridge = self.bridges[seat]
            receipts = bridge.translate_receipts(cc_receipts) if advance_world else ()
            if receipt_filter is not None:
                receipts = receipt_filter(seat, receipts)
            snap = self.snapshot_for_seat(
                seat,
                tick_override=(tick_overrides or {}).get(seat),
                time_ms_override=(time_ms_overrides or {}).get(seat),
            )
            rep = ctrl.step(
                snap,
                external_events=(seat_events or {}).get(seat, ()),
                receipts=receipts,
                receipt_provenance=AcceptanceProvenance.OFFLINE_COMMAND_CONTROL_SURROGATE,
                scorer=(seat_scorers or {}).get(seat),
            )
            do_exec = exec_map.get(seat, True)
            if do_exec:
                self._dispatch(
                    seat,
                    rep.machine_result.lease_directives,
                    rep.machine_result.order_proposals,
                    tick=snap.tick,
                )
            else:
                if rep.machine_result.order_proposals:
                    ctrl.record_unexecuted_proposals(
                        tuple(p.proposal_id for p in rep.machine_result.order_proposals),
                        tick=snap.tick,
                        provenance=AcceptanceProvenance.SHADOW_UNEXECUTED,
                        reason="not_submitted_to_host",
                    )
            reports[seat] = rep
        return reports


@dataclass(frozen=True, slots=True)
class BranchArmSpec:
    """Configuration for one counterfactual arm forked from an identical parent state."""
    arm_name: str
    candidate_id: str
    execute_on_host: bool = True
    inject_external_override: bool = False
    continuation_scorer: CandidateScorer | None = None


@dataclass(frozen=True, slots=True)
class BranchComparisonArm:
    """Full 5-layer audited outcome for one counterfactual arm from a shared parent."""
    arm_name: str
    branch_id: str
    candidate_id: str
    execute_on_host: bool
    parent_moment_id: str
    suggestion: SuggestionRecord
    action_requests: tuple[ActionRequestRecord, ...]
    acceptances: tuple[AcceptanceRecord, ...]
    state_transitions: tuple[StateTransitionEvidence, ...]
    execution_proof: ExecutionProof
    observed_effect: ObservedEffectRecord
    final_world_checksum: str
    final_controller_digest: str


@dataclass(frozen=True, slots=True)
class SameParentComparisonReport:
    """Reversible same-parent counterfactual comparison report (NO formal tactical Q labels)."""
    schema: str
    match_id: str
    match_generation: int
    seat: int
    task_id: str
    squad_id: str
    decision_tick: int
    horizon_ticks: int
    parent_digest_before: str
    parent_digest_after: str
    parent_unchanged: bool
    parent_moment: TaskDecisionMoment
    arms: tuple[BranchComparisonArm, ...]
    uses_trained_weights: bool = USES_TRAINED_WEIGHTS
    live_verified: bool = LIVE_HOST_VERIFIED
    formal_tactical_q_labels: bool = FORMAL_TACTICAL_Q_LABELS


def compare_same_parent_candidates(
    env: TaskSurrogateEnv,
    *,
    seat: int,
    task_id: str,
    arms: Sequence[BranchArmSpec],
    horizon_ticks: int = 12,
    parent_events: Sequence[TaskEvent] = (),
) -> SameParentComparisonReport:
    """Fork independent reversible arms from the exact same parent state and audit all 5 layers."""
    require(len(arms) >= 2, "same-parent comparison requires at least 2 arms")
    require(type(horizon_ticks) is int and horizon_ticks >= 1, "horizon_ticks must be positive int")
    parent_before = env.parent_fingerprint()

    # Probe exact parent decision moment on an isolated throwaway fork (zero parent mutation!)
    probe = env.fork()
    probe_rep = probe.step_all(
        seat_events={seat: parent_events} if parent_events else None,
    )[seat]
    parent_moment = next(
        (m for m in probe_rep.moments if m.intent.task_id == task_id),
        None,
    )
    require(parent_moment is not None, f"no decision moment triggered for task {task_id!r} at parent tick")
    squad_id = parent_moment.squad.squad_id
    unit_ids = parent_moment.squad.unit_ids
    goal_id = parent_moment.intent.goal_id

    arm_results: list[BranchComparisonArm] = []
    seen_branch_ids: set[str] = set()

    for spec in arms:
        child = env.fork()
        ctrl = child.controllers[seat]
        pre_counts = dict(child.world.counts)

        # Capture seat-visible baseline right at the decision moment (after 1st step advances world)
        forced = ForcedCandidateScorer(
            spec.candidate_id,
            continuation=spec.continuation_scorer or DeterministicFeatureScorer("balanced"),
            target_task_id=task_id,
        )
        rep0 = child.step_all(
            seat_events={seat: parent_events} if parent_events else None,
            seat_scorers={seat: forced},
            execute_on_host_by_seat={seat: spec.execute_on_host},
        )[seat]

        arm_moment = next((m for m in rep0.moments if m.intent.task_id == task_id), None)
        require(arm_moment is not None and arm_moment.moment_id == parent_moment.moment_id,
                f"arm {spec.arm_name!r} diverged from parent decision moment")
        arm_sug = next(s for s in rep0.suggestions if s.moment_id == parent_moment.moment_id)

        start_view = child.world.observe(seat)
        start_pos, start_hp, start_alive = _squad_positions_and_hp(start_view, unit_ids)
        vis_enemies_start = _seat_visible_enemies_count(start_view)
        goal_obj = ctrl.machine.get_goal(goal_id)
        target_cid = goal_obj.target_contact_id if goal_obj is not None else None
        target_vis_start = (
            any(c.id == target_cid for c in start_view.visible)
            if target_cid is not None
            else None
        )

        # Optional counterexample: inject competing external override on the squad's units
        # (use a conflicting move order so CommandControl/TaskStateMachine detect control_lost)
        if spec.inject_external_override:
            child.world.issue({seat: [Order(uid, "move", point=(2.0, 2.0)) for uid in unit_ids]})

        all_reqs: list[ActionRequestRecord] = list(
            r for r in rep0.action_requests if r.moment_id == parent_moment.moment_id or r.task_id == task_id
        )
        all_accs: list[AcceptanceRecord] = list(
            a for a in rep0.acceptances if a.moment_id == parent_moment.moment_id or a.task_id == task_id
        )
        all_trns: list[StateTransitionEvidence] = list(
            t for t in rep0.state_transitions if t.moment_id == parent_moment.moment_id or t.task_id == task_id
        )
        hazards_seen: set[str] = set(rep0.frame.observation.active_hazards)
        prev_hp = start_hp
        under_attack_ticks = 0
        clock_fault_seen = rep0.clock_rollback
        duplicate_orders = 0
        initial_decision_proposals = [
            r for r in rep0.action_requests
            if r.moment_id == parent_moment.moment_id and r.request_kind == "order_proposal"
        ]
        if arm_sug.suggested_decision_kind == DecisionKind.CONTINUE:
            duplicate_orders += len(initial_decision_proposals)

        # Layer 5 is judged from this seat's own later frames, never from the request itself.
        later_frames = []

        # Collect any unexecuted Layer 3 logs recorded at decision tick
        if not spec.execute_on_host:
            for acc in ctrl.ledger.acceptances:
                if acc.moment_id == parent_moment.moment_id and acc not in all_accs:
                    all_accs.append(acc)

        # Continue arm for horizon_ticks
        cont_scorer = spec.continuation_scorer or DeterministicFeatureScorer("balanced")
        for _ in range(horizon_ticks):
            step_rep = child.step_all(
                seat_scorers={seat: cont_scorer},
                execute_on_host_by_seat={seat: spec.execute_on_host},
            )[seat]
            clock_fault_seen |= step_rep.clock_rollback
            if not step_rep.clock_rollback:
                later_frames.append(step_rep.frame.observation)
            hazards_seen.update(step_rep.frame.observation.active_hazards)
            all_reqs.extend(r for r in step_rep.action_requests if r.task_id == task_id)
            all_accs.extend(a for a in step_rep.acceptances if a.task_id == task_id)
            all_trns.extend(t for t in step_rep.state_transitions if t.task_id == task_id)
            cur_v = child.world.observe(seat)
            _, cur_hp, _ = _squad_positions_and_hp(cur_v, unit_ids)
            if cur_hp < prev_hp - 1e-6:
                under_attack_ticks += 1
            prev_hp = cur_hp

        audit(child.world)
        end_view = child.world.observe(seat)
        end_pos, end_hp, end_alive = _squad_positions_and_hp(end_view, unit_ids)
        vis_enemies_end = _seat_visible_enemies_count(end_view)
        target_vis_end = (
            any(c.id == target_cid for c in end_view.visible)
            if target_cid is not None
            else None
        )

        disps = [
            hypot(end_pos[u][0] - start_pos[u][0], end_pos[u][1] - start_pos[u][1])
            for u in unit_ids
            if u in start_pos and u in end_pos
        ]
        mean_disp = round(sum(disps) / len(disps), 4) if disps else 0.0

        task_now = ctrl.machine.get_task(task_id)
        final_state = task_now.state.value if task_now is not None else "missing"
        control_lost = any(
            t.transition_kind == TransitionKind.OUT_OF_CONTROL.value
            and "control_lost" in t.reason
            for t in all_trns
        )
        control_contended = any(
            t.transition_kind == TransitionKind.LEASE_DENIED.value
            for t in all_trns
        ) or control_lost
        yielded = any(
            r.request_kind == "base_yield" for r in all_reqs
        ) or final_state in (TaskState.ABANDONED.value, TaskState.OUT_OF_CONTROL.value, TaskState.INVALIDATED.value)

        # Attribute only what Layers 2-4 prove for this exact request, plus a seat-visible effect.
        proof = ctrl.ledger.prove_execution(parent_moment.moment_id)
        effect_observed = _request_effect_observed(ctrl, proof, unit_ids, later_frames)
        attr, sug_exec, unexec = ctrl.ledger.attribute_effect(
            parent_moment.moment_id,
            effect_observed=effect_observed,
            clock_fault=clock_fault_seen,
            control_lost=control_lost,
        )

        payment_occurred = any(
            child.world.counts.get(k, 0) > pre_counts.get(k, 0)
            for k in ("queued", "trained", "researched", "constructed")
        )

        effect = ObservedEffectRecord(
            record_id=ctrl.ledger.next_id("eff", seat),
            moment_id=parent_moment.moment_id,
            match_id=parent_moment.match_id,
            match_generation=parent_moment.match_generation,
            seat=seat,
            task_id=task_id,
            goal_id=goal_id,
            squad_id=squad_id,
            start_tick=parent_moment.tick,
            end_tick=int(child.world.tick),
            unit_ids=unit_ids,
            start_positions=start_pos,
            end_positions=end_pos,
            mean_displacement=mean_disp,
            start_total_hp=start_hp,
            end_total_hp=end_hp,
            hp_delta=round(end_hp - start_hp, 4),
            units_lost=max(0, start_alive - end_alive),
            under_attack_ticks=under_attack_ticks,
            final_task_state=final_state,
            completed=(final_state == TaskState.COMPLETED.value),
            abandoned=(final_state == TaskState.ABANDONED.value),
            invalidated=(final_state == TaskState.INVALIDATED.value),
            out_of_control=(final_state == TaskState.OUT_OF_CONTROL.value),
            yielded_to_base=yielded,
            visible_enemies_start=vis_enemies_start,
            visible_enemies_end=vis_enemies_end,
            visible_hazards_seen=tuple(sorted(hazards_seen)),
            target_visible_start=target_vis_start,
            target_visible_end=target_vis_end,
            causal_boundary=CausalBoundary(
                attribution_status=attr,
                suggested_plan_executed=sug_exec,
                unexecuted_proposal=unexec,
                duplicate_orders_emitted=duplicate_orders,
                control_contended=control_contended,
                control_lost=control_lost,
                clock_fault=clock_fault_seen,
                payment_occurred=payment_occurred,
                is_formal_q_label=False,
                not_full_match_outcome=True,
                evidence_source="offline_public_sim_surrogate",
                live_verified=False,
                effect_observed=effect_observed,
            ),
        )
        ctrl.ledger.add_effect(effect)
        ctrl.ledger.verify_layer_separation()

        branch_id = canonical_digest({
            "parent_digest": parent_before["digest"],
            "parent_moment_id": parent_moment.moment_id,
            "arm_name": spec.arm_name,
            "candidate_id": spec.candidate_id,
            "execute_on_host": spec.execute_on_host,
            "inject_external_override": spec.inject_external_override,
        })
        require(branch_id not in seen_branch_ids, f"duplicate branch arm: {spec.arm_name!r}")
        seen_branch_ids.add(branch_id)

        arm_results.append(BranchComparisonArm(
            arm_name=spec.arm_name,
            branch_id=branch_id,
            candidate_id=spec.candidate_id,
            execute_on_host=spec.execute_on_host,
            parent_moment_id=parent_moment.moment_id,
            suggestion=arm_sug,
            action_requests=tuple(all_reqs),
            acceptances=tuple(all_accs),
            state_transitions=tuple(all_trns),
            execution_proof=proof,
            observed_effect=effect,
            final_world_checksum=child.world.checksum(),
            final_controller_digest=ctrl.state_digest(),
        ))

    parent_after = env.parent_fingerprint()
    report = SameParentComparisonReport(
        schema=SURROGATE_SCHEMA_VERSION,
        match_id=parent_moment.match_id,
        match_generation=parent_moment.match_generation,
        seat=seat,
        task_id=task_id,
        squad_id=squad_id,
        decision_tick=parent_moment.tick,
        horizon_ticks=horizon_ticks,
        parent_digest_before=parent_before["digest"],
        parent_digest_after=parent_after["digest"],
        parent_unchanged=(parent_before["digest"] == parent_after["digest"]),
        parent_moment=parent_moment,
        arms=tuple(arm_results),
    )
    verify_same_parent_comparison(report)
    return report


def verify_same_parent_comparison(report: SameParentComparisonReport) -> None:
    """Strictly verify parent immutability, shared moment identity, and 5-layer invariants."""
    require(report.schema == SURROGATE_SCHEMA_VERSION, "invalid comparison schema")
    require(report.parent_unchanged and report.parent_digest_before == report.parent_digest_after,
            "parent state was mutated during counterfactual comparison")
    require(report.uses_trained_weights is False, "trained weights forbidden in T5 prep")
    require(report.live_verified is False, "offline comparison cannot claim live_verified")
    require(report.formal_tactical_q_labels is False, "cannot claim formal tactical Q labels")
    require(len(report.arms) >= 2, "comparison needs >= 2 arms")
    seen_ids: set[str] = set()
    pm = report.parent_moment
    for arm in report.arms:
        require(arm.branch_id not in seen_ids, "duplicate branch_id")
        seen_ids.add(arm.branch_id)
        require(arm.parent_moment_id == pm.moment_id, "arm parent_moment_id mismatch")
        require(arm.suggestion.moment_id == pm.moment_id, "arm suggestion moment_id mismatch")
        require(arm.suggestion.is_static_suggestion_only is True, "suggestion layer violated")
        require(arm.suggestion.uses_trained_weights is False, "trained weights violated")
        eff = arm.observed_effect
        require(
            eff.moment_id == pm.moment_id
            and eff.match_id == report.match_id
            and eff.match_generation == report.match_generation
            and eff.seat == report.seat
            and eff.task_id == report.task_id
            and eff.squad_id == report.squad_id,
            "arm observed_effect identity mismatch",
        )
        cb = eff.causal_boundary
        require(cb.is_formal_q_label is False and cb.not_full_match_outcome is True
                and cb.live_verified is False, "causal boundary flag violated")
        if cb.suggested_plan_executed:
            accs = {a.record_id: a for a in arm.acceptances}
            trns = {t.record_id: t for t in arm.state_transitions}
            require(
                arm.execute_on_host and arm.execution_proof.proven
                and arm.execution_proof.moment_id == pm.moment_id
                and bool(arm.execution_proof.acceptance_record_ids)
                and set(arm.execution_proof.acceptance_record_ids) <= set(accs)
                and set(arm.execution_proof.transition_record_ids) <= set(trns),
                "arm claims execution without its own verified receipts and transitions",
            )
        if cb.unexecuted_proposal:
            require(arm.execution_proof.moment_id == pm.moment_id
                    and (arm.execution_proof.never_executed or arm.suggestion.fallback_triggered),
                    "arm claims non-execution without evidence for every unit")
        if not arm.execute_on_host:
            require(cb.suggested_plan_executed is False, "unexecuted arm falsely marked as executed")
            require(
                cb.unexecuted_proposal is True
                or cb.attribution_status in (
                    CausalAttributionStatus.CONTINUE_NO_NEW_ORDER_OBSERVED,
                    CausalAttributionStatus.NO_HOST_ACTION_REQUIRED,
                )
                or arm.suggestion.suggested_decision_kind == DecisionKind.CONTINUE,
                "unexecuted arm must be recorded as unexecuted",
            )


@dataclass(frozen=True, slots=True)
class TaskSurrogateScenarioReport:
    scenario: str
    passed: bool
    summary: dict[str, Any]


def run_independent_squads_same_goal_type(
    rules: Rules | None = None, *, seed: int = 11
) -> TaskSurrogateScenarioReport:
    """Scenario 1: Same goal type ('raid') on two squads in one seat yields independent decisions."""
    rules = rules or Rules.load()
    match_id = f"t5-indep-squads-{seed}"
    world = World(
        Grid.plain(48, 28),
        [Slot(2, team=1, age=3, stock=(100, 0, 0, 0)), Slot(7, team=2, age=3)],
        seed=seed,
        rules=rules,
        hz=4,
        limit_s=25.0,
    )
    # Squad Alpha (slot 1): knight approaching bait near visible enemy tower -> pauses on hazard
    k_alpha = world.spawn(2, "knight", (10.0, 20.0))
    scout = world.spawn(2, "scout", (19.0, 24.0))
    world.issue({2: [Order(scout, "guard")]})
    bait_alpha = world.spawn(7, "villager", (19.0, 20.0))
    world.spawn(7, "tower", (24.0, 20.0))
    world.issue({7: [Order(bait_alpha, "idle")]})

    # Squad Beta (slot 2): knight fighting isolated villager -> UNDER_ATTACK -> CONTINUE, no reissue
    k_beta = world.spawn(2, "knight", (10.0, 6.0))
    v_beta = world.spawn(7, "villager", (11.4, 6.0))
    world.issue({7: [Order(v_beta, "guard")]})

    ctrl = SeatTaskDecisionController(
        match_id,
        2,
        task_config=TaskConfig(event_debounce_ticks=1),
        menu_config=TaskMenuConfig(defense_danger_radius=7.5),
        scorer=DeterministicFeatureScorer("balanced"),
        evidence_source="offline_public_sim_surrogate",
        hazard_margin=1.5,
    )
    env = TaskSurrogateEnv(
        match_id,
        world,
        rules,
        {2: ctrl},
        unit_group_maps={2: {k_alpha: 1, k_beta: 2}},
    )

    v0 = world.observe(2)
    c_alpha = _find_visible_contact_near(v0, kind="villager", near=(19.0, 20.0))
    c_beta = _find_visible_contact_near(v0, kind="villager", near=(11.4, 6.0))

    ctrl.register_goal(Goal(
        "g-raid-alpha", match_id, 2, "raid",
        target_contact_id=c_alpha, preferred_units=(k_alpha,),
    ))
    ctrl.register_goal(Goal(
        "g-raid-beta", match_id, 2, "raid",
        target_contact_id=c_beta, preferred_units=(k_beta,),
    ))

    p_alpha = env.propose_squad_task(
        2, goal_id="g-raid-alpha", squad_id="squad_alpha", unit_ids=(k_alpha,),
        commitment_ticks=8,
    )
    p_beta = env.propose_squad_task(
        2, goal_id="g-raid-beta", squad_id="squad_beta", unit_ids=(k_beta,),
        commitment_ticks=8,
    )
    assert p_alpha.proposal_outcome and p_alpha.proposal_outcome.accepted
    assert p_beta.proposal_outcome and p_beta.proposal_outcome.accepted
    t_alpha = p_alpha.proposal_outcome.task.task_id
    t_beta = p_beta.proposal_outcome.task.task_id

    for _ in range(36):
        env.step_all()
        if ctrl.machine.get_task(t_beta).state == TaskState.COMPLETED:
            break

    audit(world)
    ctrl.ledger.verify_layer_separation()
    alpha_corr = ctrl.ledger.correlate(seat=2, squad_id="squad_alpha")
    beta_corr = ctrl.ledger.correlate(seat=2, squad_id="squad_beta")

    alpha_initial_cand = p_alpha.scorer_result.selected_candidate.candidate_id
    beta_initial_cand = p_beta.scorer_result.selected_candidate.candidate_id
    beta_order_proposals = [
        r for r in beta_corr["action_requests"] if r.request_kind == "order_proposal"
    ]
    beta_continue_noops = [
        r for r in beta_corr["action_requests"] if r.request_kind == "no_order_continue"
    ]
    alpha_task = ctrl.machine.get_task(t_alpha)
    beta_task = ctrl.machine.get_task(t_beta)

    passed = (
        alpha_initial_cand != beta_initial_cand
        and beta_initial_cand == "adjust_engage_primary"
        and alpha_initial_cand in ("adjust_detour_north", "adjust_detour_south")
        and beta_task.state == TaskState.COMPLETED
        and len(beta_order_proposals) == 1
        and len(beta_continue_noops) >= 1
        and v_beta not in world.units
        and k_alpha in world.units
        and k_beta in world.units
        and world.units[k_alpha].hp == rules.types["knight"].hp
        and alpha_task.plan_id != beta_task.plan_id
    )
    return TaskSurrogateScenarioReport(
        scenario="independent_squads_same_goal_type",
        passed=passed,
        summary={
            "alpha_initial_candidate": alpha_initial_cand,
            "beta_initial_candidate": beta_initial_cand,
            "alpha_task_state": alpha_task.state.value,
            "beta_task_state": beta_task.state.value,
            "alpha_hp": world.units[k_alpha].hp if k_alpha in world.units else 0.0,
            "beta_order_proposals": len(beta_order_proposals),
            "beta_continue_noops": len(beta_continue_noops),
            "beta_target_killed": v_beta not in world.units,
            "alpha_moments": len(alpha_corr["moments"]),
            "beta_moments": len(beta_corr["moments"]),
        },
    )


def run_continue_no_reissue_and_event_resilience(
    rules: Rules | None = None, *, seed: int = 11
) -> TaskSurrogateScenarioReport:
    """Scenario 2: Normal CONTINUE emits zero duplicate orders; duplicate & out-of-order events do not jitter."""
    rules = rules or Rules.load()

    def _run_once(reverse_events: bool) -> dict[str, Any]:
        match_id = f"t5-resilience-{seed}"
        world = World(
            Grid.plain(36, 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=20.0,
        )
        knight = world.spawn(2, "knight", (12.0, 12.0))
        villager = world.spawn(7, "villager", (13.4, 12.0))
        world.issue({7: [Order(villager, "guard")]})

        ctrl = SeatTaskDecisionController(
            match_id,
            2,
            task_config=TaskConfig(event_debounce_ticks=1),
            scorer=DeterministicFeatureScorer("balanced"),
            evidence_source="offline_public_sim_surrogate",
        )
        env = TaskSurrogateEnv(match_id, world, rules, {2: ctrl}, unit_group_maps={2: {knight: 1}})
        c_vil = _find_visible_contact_near(world.observe(2), kind="villager", near=(13.4, 12.0))
        ctrl.register_goal(Goal(
            "g-duel", match_id, 2, "raid", target_contact_id=c_vil, preferred_units=(knight,),
        ))
        prop_rep = env.propose_squad_task(
            2, goal_id="g-duel", squad_id="duel_sq", unit_ids=(knight,), commitment_ticks=8,
        )
        assert prop_rep.proposal_outcome and prop_rep.proposal_outcome.accepted
        tid = prop_rep.proposal_outcome.task.task_id

        dup_ignored = 0
        for step_idx in range(34):
            tick_now = world.tick + 1
            ext: list[TaskEvent] = []
            if step_idx in (2, 5):
                e_a = TaskEvent(
                    f"ext-a-{step_idx}", match_id, 2, tick_now, EventKind.CUSTOM,
                    cause_key=f"probe_a:{step_idx}", subject_units=(knight,), task_id=tid,
                )
                e_b = TaskEvent(
                    f"ext-b-{step_idx}", match_id, 2, max(0, tick_now - 1), EventKind.UNDER_ATTACK,
                    cause_key=f"under_attack:unit:{knight}", subject_units=(knight,), task_id=tid,
                )
                # Include both out-of-order and duplicate event_id!
                seq = [e_b, e_a, e_a] if reverse_events else [e_a, e_b, e_b]
                ext.extend(seq)
            rep = env.step_all(seat_events={2: ext})[2]
            dup_ignored += len(rep.batch_duplicate_event_ids) + len(rep.machine_result.ignored_duplicate_event_ids)
            if ctrl.machine.get_task(tid).state == TaskState.COMPLETED:
                env.step_all()
                break

        audit(world)
        ctrl.ledger.verify_layer_separation()
        order_reqs = [r for r in ctrl.ledger.action_requests if r.request_kind == "order_proposal"]
        cont_reqs = [r for r in ctrl.ledger.action_requests if r.request_kind == "no_order_continue"]
        return {
            "task_state": ctrl.machine.get_task(tid).state.value,
            "order_proposals": len(order_reqs),
            "continue_noops": len(cont_reqs),
            "dup_ignored": dup_ignored,
            "moment_ids": [m.moment_id for m in ctrl.ledger.moments],
            "suggestions": [s.suggested_candidate_id for s in ctrl.ledger.suggestions],
            "state_digest": ctrl.state_digest(),
            "world_checksum": world.checksum(),
            "villager_killed": villager not in world.units,
        }

    fwd = _run_once(reverse_events=False)
    rev = _run_once(reverse_events=True)
    passed = (
        fwd["task_state"] == TaskState.COMPLETED.value
        and fwd["villager_killed"]
        and fwd["order_proposals"] == 1
        and fwd["continue_noops"] >= 1
        and fwd["dup_ignored"] >= 2
        and fwd["moment_ids"] == rev["moment_ids"]
        and fwd["suggestions"] == rev["suggestions"]
        and fwd["state_digest"] == rev["state_digest"]
        and fwd["world_checksum"] == rev["world_checksum"]
    )
    return TaskSurrogateScenarioReport(
        scenario="continue_no_reissue_and_event_resilience",
        passed=passed,
        summary={
            "task_state": fwd["task_state"],
            "order_proposals": fwd["order_proposals"],
            "continue_noops": fwd["continue_noops"],
            "dup_ignored": fwd["dup_ignored"],
            "order_invariance_exact": (
                fwd["moment_ids"] == rev["moment_ids"]
                and fwd["state_digest"] == rev["state_digest"]
            ),
            "moments_count": len(fwd["moment_ids"]),
        },
    )


def run_observation_change_and_safe_resume(
    rules: Rules | None = None, *, seed: int = 11
) -> TaskSurrogateScenarioReport:
    """Scenario 3: Tower enters sight -> pause -> unsafe old resume masked & blocked -> clears -> safe resume."""
    rules = rules or Rules.load()
    match_id = f"t5-obs-resume-{seed}"
    world = World(
        Grid.plain(48, 24),
        [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
        seed=seed,
        rules=rules,
        hz=4,
        limit_s=30.0,
    )
    # Knight at (10, 12) sees bait at (16, 12); scout moves east from (14, 18) to spot tower at (24, 12) mid-run!
    # At t=0: dist(scout, tower)=11.66 > 9 and dist(knight, tower)=14 > 7 -> tower is strictly in fog!
    knight = world.spawn(2, "knight", (10.0, 12.0))
    scout = world.spawn(2, "scout", (14.0, 18.0))
    world.issue({2: [Order(scout, "move", point=(18.5, 18.0))]})
    bait = world.spawn(7, "villager", (16.0, 12.0))
    tower = world.spawn(7, "tower", (24.0, 12.0))
    world.issue({7: [Order(bait, "idle")]})

    ctrl = SeatTaskDecisionController(
        match_id,
        2,
        task_config=TaskConfig(event_debounce_ticks=1),
        menu_config=TaskMenuConfig(defense_danger_radius=9.5),
        scorer=DeterministicFeatureScorer("balanced"),
        evidence_source="offline_public_sim_surrogate",
        hazard_margin=2.5,
    )
    env = TaskSurrogateEnv(match_id, world, rules, {2: ctrl}, unit_group_maps={2: {knight: 3}})
    v0 = world.observe(2)
    # Verify tower is NOT visible at tick 0 so observation genuinely changes mid-execution!
    tower_visible_at_t0 = any(c.kind == "tower" for c in v0.visible)
    c_bait = _find_visible_contact_near(v0, kind="villager", near=(16.0, 12.0))
    ctrl.register_goal(Goal(
        "g-raid-resume", match_id, 2, "raid", target_contact_id=c_bait, preferred_units=(knight,),
    ))
    prop_rep = env.propose_squad_task(
        2, goal_id="g-raid-resume", squad_id="raid_sq", unit_ids=(knight,), commitment_ticks=10,
    )
    assert prop_rep.proposal_outcome and prop_rep.proposal_outcome.accepted
    tid = prop_rep.proposal_outcome.task.task_id
    first_lease_id = prop_rep.proposal_outcome.lease.lease_id
    first_grant_seq = prop_rep.proposal_outcome.lease.grant_seq

    paused_tick: int | None = None
    masked_old_resume_seen = False
    forced_illegal_caught = False
    tower_destroyed = False
    resumed_lease_id: int | None = None
    resumed_grant_seq: int | None = None

    for step_idx in range(70):
        task = ctrl.machine.get_task(tid)
        ext_events: list[TaskEvent] = []
        step_scorer: CandidateScorer | None = None
        if task.state == TaskState.PAUSED and paused_tick is not None:
            if not masked_old_resume_seen and world.tick >= paused_tick + 2:
                # Probe illegal resume while tower hazard is STILL uncleared
                ext_events.append(TaskEvent(
                    f"ev-resume-probe-{step_idx}", match_id, 2, world.tick + 1,
                    EventKind.RESUME_CHECK, cause_key="probe_unsafe_resume",
                    subject_units=(knight,), task_id=tid,
                ))
                # Use balanced scorer so we check legal_mask cleanly without abandoning the paused task
                step_scorer = DeterministicFeatureScorer("balanced")
            elif masked_old_resume_seen and not tower_destroyed and world.tick >= paused_tick + 4:
                # Also verify a faulty/probing scorer on an isolated fork would be caught fail-closed
                probe_fork = env.fork()
                probe_ev = TaskEvent(
                    f"ev-illegal-probe-{step_idx}", match_id, 2, world.tick + 1,
                    EventKind.RESUME_CHECK, cause_key="probe_illegal_old",
                    subject_units=(knight,), task_id=tid,
                )
                probe_rep = probe_fork.step_all(
                    seat_events={2: [probe_ev]},
                    seat_scorers={2: ForcedCandidateScorer("resume_primary_cleared")},
                )[2]
                if any(s.fallback_triggered and "illegal_candidate_selected" in s.fallback_reason
                       for s in probe_rep.suggestions):
                    forced_illegal_caught = True
                # Now destroy the tower so battlefield condition genuinely clears!
                if tower in world.units:
                    world.kill(world.units[tower], 0)
                tower_destroyed = True
            elif tower_destroyed:
                ext_events.append(TaskEvent(
                    f"ev-resume-after-clear-{step_idx}", match_id, 2, world.tick + 1,
                    EventKind.RESUME_CHECK, cause_key="resume_after_clear",
                    subject_units=(knight,), task_id=tid,
                ))

        rep = env.step_all(
            seat_events={2: ext_events} if ext_events else None,
            seat_scorers={2: step_scorer} if step_scorer else None,
        )[2]

        for m in rep.moments:
            if m.intent.task_state == TaskState.PAUSED.value and not m.intent.cause_cleared:
                r_cand = m.candidate_by_id("resume_primary_cleared")
                if r_cand is not None and not r_cand.legal:
                    masked_old_resume_seen = True

        if any(t.transition_kind == TransitionKind.PAUSE.value for t in rep.state_transitions):
            paused_tick = world.tick
        if any(t.transition_kind == TransitionKind.RESUME.value for t in rep.state_transitions):
            t_now = ctrl.machine.get_task(tid)
            resumed_lease_id = t_now.active_lease_id
            resumed_grant_seq = t_now.active_lease_grant_seq

        if ctrl.machine.get_task(tid).state == TaskState.COMPLETED:
            env.step_all()
            break

    audit(world)
    ctrl.ledger.verify_layer_separation()
    task_final = ctrl.machine.get_task(tid)
    first_lease = ctrl.machine.get_lease(first_lease_id)

    passed = (
        not tower_visible_at_t0
        and paused_tick is not None
        and masked_old_resume_seen
        and forced_illegal_caught
        and resumed_lease_id is not None
        and resumed_lease_id > first_lease_id
        and first_lease.revoke_seq is not None
        and resumed_grant_seq > first_lease.revoke_seq > first_grant_seq
        and task_final.resume_count == 1
        and task_final.state == TaskState.COMPLETED
        and knight in world.units
        and bait not in world.units
    )
    return TaskSurrogateScenarioReport(
        scenario="observation_change_and_safe_resume",
        passed=passed,
        summary={
            "tower_visible_at_t0": tower_visible_at_t0,
            "paused_tick": paused_tick,
            "masked_old_resume_seen": masked_old_resume_seen,
            "forced_illegal_caught": forced_illegal_caught,
            "first_lease_id": first_lease_id,
            "first_grant_seq": first_grant_seq,
            "first_revoke_seq": first_lease.revoke_seq if first_lease else None,
            "resumed_lease_id": resumed_lease_id,
            "resumed_grant_seq": resumed_grant_seq,
            "resume_count": task_final.resume_count,
            "final_state": task_final.state.value,
            "bait_killed": bait not in world.units,
            "knight_hp": world.units[knight].hp if knight in world.units else 0.0,
        },
    )


def run_same_parent_counterfactual_audit(
    rules: Rules | None = None, *, seed: int = 11
) -> TaskSurrogateScenarioReport:
    """Scenario 4: Reversible same-parent comparison of executed vs unexecuted tactical arms."""
    rules = rules or Rules.load()
    match_id = f"t5-same-parent-{seed}"
    world = World(
        Grid.plain(48, 24),
        [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
        seed=seed,
        rules=rules,
        hz=4,
        limit_s=25.0,
    )
    knight = world.spawn(2, "knight", (11.0, 12.0))
    scout = world.spawn(2, "scout", (17.5, 20.6))
    world.issue({2: [Order(scout, "move", point=(23.0, 20.6))]})
    bait = world.spawn(7, "villager", (17.5, 12.0))
    world.spawn(7, "town_center", (24.0, 12.0), garrison=8)
    world.issue({7: [Order(bait, "idle")]})

    ctrl = SeatTaskDecisionController(
        match_id,
        2,
        task_config=TaskConfig(event_debounce_ticks=1),
        menu_config=TaskMenuConfig(defense_danger_radius=9.5),
        scorer=DeterministicFeatureScorer("balanced"),
        evidence_source="offline_public_sim_surrogate",
        hazard_margin=3.0,
    )
    env = TaskSurrogateEnv(match_id, world, rules, {2: ctrl}, unit_group_maps={2: {knight: 4}})
    c_bait = _find_visible_contact_near(world.observe(2), kind="villager", near=(17.5, 12.0))
    ctrl.register_goal(Goal(
        "g-cf", match_id, 2, "raid", target_contact_id=c_bait, preferred_units=(knight,),
    ))
    prop_rep = env.propose_squad_task(
        2, goal_id="g-cf", squad_id="cf_sq", unit_ids=(knight,),
        scorer=DeterministicFeatureScorer("balanced"), commitment_ticks=25,
    )
    assert prop_rep.proposal_outcome and prop_rep.proposal_outcome.accepted
    tid = prop_rep.proposal_outcome.task.task_id

    # Advance until the NEXT tick will trigger a real visible HAZARD_DETECTED decision moment
    ready = False
    for _ in range(25):
        probe = env.fork()
        pr = probe.step_all()[2]
        if any(m.intent.task_id == tid for m in pr.moments):
            ready = True
            break
        env.step_all()
    assert ready, "expected a visible hazard decision moment"

    comp = compare_same_parent_candidates(
        env,
        seat=2,
        task_id=tid,
        horizon_ticks=22,
        arms=(
            BranchArmSpec(
                arm_name="continue_into_fire",
                candidate_id="continue_current",
                execute_on_host=True,
                continuation_scorer=ContinueHoldBaselineScorer(),
            ),
            BranchArmSpec(
                arm_name="pause_executed",
                candidate_id="interrupt_pause",
                execute_on_host=True,
                continuation_scorer=DeterministicFeatureScorer("cautious"),
            ),
            BranchArmSpec(
                arm_name="disengage_executed",
                candidate_id="adjust_disengage_safe",
                execute_on_host=True,
                continuation_scorer=ContinueHoldBaselineScorer(),
            ),
            BranchArmSpec(
                arm_name="disengage_unexecuted_counterexample",
                candidate_id="adjust_disengage_safe",
                execute_on_host=False,
                continuation_scorer=ContinueHoldBaselineScorer(),
            ),
        ),
    )

    by_name = {a.arm_name: a for a in comp.arms}
    a_cont = by_name["continue_into_fire"]
    a_pause = by_name["pause_executed"]
    a_dis = by_name["disengage_executed"]
    a_unexec = by_name["disengage_unexecuted_counterexample"]

    passed = (
        comp.parent_unchanged
        and comp.formal_tactical_q_labels is False
        and comp.live_verified is False
        and comp.uses_trained_weights is False
        and a_cont.observed_effect.causal_boundary.attribution_status == CausalAttributionStatus.CONTINUE_NO_NEW_ORDER_OBSERVED
        and a_cont.observed_effect.causal_boundary.duplicate_orders_emitted == 0
        and a_cont.observed_effect.hp_delta < 0.0
        and a_pause.observed_effect.causal_boundary.attribution_status == CausalAttributionStatus.EXECUTED_AND_OBSERVED
        and a_pause.observed_effect.hp_delta == 0.0
        and a_dis.observed_effect.causal_boundary.attribution_status == CausalAttributionStatus.EXECUTED_AND_OBSERVED
        and a_dis.observed_effect.mean_displacement > 1.0
        and a_dis.observed_effect.hp_delta == 0.0
        and a_unexec.observed_effect.causal_boundary.attribution_status == CausalAttributionStatus.NOT_EXECUTED_ON_HOST
        and a_unexec.observed_effect.causal_boundary.unexecuted_proposal is True
        and a_unexec.observed_effect.causal_boundary.suggested_plan_executed is False
        and a_unexec.observed_effect.end_positions != a_dis.observed_effect.end_positions
        and all(not a.observed_effect.causal_boundary.payment_occurred for a in comp.arms)
    )
    return TaskSurrogateScenarioReport(
        scenario="same_parent_counterfactual_audit",
        passed=passed,
        summary={
            "parent_unchanged": comp.parent_unchanged,
            "parent_moment_id": comp.parent_moment.moment_id,
            "decision_tick": comp.decision_tick,
            "arm_summaries": {
                a.arm_name: {
                    "candidate_id": a.candidate_id,
                    "execute_on_host": a.execute_on_host,
                    "attribution": a.observed_effect.causal_boundary.attribution_status.value,
                    "hp_delta": a.observed_effect.hp_delta,
                    "mean_displacement": a.observed_effect.mean_displacement,
                    "payment_occurred": a.observed_effect.causal_boundary.payment_occurred,
                    "final_task_state": a.observed_effect.final_task_state,
                    "world_checksum": a.final_world_checksum[:12],
                }
                for a in comp.arms
            },
        },
    )


class _FaultyNanScorer:
    scorer_id = "test.faulty_nan"
    scorer_version = "v1"
    uses_trained_weights = False

    def score(self, moment: TaskDecisionMoment) -> ScorerOutput:
        return ScorerOutput(scores=[float("nan")] * len(moment.candidates), reason="nan_probe")


def run_counterexamples_audit(
    rules: Rules | None = None, *, seed: int = 11
) -> TaskSurrogateScenarioReport:
    """Scenario 5: Contention, external override, NaN scorer, rollback, save/restore, seat & match IDs."""
    rules = rules or Rules.load()
    match_a = f"t5-ce-matchA-{seed}"
    world = World(
        Grid.plain(44, 24),
        [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
        seed=seed,
        rules=rules,
        hz=4,
        limit_s=20.0,
    )
    k2 = world.spawn(2, "knight", (12.0, 12.0))
    v7 = world.spawn(7, "villager", (15.0, 12.0))
    k7 = world.spawn(7, "knight", (30.0, 12.0))
    v2 = world.spawn(2, "villager", (27.0, 12.0))
    world.issue({7: [Order(v7, "idle")], 2: [Order(v2, "idle")]})

    ctrl2 = SeatTaskDecisionController(
        match_a, 2, task_config=TaskConfig(event_debounce_ticks=1),
        scorer=DeterministicFeatureScorer("balanced"),
        evidence_source="offline_public_sim_surrogate",
    )
    ctrl7 = SeatTaskDecisionController(
        match_a, 7, task_config=TaskConfig(event_debounce_ticks=1),
        scorer=DeterministicFeatureScorer("balanced"),
        evidence_source="offline_public_sim_surrogate",
    )
    env = TaskSurrogateEnv(
        match_a, world, rules, {2: ctrl2, 7: ctrl7},
        unit_group_maps={2: {k2: 1}, 7: {k7: 1}},
    )

    c_v7 = _find_visible_contact_near(world.observe(2), kind="villager", near=(15.0, 12.0))
    c_v2 = _find_visible_contact_near(world.observe(7), kind="villager", near=(27.0, 12.0))
    ctrl2.register_goal(Goal("g-s2", match_a, 2, "raid", target_contact_id=c_v7, preferred_units=(k2,)))
    ctrl7.register_goal(Goal("g-s7", match_a, 7, "raid", target_contact_id=c_v2, preferred_units=(k7,)))

    # 1. Same-match different seats: distinct moment_ids & cross-seat rejection
    p2 = env.propose_squad_task(2, goal_id="g-s2", squad_id="sq_1", unit_ids=(k2,), commitment_ticks=4)
    p7 = env.propose_squad_task(7, goal_id="g-s7", squad_id="sq_1", unit_ids=(k7,), commitment_ticks=4)
    cross_seat_rejected = False
    try:
        ctrl2.step(env.snapshot_for_seat(7))
    except ValueError:
        cross_seat_rejected = True

    # 2. Competing control on same unit in seat 2 -> denied cleanly without preemption
    p2_compete = env.propose_squad_task(2, goal_id="g-s2", squad_id="sq_compete", unit_ids=(k2,))
    contention_blocked = (
        p2_compete.scorer_result.fallback_triggered
        and "units_already_owned" in p2_compete.scorer_result.fallback_reason
        and (p2_compete.proposal_outcome is None or not p2_compete.proposal_outcome.accepted)
    )

    # Confirm initial orders on both seats
    env.step_all()
    env.step_all()

    # 3. Save / restore mid-run equivalence on seat 2
    saved_json = ctrl2.to_json()
    restored2 = SeatTaskDecisionController.from_json(
        saved_json, scorer=DeterministicFeatureScorer("balanced")
    )
    next_snap = env.snapshot_for_seat(2, tick_override=world.tick + 1)
    # Run same next tick on an isolated copy of ctrl2 vs restored2
    clone2 = copy.deepcopy(ctrl2)
    r_orig = clone2.step(next_snap)
    r_rest = restored2.step(next_snap)
    save_restore_exact = (
        r_orig.frame.digest() == r_rest.frame.digest()
        and clone2.state_digest() == restored2.state_digest()
    )

    # 4. Faulty NaN scorer -> fail-closed YIELD_TO_BASE without illegal takeover (on fork)
    nan_fork = env.fork()
    tid2 = p2.proposal_outcome.task.task_id
    nan_ev = TaskEvent(
        "ev-nan-trigger", match_a, 2, world.tick + 1, EventKind.CUSTOM,
        cause_key="nan_probe", subject_units=(k2,), task_id=tid2,
    )
    nan_rep = nan_fork.step_all(
        seat_events={2: [nan_ev]},
        seat_scorers={2: _FaultyNanScorer()},
    )[2]
    nan_fail_closed = (
        any(s.fallback_triggered and "non_finite_score" in s.fallback_reason for s in nan_rep.suggestions)
        and len(nan_rep.machine_result.order_proposals) == 0
        and nan_fork.controllers[2].machine.get_task(tid2).state == TaskState.ABANDONED
    )

    # 5. External control override -> OUT_OF_CONTROL + BaseYield (on fork)
    ov_fork = env.fork()
    ov_fork.world.issue({2: [Order(k2, "move", point=(5.0, 5.0))]})
    ov_rep = ov_fork.step_all()[2]
    override_caught = (
        ov_fork.controllers[2].machine.get_task(tid2).state == TaskState.OUT_OF_CONTROL
        and len(ov_rep.machine_result.order_proposals) == 0
        and len(ov_rep.machine_result.base_yields) >= 1
    )

    # 6. Clock rollback -> fail-closed invalidation & zero orders (on fork)
    rb_fork = env.fork()
    rb_ctrl = rb_fork.controllers[2]
    rb_snap = rb_fork.snapshot_for_seat(2, tick_override=max(0, world.tick - 1))
    rb_rep = rb_ctrl.step(rb_snap)
    rollback_caught = (
        rb_rep.clock_rollback
        and len(rb_rep.machine_result.order_proposals) == 0
        and rb_ctrl.machine.clock_fault
        and rb_ctrl.machine.get_task(tid2).state == TaskState.INVALIDATED
    )

    # 7. Different match identity -> match_generation increments and moment_id differs
    match_b = f"t5-ce-matchB-{seed}"
    diff_ctrl = copy.deepcopy(ctrl2)
    diff_ctrl.reset_for_new_match(match_b, reason="new_match_test")
    snap_b = snapshot_from_view(match_b, world.observe(2), rules, unit_group_map={k2: 1})
    diff_ctrl.register_goal(Goal("g-s2", match_b, 2, "raid", target_contact_id=c_v7, preferred_units=(k2,)))
    p_match_b = diff_ctrl.propose_squad_task(
        goal_id="g-s2", squad_id="sq_1", unit_ids=(k2,), lease_kind=LeaseKind.SQUAD,
        observation_or_frame=snap_b,
    )
    different_match_distinct = (
        diff_ctrl.match_generation == 2
        and p_match_b.moment.moment_id != p2.moment.moment_id
        and p_match_b.moment.match_id == match_b
    )

    audit(world)
    ctrl2.ledger.verify_layer_separation()
    ctrl7.ledger.verify_layer_separation()
    passed = (
        p2.moment.moment_id != p7.moment.moment_id
        and cross_seat_rejected
        and contention_blocked
        and save_restore_exact
        and nan_fail_closed
        and override_caught
        and rollback_caught
        and different_match_distinct
    )
    return TaskSurrogateScenarioReport(
        scenario="counterexamples_audit",
        passed=passed,
        summary={
            "same_match_diff_seats_distinct": p2.moment.moment_id != p7.moment.moment_id,
            "cross_seat_rejected": cross_seat_rejected,
            "contention_blocked": contention_blocked,
            "save_restore_exact": save_restore_exact,
            "nan_fail_closed": nan_fail_closed,
            "override_caught": override_caught,
            "rollback_caught": rollback_caught,
            "different_match_distinct": different_match_distinct,
        },
    )


def run_hidden_opponent_invariance(
    rules: Rules | None = None, *, seed: int = 11
) -> TaskSurrogateScenarioReport:
    """Scenario 6: Changing fog-of-war opponent state leaves seat-2 moments, masks & decisions identical."""
    rules = rules or Rules.load()

    def _run(heavy_hidden: bool) -> dict[str, Any]:
        match_id = f"t5-hidden-inv-{seed}"
        world = World(
            Grid.plain(64, 32),
            [
                Slot(2, team=1, age=3, stock=(100, 0, 0, 0)),
                Slot(6, team=1, age=3),
                Slot(7, team=2, age=3, stock=(500, 500, 500, 0)),
            ],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=20.0,
        )
        k2 = world.spawn(2, "knight", (10.0, 16.0))
        v7_vis = world.spawn(7, "villager", (11.6, 16.0))
        world.issue({7: [Order(v7_vis, "guard")]})
        # Ally seat 6 positioned far right near fog-of-war enemy base
        s6 = world.spawn(6, "scout", (50.0, 16.0))
        world.issue({6: [Order(s6, "guard")]})

        tc7 = world.spawn(7, "town_center", (54.0, 16.0), garrison=8 if heavy_hidden else 0)
        if heavy_hidden:
            rax = world.spawn(7, "barracks", (56.5, 11.5))
            a1 = world.spawn(7, "archer", (53.0, 13.0))
            a2 = world.spawn(7, "archer", (53.0, 19.0))
            world.issue({7: [
                Order(tc7, "train", item="villager"),
                Order(rax, "train", item="spearman"),
                Order(a1, "guard"),
                Order(a2, "guard"),
            ]})

        ctrl = SeatTaskDecisionController(
            match_id,
            2,
            task_config=TaskConfig(event_debounce_ticks=1),
            scorer=DeterministicFeatureScorer("balanced"),
            evidence_source="offline_public_sim_surrogate",
        )
        env = TaskSurrogateEnv(match_id, world, rules, {2: ctrl}, unit_group_maps={2: {k2: 1}})
        c_vil = _find_visible_contact_near(world.observe(2), kind="villager", near=(11.6, 16.0))
        ctrl.register_goal(Goal(
            "g-hid", match_id, 2, "raid", target_contact_id=c_vil, preferred_units=(k2,),
        ))
        env.propose_squad_task(2, goal_id="g-hid", squad_id="hid_sq", unit_ids=(k2,), commitment_ticks=6)

        obs_digests: list[str] = []
        event_sigs: list[list[str]] = []
        ally_max_visible = 0
        for _ in range(20):
            rep = env.step_all()[2]
            obs_digests.append(rep.frame.observation.digest())
            event_sigs.append([e.event_id + ":" + e.kind.value for e in rep.canonical_events])
            ally_vis = _seat_visible_enemies_count(world.observe(6))
            ally_max_visible = max(ally_max_visible, ally_vis)

        audit(world)
        ctrl.ledger.verify_layer_separation()
        return {
            "obs_digests": obs_digests,
            "event_sigs": event_sigs,
            "moments": [m.to_dict() for m in ctrl.ledger.moments],
            "suggestions": [s.to_dict() for s in ctrl.ledger.suggestions],
            "state_digest": ctrl.state_digest(),
            "ally_max_visible": ally_max_visible,
        }

    light = _run(heavy_hidden=False)
    heavy = _run(heavy_hidden=True)
    passed = (
        light["obs_digests"] == heavy["obs_digests"]
        and light["event_sigs"] == heavy["event_sigs"]
        and light["moments"] == heavy["moments"]
        and light["suggestions"] == heavy["suggestions"]
        and light["state_digest"] == heavy["state_digest"]
        and heavy["ally_max_visible"] > light["ally_max_visible"]
        and len(light["moments"]) >= 2
    )
    return TaskSurrogateScenarioReport(
        scenario="hidden_opponent_invariance",
        passed=passed,
        summary={
            "obs_identical": light["obs_digests"] == heavy["obs_digests"],
            "events_identical": light["event_sigs"] == heavy["event_sigs"],
            "moments_identical": light["moments"] == heavy["moments"],
            "suggestions_identical": light["suggestions"] == heavy["suggestions"],
            "state_digest_identical": light["state_digest"] == heavy["state_digest"],
            "moments_compared": len(light["moments"]),
            "ally_max_visible_light": light["ally_max_visible"],
            "ally_max_visible_heavy": heavy["ally_max_visible"],
        },
    )


def run_blocked_vs_real_progress(
    rules: Rules | None = None, *, seed: int = 11
) -> TaskSurrogateScenarioReport:
    """Scenario 7: CONTINUE behind an impassable wall stalls; the same CONTINUE on open ground does not."""
    rules = rules or Rules.load()

    def _run(walled: bool) -> dict[str, Any]:
        match_id = f"t5-progress-{'walled' if walled else 'open'}-{seed}"
        row = "." * 14 + ("#" if walled else ".") + "." * 21
        world = World(
            Grid([row] * 24),
            [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
            seed=seed,
            rules=rules,
            hz=4,
            limit_s=20.0,
        )
        knight = world.spawn(2, "knight", (12.0, 12.0))
        villager = world.spawn(7, "villager", (16.5, 12.0))
        world.issue({7: [Order(villager, "idle")]})
        ctrl = SeatTaskDecisionController(
            match_id,
            2,
            task_config=TaskConfig(event_debounce_ticks=1, default_stall_limit_ticks=12),
            # Always continues, so nothing but the progress evidence can tell the two runs apart.
            scorer=ContinueHoldBaselineScorer(),
            evidence_source="offline_public_sim_surrogate",
        )
        env = TaskSurrogateEnv(match_id, world, rules, {2: ctrl}, unit_group_maps={2: {knight: 1}})
        target = _find_visible_contact_near(world.observe(2), kind="villager", near=(16.5, 12.0))
        ctrl.register_goal(Goal(
            "g-prog", match_id, 2, "raid", target_contact_id=target, preferred_units=(knight,),
        ))
        rep = env.propose_squad_task(
            2, goal_id="g-prog", squad_id="prog_sq", unit_ids=(knight,), commitment_ticks=4,
        )
        assert rep.proposal_outcome and rep.proposal_outcome.accepted
        tid = rep.proposal_outcome.task.task_id
        stalled_ticks = []
        for _ in range(28):
            env.step_all()
            if ctrl.machine.get_task(tid).progress.stalled:
                stalled_ticks.append(int(world.tick))
        audit(world)
        ctrl.ledger.verify_layer_separation()
        task = ctrl.machine.get_task(tid)
        requests = [r.request_kind for r in ctrl.ledger.action_requests]
        return {
            "task_state": task.state.value,
            "moved": round(hypot(world.units[knight].pos[0] - 12.0, world.units[knight].pos[1] - 12.0), 4),
            "progress_metric": task.progress.metric,
            "last_progress_tick": task.progress.last_progress_tick,
            "first_stalled_tick": stalled_ticks[0] if stalled_ticks else None,
            "order_proposals": requests.count("order_proposal"),
            "continue_noops": requests.count("no_order_continue"),
        }

    walled, open_ground = _run(True), _run(False)
    passed = (
        walled["moved"] == 0.0
        and walled["progress_metric"] == 0.0
        and walled["last_progress_tick"] == 0
        and walled["first_stalled_tick"] == 12
        and open_ground["moved"] > 1.0
        and open_ground["progress_metric"] > 0.0
        and open_ground["first_stalled_tick"] is None
        and all(r["order_proposals"] == 1 and r["continue_noops"] >= 3 for r in (walled, open_ground))
    )
    return TaskSurrogateScenarioReport(
        scenario="blocked_vs_real_progress",
        passed=passed,
        summary={"walled": walled, "open_ground": open_ground},
    )


def run_receipt_authority_audit(
    rules: Rules | None = None, *, seed: int = 11
) -> TaskSurrogateScenarioReport:
    """Scenario 8: faulted copies of a real CommandControl receipt never prove the decision executed."""
    rules = rules or Rules.load()
    match_id = f"t5-receipts-{seed}"
    world = World(
        Grid.plain(36, 24),
        [Slot(2, team=1, age=3), Slot(7, team=2, age=3)],
        seed=seed,
        rules=rules,
        hz=4,
        limit_s=20.0,
    )
    knight = world.spawn(2, "knight", (12.0, 12.0))
    villager = world.spawn(7, "villager", (18.0, 12.0))
    world.issue({7: [Order(villager, "idle")]})
    ctrl = SeatTaskDecisionController(
        match_id,
        2,
        task_config=TaskConfig(event_debounce_ticks=1),
        scorer=ContinueHoldBaselineScorer(),
        evidence_source="offline_public_sim_surrogate",
    )
    env = TaskSurrogateEnv(match_id, world, rules, {2: ctrl}, unit_group_maps={2: {knight: 1}})
    target = _find_visible_contact_near(world.observe(2), kind="villager", near=(18.0, 12.0))
    ctrl.register_goal(Goal(
        "g-rcpt", match_id, 2, "raid", target_contact_id=target, preferred_units=(knight,),
    ))
    rep = env.propose_squad_task(
        2, goal_id="g-rcpt", squad_id="rcpt_sq", unit_ids=(knight,), commitment_ticks=20,
    )
    assert rep.proposal_outcome and rep.proposal_outcome.accepted
    tid = rep.proposal_outcome.task.task_id
    first_moment = rep.moment.moment_id

    def _swap(**changes: Any):
        return lambda _seat, rcs: tuple(
            replace(r, **changes) if r.status == ReceiptStatus.ACCEPTED else r for r in rcs
        )

    faults = {
        "genuine": None,
        "future_tick": _swap(tick=world.tick + 50),
        "wrong_command_seq": _swap(command_seq=9),
        "wrong_action": _swap(action_id="act-999"),
        "wrong_verb": _swap(order_verb="move"),
        "wrong_grant": _swap(lease_grant_seq=99),
        "missing": lambda _seat, _rcs: (),
        "reused_id_conflict": lambda _seat, rcs: rcs + tuple(
            replace(r, status=ReceiptStatus.REJECTED, reason="late_reject") for r in rcs
        ),
        "contradictory_outcomes": lambda _seat, rcs: rcs + tuple(
            replace(r, receipt_id=r.receipt_id + "-b", status=ReceiptStatus.REJECTED) for r in rcs
        ),
    }
    verdicts: dict[str, str] = {}
    effects: dict[str, bool] = {}
    for name, fault in faults.items():
        arm = env.fork()
        step = arm.step_all(receipt_filter=fault)[2]
        ledger = arm.controllers[2].ledger
        ledger.verify_layer_separation()
        proof = ledger.prove_execution(first_moment)
        verdicts[name] = proof.verdict.value
        effects[name] = _request_effect_observed(
            arm.controllers[2], proof, (knight,), [step.frame.observation]
        )

    # A second command on the same lease, answered only by a late copy of the first receipt.
    captured: list[HostReceipt] = []

    def _capture(_seat: int, rcs: tuple[HostReceipt, ...]) -> tuple[HostReceipt, ...]:
        captured.extend(rcs)
        return rcs

    env.step_all(receipt_filter=_capture)
    adjust_event = TaskEvent(
        "ev-adjust", match_id, 2, world.tick + 1, EventKind.CUSTOM,
        cause_key="adjust_probe", subject_units=(knight,), task_id=tid,
    )
    adjusted = env.step_all(
        seat_events={2: [adjust_event]},
        seat_scorers={2: ForcedCandidateScorer("adjust_detour_north")},
    )[2]
    second = next(r for r in adjusted.action_requests if r.request_kind == "order_proposal")
    genuine_late = env.fork()
    genuine_late.step_all()
    late = env.fork()
    late_rep = late.step_all(receipt_filter=lambda _seat, _rcs: tuple(
        replace(r, receipt_id=r.receipt_id + "-late") for r in captured
        if r.status == ReceiptStatus.ACCEPTED
    ))[2]
    second_genuine = genuine_late.controllers[2].ledger.prove_execution(second.moment_id)
    second_late = late.controllers[2].ledger.prove_execution(second.moment_id)
    late_unbound = all(
        a.status == "not_authoritative" and a.moment_id is None for a in late_rep.acceptances
    ) and len(late_rep.acceptances) == 1

    passed = (
        verdicts["genuine"] == "proven"
        and effects["genuine"]
        and all(v != "proven" and not effects[k] for k, v in verdicts.items() if k != "genuine")
        and len(captured) == 1
        and second.command_seq == 2
        and second_genuine.proven
        and not second_late.proven
        and late_unbound
    )
    return TaskSurrogateScenarioReport(
        scenario="receipt_authority_audit",
        passed=passed,
        summary={
            "verdicts": verdicts,
            "genuine_effect_observed": effects["genuine"],
            "second_command_genuine": second_genuine.verdict.value,
            "second_command_late_first_receipt": second_late.verdict.value,
            "late_receipt_unbound": late_unbound,
        },
    )


def run_all_task_decision_scenarios(
    rules: Rules | None = None, *, seed: int = 11
) -> tuple[TaskSurrogateScenarioReport, ...]:
    rules = rules or Rules.load()
    return (
        run_independent_squads_same_goal_type(rules, seed=seed),
        run_continue_no_reissue_and_event_resilience(rules, seed=seed),
        run_observation_change_and_safe_resume(rules, seed=seed),
        run_same_parent_counterfactual_audit(rules, seed=seed),
        run_counterexamples_audit(rules, seed=seed),
        run_hidden_opponent_invariance(rules, seed=seed),
        run_blocked_vs_real_progress(rules, seed=seed),
        run_receipt_authority_audit(rules, seed=seed),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run public offline short surrogate scenarios for training.tasks (T5 prep)."
    )
    parser.add_argument("--seed", type=int, default=11, help="deterministic scenario seed")
    parser.add_argument("--json", action="store_true", help="emit JSON summary")
    args = parser.parse_args(argv)
    reports = run_all_task_decision_scenarios(seed=args.seed)
    all_passed = all(r.passed for r in reports)
    payload = {
        "schema": SURROGATE_SCHEMA_VERSION,
        "seed": args.seed,
        "uses_trained_weights": USES_TRAINED_WEIGHTS,
        "live_verified": LIVE_HOST_VERIFIED,
        "formal_tactical_q_labels": FORMAL_TACTICAL_Q_LABELS,
        "all_passed": all_passed,
        "scenarios": [
            {"scenario": r.scenario, "passed": r.passed, "summary": r.summary}
            for r in reports
        ],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        for r in reports:
            mark = "PASS" if r.passed else "FAIL"
            print(f"[{mark}] {r.scenario}: {r.summary}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
