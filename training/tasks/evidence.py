"""Strict 5-layer evidence separation and auditing for training-side task decisions.

Explicitly separates five layers that MUST NEVER be conflated:
1. ``SuggestionRecord``      -- static scorer recommendation (proves NOTHING about execution)
2. ``ActionRequestRecord``   -- reference OrderProposal / LeaseDirective / BaseYield / no-op
3. ``AcceptanceRecord``      -- host receipt or readback feedback (never claims live proof offline)
4. ``StateTransitionEvidence`` -- authentic ``TaskStateMachine`` transition & authority journal
5. ``ObservedEffectRecord`` + ``CausalBoundary`` -- independent seat-visible factual outcomes
   (positions, HP delta, completion/failure, visible enemy/hazard state, payment flag, and
   explicit causal attribution boundary; NEVER formal tactical Q labels or full-match win/loss).

Pure Python standard library ONLY.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from tools.task_model import DecisionKind, UnitOrderSpec, canonical_digest
from .schema import (
    CANDIDATE_SLOT_IDS,
    EVIDENCE_SCHEMA_VERSION,
    AcceptanceProvenance,
    CausalAttributionStatus,
    TaskDecisionMoment,
    is_finite_number,
    is_int,
    require,
)

VALID_REQUEST_KINDS = frozenset((
    "order_proposal",
    "no_order_continue",
    "lease_directive",
    "base_yield",
    "blocked_no_request",
))

VALID_ACCEPTANCE_STATUSES = frozenset((
    "accepted",
    "rejected",
    "cancelled",
    "unknown",
    "revoked",
    "released",
    "not_submitted",
))


@dataclass(frozen=True, slots=True)
class SuggestionRecord:
    """Layer 1: Static scorer recommendation at a decision moment (NEVER implies execution)."""
    record_id: str
    moment_id: str
    match_id: str
    match_generation: int
    seat: int
    task_id: str | None
    goal_id: str
    squad_id: str
    tick: int
    scorer_id: str
    scorer_version: str
    uses_trained_weights: bool
    legal_candidate_ids: tuple[str, ...]
    scores: dict[str, float]
    suggested_candidate_id: str
    suggested_decision_kind: DecisionKind
    fallback_triggered: bool
    fallback_reason: str = ""
    is_static_suggestion_only: bool = True

    def __post_init__(self) -> None:
        require(isinstance(self.record_id, str) and bool(self.record_id.strip()), "invalid record_id")
        require(isinstance(self.moment_id, str) and len(self.moment_id) == 64, "invalid moment_id")
        require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        require(is_int(self.match_generation) and self.match_generation >= 1, "invalid match_generation")
        require(is_int(self.seat) and self.seat >= 0, "invalid seat")
        if self.task_id is not None:
            require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        require(isinstance(self.goal_id, str) and bool(self.goal_id.strip()), "invalid goal_id")
        require(isinstance(self.squad_id, str) and bool(self.squad_id.strip()), "invalid squad_id")
        require(is_int(self.tick) and self.tick >= 0, "invalid tick")
        require(isinstance(self.scorer_id, str) and bool(self.scorer_id.strip()), "invalid scorer_id")
        require(isinstance(self.scorer_version, str) and bool(self.scorer_version.strip()),
                "invalid scorer_version")
        require(isinstance(self.uses_trained_weights, bool), "uses_trained_weights must be bool")
        require(self.is_static_suggestion_only is True,
                "SuggestionRecord must always remain static_suggestion_only=True")
        lids = tuple(self.legal_candidate_ids)
        require(all(c in CANDIDATE_SLOT_IDS for c in lids), "unknown legal_candidate_id")
        object.__setattr__(self, "legal_candidate_ids", lids)
        norm_scores: dict[str, float] = {}
        for k, v in sorted(self.scores.items()):
            require(k in CANDIDATE_SLOT_IDS, f"unknown candidate in scores: {k!r}")
            require(is_finite_number(v), f"non-finite score for {k!r}")
            norm_scores[k] = float(v)
        object.__setattr__(self, "scores", norm_scores)
        require(self.suggested_candidate_id in CANDIDATE_SLOT_IDS, "invalid suggested_candidate_id")
        require(isinstance(self.suggested_decision_kind, DecisionKind), "invalid suggested_decision_kind")
        require(isinstance(self.fallback_triggered, bool), "fallback_triggered must be bool")
        require(isinstance(self.fallback_reason, str), "fallback_reason must be str")
        if self.fallback_triggered:
            require(bool(self.fallback_reason.strip()), "fallback requires non-empty fallback_reason")

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": "1_static_suggestion",
            "record_id": self.record_id,
            "moment_id": self.moment_id,
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "task_id": self.task_id,
            "goal_id": self.goal_id,
            "squad_id": self.squad_id,
            "tick": self.tick,
            "scorer_id": self.scorer_id,
            "scorer_version": self.scorer_version,
            "uses_trained_weights": self.uses_trained_weights,
            "legal_candidate_ids": list(self.legal_candidate_ids),
            "scores": dict(self.scores),
            "suggested_candidate_id": self.suggested_candidate_id,
            "suggested_decision_kind": self.suggested_decision_kind.value,
            "fallback_triggered": self.fallback_triggered,
            "fallback_reason": self.fallback_reason,
            "is_static_suggestion_only": self.is_static_suggestion_only,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SuggestionRecord:
        require(isinstance(data, dict) and data.get("layer") == "1_static_suggestion",
                "invalid SuggestionRecord")
        return cls(
            record_id=data["record_id"],
            moment_id=data["moment_id"],
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            task_id=data.get("task_id"),
            goal_id=data["goal_id"],
            squad_id=data["squad_id"],
            tick=data["tick"],
            scorer_id=data["scorer_id"],
            scorer_version=data["scorer_version"],
            uses_trained_weights=data["uses_trained_weights"],
            legal_candidate_ids=tuple(data["legal_candidate_ids"]),
            scores=dict(data["scores"]),
            suggested_candidate_id=data["suggested_candidate_id"],
            suggested_decision_kind=DecisionKind(data["suggested_decision_kind"]),
            fallback_triggered=data["fallback_triggered"],
            fallback_reason=data.get("fallback_reason", ""),
            is_static_suggestion_only=data["is_static_suggestion_only"],
        )


@dataclass(frozen=True, slots=True)
class ActionRequestRecord:
    """Layer 2: Action request emitted by TaskStateMachine (or explicit no-op / blocked)."""
    record_id: str
    moment_id: str | None
    match_id: str
    match_generation: int
    seat: int
    task_id: str | None
    squad_id: str
    tick: int
    request_kind: str
    proposal_id: str | None = None
    action_id: str | None = None
    lease_id: int | None = None
    lease_grant_seq: int | None = None
    command_seq: int = 0
    orders: tuple[UnitOrderSpec, ...] = ()
    emits_new_order: bool = False
    submitted_to_host: bool = False
    execution_stage: str = "reference_proposal_only"
    reason: str = ""

    def __post_init__(self) -> None:
        require(isinstance(self.record_id, str) and bool(self.record_id.strip()), "invalid record_id")
        if self.moment_id is not None:
            require(isinstance(self.moment_id, str) and len(self.moment_id) == 64, "invalid moment_id")
        require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        require(is_int(self.match_generation) and self.match_generation >= 1, "invalid match_generation")
        require(is_int(self.seat) and self.seat >= 0, "invalid seat")
        if self.task_id is not None:
            require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        require(isinstance(self.squad_id, str) and bool(self.squad_id.strip()), "invalid squad_id")
        require(is_int(self.tick) and self.tick >= 0, "invalid tick")
        require(self.request_kind in VALID_REQUEST_KINDS, f"invalid request_kind: {self.request_kind!r}")
        if self.lease_id is not None:
            require(is_int(self.lease_id) and self.lease_id > 0, "invalid lease_id")
        if self.lease_grant_seq is not None:
            require(is_int(self.lease_grant_seq) and self.lease_grant_seq > 0, "invalid lease_grant_seq")
        require(is_int(self.command_seq) and self.command_seq >= 0, "invalid command_seq")
        orders = tuple(self.orders)
        require(all(isinstance(o, UnitOrderSpec) for o in orders), "orders must be UnitOrderSpec")
        object.__setattr__(self, "orders", orders)
        require(isinstance(self.emits_new_order, bool), "emits_new_order must be bool")
        require(isinstance(self.submitted_to_host, bool), "submitted_to_host must be bool")
        if self.request_kind == "no_order_continue":
            require(not self.emits_new_order and not orders,
                    "no_order_continue must emit zero new orders")
        if self.request_kind == "order_proposal":
            require(self.emits_new_order and bool(orders) and self.proposal_id is not None,
                    "order_proposal requires proposal_id and non-empty orders")
        require(isinstance(self.execution_stage, str) and bool(self.execution_stage.strip()),
                "invalid execution_stage")
        if self.submitted_to_host:
            require(self.execution_stage != "shadow_unexecuted",
                    "submitted_to_host=True cannot use execution_stage='shadow_unexecuted'")
        require(isinstance(self.reason, str), "invalid reason")

    def with_submission(self, *, submitted_to_host: bool, execution_stage: str) -> ActionRequestRecord:
        return ActionRequestRecord(
            record_id=self.record_id,
            moment_id=self.moment_id,
            match_id=self.match_id,
            match_generation=self.match_generation,
            seat=self.seat,
            task_id=self.task_id,
            squad_id=self.squad_id,
            tick=self.tick,
            request_kind=self.request_kind,
            proposal_id=self.proposal_id,
            action_id=self.action_id,
            lease_id=self.lease_id,
            lease_grant_seq=self.lease_grant_seq,
            command_seq=self.command_seq,
            orders=self.orders,
            emits_new_order=self.emits_new_order,
            submitted_to_host=submitted_to_host,
            execution_stage=execution_stage,
            reason=self.reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": "2_action_request",
            "record_id": self.record_id,
            "moment_id": self.moment_id,
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "task_id": self.task_id,
            "squad_id": self.squad_id,
            "tick": self.tick,
            "request_kind": self.request_kind,
            "proposal_id": self.proposal_id,
            "action_id": self.action_id,
            "lease_id": self.lease_id,
            "lease_grant_seq": self.lease_grant_seq,
            "command_seq": self.command_seq,
            "orders": [o.to_dict() for o in self.orders],
            "emits_new_order": self.emits_new_order,
            "submitted_to_host": self.submitted_to_host,
            "execution_stage": self.execution_stage,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionRequestRecord:
        require(isinstance(data, dict) and data.get("layer") == "2_action_request",
                "invalid ActionRequestRecord")
        return cls(
            record_id=data["record_id"],
            moment_id=data.get("moment_id"),
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            task_id=data.get("task_id"),
            squad_id=data["squad_id"],
            tick=data["tick"],
            request_kind=data["request_kind"],
            proposal_id=data.get("proposal_id"),
            action_id=data.get("action_id"),
            lease_id=data.get("lease_id"),
            lease_grant_seq=data.get("lease_grant_seq"),
            command_seq=data.get("command_seq", 0),
            orders=tuple(UnitOrderSpec.from_dict(o) for o in data.get("orders", ())),
            emits_new_order=data["emits_new_order"],
            submitted_to_host=data["submitted_to_host"],
            execution_stage=data["execution_stage"],
            reason=data.get("reason", ""),
        )


@dataclass(frozen=True, slots=True)
class AcceptanceRecord:
    """Layer 3: Host acceptance / rejection / unknown / not-submitted feedback."""
    record_id: str
    moment_id: str | None
    match_id: str
    match_generation: int
    seat: int
    task_id: str | None
    squad_id: str
    tick: int
    receipt_id: str | None
    lease_id: int | None
    lease_grant_seq: int | None
    command_seq: int
    unit_id: int | None
    order_verb: str
    status: str
    provenance: AcceptanceProvenance
    can_prove_real_live_execution: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        require(isinstance(self.record_id, str) and bool(self.record_id.strip()), "invalid record_id")
        if self.moment_id is not None:
            require(isinstance(self.moment_id, str) and len(self.moment_id) == 64, "invalid moment_id")
        require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        require(is_int(self.match_generation) and self.match_generation >= 1, "invalid match_generation")
        require(is_int(self.seat) and self.seat >= 0, "invalid seat")
        if self.task_id is not None:
            require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        require(isinstance(self.squad_id, str) and bool(self.squad_id.strip()), "invalid squad_id")
        require(is_int(self.tick) and self.tick >= 0, "invalid tick")
        if self.receipt_id is not None:
            require(isinstance(self.receipt_id, str) and bool(self.receipt_id.strip()), "invalid receipt_id")
        if self.lease_id is not None:
            require(is_int(self.lease_id) and self.lease_id > 0, "invalid lease_id")
        if self.lease_grant_seq is not None:
            require(is_int(self.lease_grant_seq) and self.lease_grant_seq > 0, "invalid lease_grant_seq")
        require(is_int(self.command_seq) and self.command_seq >= 0, "invalid command_seq")
        if self.unit_id is not None:
            require(is_int(self.unit_id) and self.unit_id >= 0, "invalid unit_id")
        require(isinstance(self.order_verb, str), "invalid order_verb")
        require(self.status in VALID_ACCEPTANCE_STATUSES, f"invalid acceptance status: {self.status!r}")
        require(isinstance(self.provenance, AcceptanceProvenance), "invalid provenance")
        require(isinstance(self.can_prove_real_live_execution, bool),
                "can_prove_real_live_execution must be bool")
        if self.provenance != AcceptanceProvenance.REAL_HOST_READBACK:
            require(self.can_prove_real_live_execution is False,
                    "offline/shadow/unproven acceptance MUST NOT claim real live execution proof")
        if self.provenance in (
            AcceptanceProvenance.NOT_SUBMITTED_TO_HOST,
            AcceptanceProvenance.SHADOW_UNEXECUTED,
            AcceptanceProvenance.UNPROVEN_SOURCE,
        ):
            require(self.status != "accepted",
                    "unsubmitted, shadow, or unproven proposal MUST NOT record status='accepted'")
        require(isinstance(self.reason, str), "invalid reason")

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": "3_host_acceptance",
            "record_id": self.record_id,
            "moment_id": self.moment_id,
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "task_id": self.task_id,
            "squad_id": self.squad_id,
            "tick": self.tick,
            "receipt_id": self.receipt_id,
            "lease_id": self.lease_id,
            "lease_grant_seq": self.lease_grant_seq,
            "command_seq": self.command_seq,
            "unit_id": self.unit_id,
            "order_verb": self.order_verb,
            "status": self.status,
            "provenance": self.provenance.value,
            "can_prove_real_live_execution": self.can_prove_real_live_execution,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AcceptanceRecord:
        require(isinstance(data, dict) and data.get("layer") == "3_host_acceptance",
                "invalid AcceptanceRecord")
        return cls(
            record_id=data["record_id"],
            moment_id=data.get("moment_id"),
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            task_id=data.get("task_id"),
            squad_id=data["squad_id"],
            tick=data["tick"],
            receipt_id=data.get("receipt_id"),
            lease_id=data.get("lease_id"),
            lease_grant_seq=data.get("lease_grant_seq"),
            command_seq=data.get("command_seq", 0),
            unit_id=data.get("unit_id"),
            order_verb=data.get("order_verb", ""),
            status=data["status"],
            provenance=AcceptanceProvenance(data["provenance"]),
            can_prove_real_live_execution=data["can_prove_real_live_execution"],
            reason=data.get("reason", ""),
        )


@dataclass(frozen=True, slots=True)
class StateTransitionEvidence:
    """Layer 4: Authentic TaskStateMachine transition and authority journal evidence."""
    record_id: str
    moment_id: str | None
    match_id: str
    match_generation: int
    seat: int
    task_id: str | None
    squad_id: str
    lease_id: int | None
    tick: int
    transition_seq: int
    transition_kind: str
    from_state: str | None
    to_state: str | None
    reason: str
    event_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require(isinstance(self.record_id, str) and bool(self.record_id.strip()), "invalid record_id")
        if self.moment_id is not None:
            require(isinstance(self.moment_id, str) and len(self.moment_id) == 64, "invalid moment_id")
        require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        require(is_int(self.match_generation) and self.match_generation >= 1, "invalid match_generation")
        require(is_int(self.seat) and self.seat >= 0, "invalid seat")
        if self.task_id is not None:
            require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        require(isinstance(self.squad_id, str) and bool(self.squad_id.strip()), "invalid squad_id")
        if self.lease_id is not None:
            require(is_int(self.lease_id) and self.lease_id > 0, "invalid lease_id")
        require(is_int(self.tick) and self.tick >= 0, "invalid tick")
        require(is_int(self.transition_seq) and self.transition_seq >= 1, "invalid transition_seq")
        require(isinstance(self.transition_kind, str) and bool(self.transition_kind.strip()),
                "invalid transition_kind")
        require(isinstance(self.reason, str), "invalid reason")
        object.__setattr__(self, "event_ids", tuple(str(e) for e in self.event_ids))

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": "4_state_transition",
            "record_id": self.record_id,
            "moment_id": self.moment_id,
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "task_id": self.task_id,
            "squad_id": self.squad_id,
            "lease_id": self.lease_id,
            "tick": self.tick,
            "transition_seq": self.transition_seq,
            "transition_kind": self.transition_kind,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "reason": self.reason,
            "event_ids": list(self.event_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateTransitionEvidence:
        require(isinstance(data, dict) and data.get("layer") == "4_state_transition",
                "invalid StateTransitionEvidence")
        return cls(
            record_id=data["record_id"],
            moment_id=data.get("moment_id"),
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            task_id=data.get("task_id"),
            squad_id=data["squad_id"],
            lease_id=data.get("lease_id"),
            tick=data["tick"],
            transition_seq=data["transition_seq"],
            transition_kind=data["transition_kind"],
            from_state=data.get("from_state"),
            to_state=data.get("to_state"),
            reason=data["reason"],
            event_ids=tuple(data.get("event_ids", ())),
        )


@dataclass(frozen=True, slots=True)
class CausalBoundary:
    """Explicit causal attribution and non-conflation guarantees for Layer 5 effects."""
    attribution_status: CausalAttributionStatus
    suggested_plan_executed: bool
    unexecuted_proposal: bool
    duplicate_orders_emitted: int = 0
    control_contended: bool = False
    control_lost: bool = False
    clock_fault: bool = False
    payment_occurred: bool = False
    is_formal_q_label: bool = False
    not_full_match_outcome: bool = True
    evidence_source: str = "offline_public_sim_surrogate"
    live_verified: bool = False

    def __post_init__(self) -> None:
        require(isinstance(self.attribution_status, CausalAttributionStatus),
                "invalid attribution_status")
        for flag in (
            "suggested_plan_executed", "unexecuted_proposal",
            "control_contended", "control_lost", "clock_fault",
            "payment_occurred", "is_formal_q_label", "not_full_match_outcome",
            "live_verified",
        ):
            require(isinstance(getattr(self, flag), bool), f"{flag} must be bool")
        require(is_int(self.duplicate_orders_emitted) and self.duplicate_orders_emitted >= 0,
                "invalid duplicate_orders_emitted")
        require(self.is_formal_q_label is False,
                "T5 prep MUST NOT emit formal tactical Q labels")
        require(self.not_full_match_outcome is True,
                "short-horizon task effect MUST NOT be treated as a full-match win/loss outcome")
        require(self.live_verified is False,
                "offline surrogate evidence MUST NOT claim live_verified=True")
        if self.unexecuted_proposal:
            require(not self.suggested_plan_executed,
                    "unexecuted_proposal cannot also claim suggested_plan_executed=True")
            require(self.attribution_status != CausalAttributionStatus.EXECUTED_AND_OBSERVED,
                    "unexecuted_proposal cannot claim EXECUTED_AND_OBSERVED")
        require(isinstance(self.evidence_source, str) and bool(self.evidence_source.strip()),
                "invalid evidence_source")

    def to_dict(self) -> dict[str, Any]:
        return {
            "attribution_status": self.attribution_status.value,
            "suggested_plan_executed": self.suggested_plan_executed,
            "unexecuted_proposal": self.unexecuted_proposal,
            "duplicate_orders_emitted": self.duplicate_orders_emitted,
            "control_contended": self.control_contended,
            "control_lost": self.control_lost,
            "clock_fault": self.clock_fault,
            "payment_occurred": self.payment_occurred,
            "is_formal_q_label": self.is_formal_q_label,
            "not_full_match_outcome": self.not_full_match_outcome,
            "evidence_source": self.evidence_source,
            "live_verified": self.live_verified,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CausalBoundary:
        require(isinstance(data, dict), "CausalBoundary must be dict")
        return cls(
            attribution_status=CausalAttributionStatus(data["attribution_status"]),
            suggested_plan_executed=data["suggested_plan_executed"],
            unexecuted_proposal=data["unexecuted_proposal"],
            duplicate_orders_emitted=data.get("duplicate_orders_emitted", 0),
            control_contended=data.get("control_contended", False),
            control_lost=data.get("control_lost", False),
            clock_fault=data.get("clock_fault", False),
            payment_occurred=data.get("payment_occurred", False),
            is_formal_q_label=data.get("is_formal_q_label", False),
            not_full_match_outcome=data.get("not_full_match_outcome", True),
            evidence_source=data.get("evidence_source", "offline_public_sim_surrogate"),
            live_verified=data.get("live_verified", False),
        )


@dataclass(frozen=True, slots=True)
class ObservedEffectRecord:
    """Layer 5: Independent seat-visible factual effects over a post-decision window."""
    record_id: str
    moment_id: str
    match_id: str
    match_generation: int
    seat: int
    task_id: str | None
    goal_id: str
    squad_id: str
    start_tick: int
    end_tick: int
    unit_ids: tuple[int, ...]
    start_positions: dict[int, tuple[float, float]]
    end_positions: dict[int, tuple[float, float]]
    mean_displacement: float
    start_total_hp: float
    end_total_hp: float
    hp_delta: float
    units_lost: int
    under_attack_ticks: int
    final_task_state: str
    completed: bool
    abandoned: bool
    invalidated: bool
    out_of_control: bool
    yielded_to_base: bool
    visible_enemies_start: int
    visible_enemies_end: int
    visible_hazards_seen: tuple[str, ...]
    target_visible_start: bool | None
    target_visible_end: bool | None
    causal_boundary: CausalBoundary

    def __post_init__(self) -> None:
        require(isinstance(self.record_id, str) and bool(self.record_id.strip()), "invalid record_id")
        require(isinstance(self.moment_id, str) and len(self.moment_id) == 64, "invalid moment_id")
        require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        require(is_int(self.match_generation) and self.match_generation >= 1, "invalid match_generation")
        require(is_int(self.seat) and self.seat >= 0, "invalid seat")
        if self.task_id is not None:
            require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        require(isinstance(self.goal_id, str) and bool(self.goal_id.strip()), "invalid goal_id")
        require(isinstance(self.squad_id, str) and bool(self.squad_id.strip()), "invalid squad_id")
        require(is_int(self.start_tick) and self.start_tick >= 0, "invalid start_tick")
        require(is_int(self.end_tick) and self.end_tick >= self.start_tick, "invalid end_tick")
        uids = tuple(sorted(self.unit_ids))
        require(all(is_int(u) and u >= 0 for u in uids), "invalid unit_ids")
        object.__setattr__(self, "unit_ids", uids)
        for name in ("start_positions", "end_positions"):
            raw = getattr(self, name)
            require(isinstance(raw, dict), f"{name} must be dict")
            norm_pos_map: dict[int, tuple[float, float]] = {}
            for k, pt in sorted(raw.items()):
                require(is_int(k) and k >= 0 and isinstance(pt, (tuple, list)) and len(pt) == 2
                        and is_finite_number(pt[0]) and is_finite_number(pt[1]),
                        f"invalid {name} entry")
                norm_pos_map[k] = (round(float(pt[0]), 4), round(float(pt[1]), 4))
            object.__setattr__(self, name, norm_pos_map)
        for num in ("mean_displacement", "start_total_hp", "end_total_hp", "hp_delta"):
            val = getattr(self, num)
            require(is_finite_number(val), f"non-finite {num}")
            object.__setattr__(self, num, round(float(val), 4))
        for cnt in ("units_lost", "under_attack_ticks", "visible_enemies_start", "visible_enemies_end"):
            require(is_int(getattr(self, cnt)) and getattr(self, cnt) >= 0, f"invalid {cnt}")
        require(isinstance(self.final_task_state, str) and bool(self.final_task_state.strip()),
                "invalid final_task_state")
        for flag in ("completed", "abandoned", "invalidated", "out_of_control", "yielded_to_base"):
            require(isinstance(getattr(self, flag), bool), f"{flag} must be bool")
        object.__setattr__(self, "visible_hazards_seen", tuple(sorted(set(self.visible_hazards_seen))))
        require(isinstance(self.causal_boundary, CausalBoundary), "invalid causal_boundary")

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": "5_observed_effect",
            "record_id": self.record_id,
            "moment_id": self.moment_id,
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "task_id": self.task_id,
            "goal_id": self.goal_id,
            "squad_id": self.squad_id,
            "start_tick": self.start_tick,
            "end_tick": self.end_tick,
            "unit_ids": list(self.unit_ids),
            "start_positions": {str(k): list(v) for k, v in sorted(self.start_positions.items())},
            "end_positions": {str(k): list(v) for k, v in sorted(self.end_positions.items())},
            "mean_displacement": self.mean_displacement,
            "start_total_hp": self.start_total_hp,
            "end_total_hp": self.end_total_hp,
            "hp_delta": self.hp_delta,
            "units_lost": self.units_lost,
            "under_attack_ticks": self.under_attack_ticks,
            "final_task_state": self.final_task_state,
            "completed": self.completed,
            "abandoned": self.abandoned,
            "invalidated": self.invalidated,
            "out_of_control": self.out_of_control,
            "yielded_to_base": self.yielded_to_base,
            "visible_enemies_start": self.visible_enemies_start,
            "visible_enemies_end": self.visible_enemies_end,
            "visible_hazards_seen": list(self.visible_hazards_seen),
            "target_visible_start": self.target_visible_start,
            "target_visible_end": self.target_visible_end,
            "causal_boundary": self.causal_boundary.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObservedEffectRecord:
        require(isinstance(data, dict) and data.get("layer") == "5_observed_effect",
                "invalid ObservedEffectRecord")
        return cls(
            record_id=data["record_id"],
            moment_id=data["moment_id"],
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            task_id=data.get("task_id"),
            goal_id=data["goal_id"],
            squad_id=data["squad_id"],
            start_tick=data["start_tick"],
            end_tick=data["end_tick"],
            unit_ids=tuple(data["unit_ids"]),
            start_positions={int(k): (float(v[0]), float(v[1])) for k, v in data["start_positions"].items()},
            end_positions={int(k): (float(v[0]), float(v[1])) for k, v in data["end_positions"].items()},
            mean_displacement=data["mean_displacement"],
            start_total_hp=data["start_total_hp"],
            end_total_hp=data["end_total_hp"],
            hp_delta=data["hp_delta"],
            units_lost=data["units_lost"],
            under_attack_ticks=data["under_attack_ticks"],
            final_task_state=data["final_task_state"],
            completed=data["completed"],
            abandoned=data["abandoned"],
            invalidated=data["invalidated"],
            out_of_control=data["out_of_control"],
            yielded_to_base=data["yielded_to_base"],
            visible_enemies_start=data["visible_enemies_start"],
            visible_enemies_end=data["visible_enemies_end"],
            visible_hazards_seen=tuple(data["visible_hazards_seen"]),
            target_visible_start=data.get("target_visible_start"),
            target_visible_end=data.get("target_visible_end"),
            causal_boundary=CausalBoundary.from_dict(data["causal_boundary"]),
        )


class TaskEvidenceLedger:
    """Bounded, seat-correlatable, 5-layer separated audit store for task decision evidence."""

    def __init__(self, *, max_entries_per_stream: int = 2048) -> None:
        require(is_int(max_entries_per_stream) and max_entries_per_stream > 0,
                "invalid max_entries_per_stream")
        self._max_entries = max_entries_per_stream
        self._moments: list[TaskDecisionMoment] = []
        self._suggestions: list[SuggestionRecord] = []
        self._action_requests: list[ActionRequestRecord] = []
        self._acceptances: list[AcceptanceRecord] = []
        self._transitions: list[StateTransitionEvidence] = []
        self._effects: list[ObservedEffectRecord] = []
        self._seq: dict[str, int] = {
            "sug": 0,
            "req": 0,
            "acc": 0,
            "trn": 0,
            "eff": 0,
        }

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def moments(self) -> tuple[TaskDecisionMoment, ...]:
        return tuple(self._moments)

    @property
    def suggestions(self) -> tuple[SuggestionRecord, ...]:
        return tuple(self._suggestions)

    @property
    def action_requests(self) -> tuple[ActionRequestRecord, ...]:
        return tuple(self._action_requests)

    @property
    def acceptances(self) -> tuple[AcceptanceRecord, ...]:
        return tuple(self._acceptances)

    @property
    def state_transitions(self) -> tuple[StateTransitionEvidence, ...]:
        return tuple(self._transitions)

    @property
    def observed_effects(self) -> tuple[ObservedEffectRecord, ...]:
        return tuple(self._effects)

    def next_id(self, prefix: str, seat: int) -> str:
        require(prefix in self._seq, f"unknown id prefix: {prefix!r}")
        self._seq[prefix] += 1
        return f"{prefix}-{seat}-{self._seq[prefix]}"

    def _append_bounded(self, stream: list[Any], item: Any) -> None:
        stream.append(item)
        if len(stream) > self._max_entries:
            del stream[:-self._max_entries]

    def add_moment(self, moment: TaskDecisionMoment) -> None:
        require(isinstance(moment, TaskDecisionMoment), "expected TaskDecisionMoment")
        self._append_bounded(self._moments, moment)

    def add_suggestion(self, record: SuggestionRecord) -> None:
        require(isinstance(record, SuggestionRecord), "expected SuggestionRecord")
        self._append_bounded(self._suggestions, record)

    def add_action_request(self, record: ActionRequestRecord) -> None:
        require(isinstance(record, ActionRequestRecord), "expected ActionRequestRecord")
        self._append_bounded(self._action_requests, record)

    def mark_proposal_submitted(
        self,
        proposal_id: str,
        *,
        submitted_to_host: bool = True,
        execution_stage: str = "submitted_to_offline_surrogate",
    ) -> ActionRequestRecord | None:
        for idx in range(len(self._action_requests) - 1, -1, -1):
            rec = self._action_requests[idx]
            if rec.proposal_id == proposal_id:
                updated = rec.with_submission(
                    submitted_to_host=submitted_to_host,
                    execution_stage=execution_stage,
                )
                self._action_requests[idx] = updated
                return updated
        return None

    def add_acceptance(self, record: AcceptanceRecord) -> None:
        require(isinstance(record, AcceptanceRecord), "expected AcceptanceRecord")
        self._append_bounded(self._acceptances, record)

    def add_transition(self, record: StateTransitionEvidence) -> None:
        require(isinstance(record, StateTransitionEvidence), "expected StateTransitionEvidence")
        self._append_bounded(self._transitions, record)

    def add_effect(self, record: ObservedEffectRecord) -> None:
        require(isinstance(record, ObservedEffectRecord), "expected ObservedEffectRecord")
        self._append_bounded(self._effects, record)

    def correlate(
        self,
        *,
        match_id: str | None = None,
        match_generation: int | None = None,
        seat: int | None = None,
        task_id: str | None = None,
        squad_id: str | None = None,
        moment_id: str | None = None,
    ) -> dict[str, tuple[Any, ...]]:
        """Query all 5 separated evidence layers plus moments by stable identity keys."""
        def _match(obj: Any) -> bool:
            if match_id is not None and obj.match_id != match_id:
                return False
            if match_generation is not None and obj.match_generation != match_generation:
                return False
            if seat is not None and obj.seat != seat:
                return False
            obj_task = obj.intent.task_id if isinstance(obj, TaskDecisionMoment) else obj.task_id
            if task_id is not None and obj_task != task_id:
                return False
            obj_squad = obj.squad.squad_id if isinstance(obj, TaskDecisionMoment) else obj.squad_id
            if squad_id is not None and obj_squad != squad_id:
                return False
            obj_mid = obj.moment_id
            if moment_id is not None and obj_mid != moment_id:
                return False
            return True

        return {
            "moments": tuple(m for m in self._moments if _match(m)),
            "suggestions": tuple(s for s in self._suggestions if _match(s)),
            "action_requests": tuple(r for r in self._action_requests if _match(r)),
            "acceptances": tuple(a for a in self._acceptances if _match(a)),
            "state_transitions": tuple(t for t in self._transitions if _match(t)),
            "observed_effects": tuple(e for e in self._effects if _match(e)),
        }

    def verify_layer_separation(self, *, allow_trained_weights: bool = False) -> None:
        """Verify strict 5-layer separation and cross-layer identity invariants."""
        moment_by_id = {m.moment_id: m for m in self._moments}
        for m in self._moments:
            require(m.uses_referee_state is False, "moment leaked referee state flag")
        for s in self._suggestions:
            require(s.is_static_suggestion_only is True, "suggestion violated static-only invariant")
            if not allow_trained_weights:
                require(s.uses_trained_weights is False, "trained weights forbidden in T5 prep")
            if not s.fallback_triggered:
                require(s.suggested_candidate_id in s.legal_candidate_ids,
                        "non-fallback suggestion picked candidate outside legal_candidate_ids")
            m = moment_by_id.get(s.moment_id)
            if m is not None:
                require(
                    s.match_id == m.match_id
                    and s.match_generation == m.match_generation
                    and s.seat == m.seat
                    and s.squad_id == m.squad.squad_id,
                    "suggestion identity mismatch against moment",
                )
        for r in self._action_requests:
            if r.moment_id is not None and r.moment_id in moment_by_id:
                m = moment_by_id[r.moment_id]
                require(
                    r.match_id == m.match_id
                    and r.match_generation == m.match_generation
                    and r.seat == m.seat
                    and r.squad_id == m.squad.squad_id,
                    "action_request identity mismatch against moment",
                )
        for a in self._acceptances:
            if a.provenance != AcceptanceProvenance.REAL_HOST_READBACK:
                require(a.can_prove_real_live_execution is False,
                        "non-live acceptance claimed real live execution proof")
            if a.moment_id is not None and a.moment_id in moment_by_id:
                m = moment_by_id[a.moment_id]
                require(
                    a.match_id == m.match_id
                    and a.match_generation == m.match_generation
                    and a.seat == m.seat,
                    "acceptance identity mismatch against moment",
                )
        for t in self._transitions:
            if t.moment_id is not None and t.moment_id in moment_by_id:
                m = moment_by_id[t.moment_id]
                require(
                    t.match_id == m.match_id
                    and t.match_generation == m.match_generation
                    and t.seat == m.seat,
                    "state_transition identity mismatch against moment",
                )
        for e in self._effects:
            cb = e.causal_boundary
            require(cb.is_formal_q_label is False, "formal Q label forbidden in T5 prep")
            require(cb.not_full_match_outcome is True, "short-horizon effect cannot claim full-match outcome")
            require(cb.live_verified is False, "offline effect cannot claim live_verified=True")
            if cb.unexecuted_proposal:
                require(not cb.suggested_plan_executed, "unexecuted proposal marked executed")
            m = moment_by_id.get(e.moment_id)
            if m is not None:
                require(
                    e.match_id == m.match_id
                    and e.match_generation == m.match_generation
                    and e.seat == m.seat
                    and e.squad_id == m.squad.squad_id,
                    "observed_effect identity mismatch against moment",
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": EVIDENCE_SCHEMA_VERSION,
            "max_entries": self._max_entries,
            "seq": dict(sorted(self._seq.items())),
            "moments": [m.to_dict() for m in self._moments],
            "suggestions": [s.to_dict() for s in self._suggestions],
            "action_requests": [r.to_dict() for r in self._action_requests],
            "acceptances": [a.to_dict() for a in self._acceptances],
            "state_transitions": [t.to_dict() for t in self._transitions],
            "observed_effects": [e.to_dict() for e in self._effects],
        }

    def digest(self) -> str:
        return canonical_digest(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskEvidenceLedger:
        require(isinstance(data, dict) and data.get("schema") == EVIDENCE_SCHEMA_VERSION,
                "unsupported TaskEvidenceLedger schema")
        ledger = cls(max_entries_per_stream=data["max_entries"])
        raw_seq = data.get("seq", {})
        require(isinstance(raw_seq, dict) and set(raw_seq) == set(ledger._seq), "invalid ledger seq")
        for k, v in raw_seq.items():
            require(is_int(v) and v >= 0, f"invalid ledger seq[{k}]")
            ledger._seq[k] = v
        for m in data["moments"]:
            ledger.add_moment(TaskDecisionMoment.from_dict(m))
        for s in data["suggestions"]:
            ledger.add_suggestion(SuggestionRecord.from_dict(s))
        for r in data["action_requests"]:
            ledger.add_action_request(ActionRequestRecord.from_dict(r))
        for a in data["acceptances"]:
            ledger.add_acceptance(AcceptanceRecord.from_dict(a))
        for t in data["state_transitions"]:
            ledger.add_transition(StateTransitionEvidence.from_dict(t))
        for e in data["observed_effects"]:
            ledger.add_effect(ObservedEffectRecord.from_dict(e))
        ledger.verify_layer_separation()
        return ledger
