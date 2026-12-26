"""Strict 5-layer evidence separation and auditing for training-side task decisions.

Explicitly separates five layers that MUST NEVER be conflated:
1. ``SuggestionRecord``      -- static scorer recommendation (proves NOTHING about execution)
2. ``ActionRequestRecord``   -- reference OrderProposal / LeaseDirective / BaseYield / no-op
3. ``AcceptanceRecord``      -- raw host claim (``host_status``) kept apart from the T0 verdict on it
   (``authority_verdict``); only a verified claim bound to one exact request is ``accepted``
4. ``StateTransitionEvidence`` -- authentic ``TaskStateMachine`` transition & authority journal
5. ``ObservedEffectRecord`` + ``CausalBoundary`` -- independent seat-visible factual outcomes
   (positions, HP delta, completion/failure, visible enemy/hazard state, payment flag, and
   explicit causal attribution boundary; NEVER formal tactical Q labels or full-match win/loss).

Pure Python standard library ONLY.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Sequence

from tools.task_model import (
    DecisionKind,
    HostReceipt,
    ReceiptStatus,
    SeatObservation,
    TransitionKind,
    UnitOrderSpec,
    canonical_digest,
)
from .schema import (
    CANDIDATE_SLOT_IDS,
    EVIDENCE_SCHEMA_VERSION,
    AcceptanceProvenance,
    AuthorityVerdict,
    CausalAttributionStatus,
    TaskDecisionMoment,
    is_finite_number,
    is_int,
    require,
    strict_restore,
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
    "fallback_reply",      # admitted reply to the host's own seq-0 fallback order, not to our command
    "not_authoritative",   # raw claim kept for audit; T0 (or the adapter) did not admit it
))
COMMAND_STATUSES = frozenset(("accepted", "rejected", "cancelled", "unknown"))
# Sources whose receipts may be shown to T0. A copy from anywhere else neither helps nor harms.
RECEIPT_PROVENANCES = frozenset((
    AcceptanceProvenance.OFFLINE_COMMAND_CONTROL_SURROGATE,
    AcceptanceProvenance.REAL_HOST_READBACK,
))
HOST_STATUSES = frozenset(s.value for s in ReceiptStatus)
UNADMITTED_VERDICTS = frozenset((
    AuthorityVerdict.REJECTED,
    AuthorityVerdict.DUPLICATE_IGNORED,
    AuthorityVerdict.CONFLICTING,
    AuthorityVerdict.UNPROVEN,
))
# Host-side closures that are not an answer to our own revoke directive.
HOST_CLOSURE_REASONS = frozenset((
    "timeout", "actor_lost", "control_lost", "stale_command", "queue_changed", "dispatch_failed",
))
DIRECTIVE_REQUEST_KINDS = frozenset(("lease_directive", "base_yield"))
# Rulings which state that a claim came before the submission of the request it names.
EARLY_RECEIPT_REASONS = frozenset((
    "request_not_submitted", "request_recorded_as_not_submitted", "receipt_before_submission",
))
# T0 refuses these acceptances only because the lease is no longer open: the host still did it.
CLOSED_LEASE_REASONS = frozenset(("accepted_for_non_active_lease", "stale_closed_lease"))
# T0 refuses these refusals only because the command, or its lease, was settled before they came.
SETTLED_REFUSAL_REASONS = frozenset((
    "stale_or_unexpected_rejected_seq", "stale_or_unexpected_cancelled_seq",
    "duplicate_or_unexpected_cancelled_unit", "stale_closed_lease",
))
VALID_TRANSITION_ATTRIBUTIONS = frozenset(("decision", "confirmed_command", "unattributed"))
# Exact false dates kept per request. Beyond that every date from the first dropped one is void.
MAX_FALSE_DATES = 256
# Conflicting receipt ids kept per request. Once full, no further receipt can answer the request.
MAX_CONFLICTING_IDS = 256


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
        return strict_restore("SuggestionRecord", data, cls._build)

    @classmethod
    def _build(cls, data: dict[str, Any]) -> SuggestionRecord:
        require(data["layer"] == "1_static_suggestion", "invalid SuggestionRecord")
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
    """Layer 2: Action request emitted by TaskStateMachine (or explicit no-op / blocked).

    The last block of fields is everything host claims have established about this request that can
    withhold a receipt or refuse a proof. It is learned when a claim is logged and kept as long as
    the request itself, whatever became of its units. Evicting a Layer 3 record can therefore only
    remove support for a proof; it never lifts a doubt.
    """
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
    submitted_tick: int | None = None   # this seat's clock when the adapter reported the dispatch
    # Latest date of a host claim about this request known to precede its submission, and the
    # Layer 3 record that set it. Kept here so it outlives that record and any receipt id.
    early_receipt_tick: int | None = None
    early_receipt_record_id: str | None = None
    # Dates claimed after the submission but before they had come, and the first of those that no
    # longer fitted. They matter only once an early claim exists: only then must a date by itself
    # prove that a claim follows the submission.
    false_dates: tuple[int, ...] = ()
    false_dates_from: int | None = None
    receipts_conflict: bool = False             # a claim about it, or an id it rests on, is in conflict
    conflicting_ids: tuple[str, ...] = ()       # ids of such claims, none of which may count later
    accepted_units: tuple[int, ...] = ()        # units the host reported as having taken this order
    # Units whose refusal cannot be relied on: a claim dated since the submission says the order was
    # taken or its fate is unknown, or the refusal's own receipt id turned out to be in conflict.
    contested_units: tuple[int, ...] = ()
    host_closure: str | None = None             # the host closed the lease by itself, for this reason
    declared_unsent: bool = False               # recorded as never submitted; it cannot be sent later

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
        require(self.submitted_to_host == (self.submitted_tick is not None),
                "submitted_tick must be present exactly when submitted_to_host")
        if self.submitted_tick is not None:
            require(is_int(self.submitted_tick) and self.submitted_tick >= self.tick,
                    "submitted_tick must not precede the request")
        require((self.early_receipt_tick is None) == (self.early_receipt_record_id is None),
                "an early receipt needs both its tick and its record")
        if self.early_receipt_tick is not None:
            require(is_int(self.early_receipt_tick) and self.early_receipt_tick >= 0
                    and isinstance(self.early_receipt_record_id, str)
                    and bool(self.early_receipt_record_id.strip())
                    and self.lease_id is not None and self.lease_grant_seq is not None,
                    "invalid early receipt")
        for name in ("false_dates", "accepted_units", "contested_units"):
            values = tuple(getattr(self, name))
            require(all(is_int(v) and v >= 0 for v in values)
                    and all(a < b for a, b in zip(values, values[1:])), f"invalid {name}")
            object.__setattr__(self, name, values)
        require(len(self.false_dates) <= MAX_FALSE_DATES
                and (not self.false_dates or (
                    self.submitted_tick is not None and self.false_dates[0] > self.submitted_tick)),
                "invalid false_dates")
        require(self.false_dates_from is None or (
            is_int(self.false_dates_from) and len(self.false_dates) == MAX_FALSE_DATES
            and self.false_dates_from > self.false_dates[-1]), "invalid false_dates_from")
        require(set(self.contested_units) <= {o.unit_id for o in orders}, "invalid contested_units")
        require(set(self.accepted_units) <= set(self.contested_units), "invalid accepted_units")
        ids = tuple(self.conflicting_ids)
        require(len(ids) <= MAX_CONFLICTING_IDS and all(isinstance(i, str) and bool(i.strip()) for i in ids)
                and all(a < b for a, b in zip(ids, ids[1:])) and (not ids or self.receipts_conflict),
                "invalid conflicting_ids")
        object.__setattr__(self, "conflicting_ids", ids)
        require(isinstance(self.receipts_conflict, bool) and isinstance(self.declared_unsent, bool),
                "receipts_conflict and declared_unsent must be bool")
        require(not (self.declared_unsent and self.submitted_to_host),
                "request already recorded as not submitted")
        require(self.host_closure is None or (
            self.host_closure in HOST_CLOSURE_REASONS and self.request_kind in DIRECTIVE_REQUEST_KINDS),
            "invalid host_closure")
        if self.request_kind == "no_order_continue":
            require(not self.emits_new_order and not orders,
                    "no_order_continue must emit zero new orders")
        if self.request_kind == "order_proposal":
            require(self.emits_new_order and bool(orders) and self.proposal_id is not None
                    and self.action_id is not None and self.task_id is not None
                    and self.lease_id is not None and self.lease_grant_seq is not None
                    and self.command_seq > 0,
                    "order_proposal requires orders and its exact task, lease, command and action")
        require(isinstance(self.execution_stage, str) and bool(self.execution_stage.strip()),
                "invalid execution_stage")
        if self.submitted_to_host:
            require(self.execution_stage != "shadow_unexecuted",
                    "submitted_to_host=True cannot use execution_stage='shadow_unexecuted'")
        require(isinstance(self.reason, str), "invalid reason")

    def with_submission(self, *, submitted_tick: int, execution_stage: str) -> ActionRequestRecord:
        return replace(self, submitted_to_host=True, submitted_tick=submitted_tick,
                       execution_stage=execution_stage)

    def sent_by(self, tick: int) -> bool:
        """Whether this request had already been handed to the host at ``tick``."""
        return self.submitted_tick is not None and self.submitted_tick <= tick

    def is_false_date(self, tick: int) -> bool:
        return tick in self.false_dates or (
            self.false_dates_from is not None and tick >= self.false_dates_from
        )

    def follows_early_claims(self, tick: int) -> bool:
        """Whether ``tick`` is late enough to follow the submission and every earlier claim.

        Ticks cannot order events within one tick. That is harmless until a claim is known to
        precede the submission: the host may then repeat it under a new id, so only a tick later
        than both the submission and every such claim will do.
        """
        if not self.sent_by(tick):
            return False
        return self.early_receipt_tick is None or tick > max(self.submitted_tick, self.early_receipt_tick)

    def answerable_at(self, tick: int) -> bool:
        """Whether a host claim dated ``tick`` provably follows the submission."""
        return self.follows_early_claims(tick) and (
            self.early_receipt_tick is None or not self.is_false_date(tick)
        )

    def with_claim_date(self, tick: int, *, seen: int, source: str) -> ActionRequestRecord:
        """This request after a claim about it dated ``tick`` reached this seat at ``seen``.

        A claim precedes the submission if it arrived first or is dated earlier. The result does
        not depend on the order in which claims are learned.
        """
        if self.submitted_tick is None or tick < self.submitted_tick:
            if self.early_receipt_tick is not None and tick <= self.early_receipt_tick:
                return self
            return replace(self, early_receipt_tick=tick, early_receipt_record_id=source)
        if tick <= max(seen, self.submitted_tick) or self.is_false_date(tick):
            return self
        dates = sorted((*self.false_dates, tick))
        limit = dates.pop() if len(dates) > MAX_FALSE_DATES else self.false_dates_from
        return replace(self, false_dates=tuple(dates), false_dates_from=limit)

    def bars_receipt_id(self, receipt_id: str) -> bool:
        return receipt_id in self.conflicting_ids or len(self.conflicting_ids) == MAX_CONFLICTING_IDS

    def units_meant_by(self, claim: AcceptanceRecord) -> set[int]:
        """The units of this command a claim about it speaks for; without a unit, all of them."""
        return {o.unit_id for o in self.orders if claim.unit_id in (None, o.unit_id)}

    def with_contested(self, units: set[int]) -> ActionRequestRecord:
        if units <= set(self.contested_units):
            return self
        return replace(self, contested_units=tuple(sorted(units.union(self.contested_units))))

    def named_by(self, claim: HostReceipt | AcceptanceRecord, host_status: str) -> bool:
        """Whether a claim of this request's own match names exactly this request."""
        if (
            self.lease_id is None or claim.lease_id != self.lease_id
            or claim.lease_grant_seq != self.lease_grant_seq
        ):
            return False
        if self.request_kind == "order_proposal":
            return host_status in COMMAND_STATUSES and claim.command_seq == self.command_seq
        return self.request_kind in DIRECTIVE_REQUEST_KINDS and host_status not in COMMAND_STATUSES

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
            "submitted_tick": self.submitted_tick,
            "early_receipt_tick": self.early_receipt_tick,
            "early_receipt_record_id": self.early_receipt_record_id,
            "false_dates": list(self.false_dates),
            "false_dates_from": self.false_dates_from,
            "receipts_conflict": self.receipts_conflict,
            "conflicting_ids": list(self.conflicting_ids),
            "accepted_units": list(self.accepted_units),
            "contested_units": list(self.contested_units),
            "host_closure": self.host_closure,
            "declared_unsent": self.declared_unsent,
            "execution_stage": self.execution_stage,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionRequestRecord:
        return strict_restore("ActionRequestRecord", data, cls._build)

    @classmethod
    def _build(cls, data: dict[str, Any]) -> ActionRequestRecord:
        require(data["layer"] == "2_action_request", "invalid ActionRequestRecord")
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
            submitted_tick=data["submitted_tick"],
            early_receipt_tick=data["early_receipt_tick"],
            early_receipt_record_id=data["early_receipt_record_id"],
            false_dates=tuple(data["false_dates"]),
            false_dates_from=data["false_dates_from"],
            receipts_conflict=data["receipts_conflict"],
            conflicting_ids=tuple(data["conflicting_ids"]),
            accepted_units=tuple(data["accepted_units"]),
            contested_units=tuple(data["contested_units"]),
            host_closure=data["host_closure"],
            declared_unsent=data["declared_unsent"],
            execution_stage=data["execution_stage"],
            reason=data.get("reason", ""),
        )


@dataclass(frozen=True, slots=True)
class AcceptanceRecord:
    """Layer 3: one raw host claim plus the separate authoritative verdict on it.

    ``host_status`` (with the lease, sequence, unit and tick fields) is what the host claimed.
    ``status`` is what may be relied on: it equals ``host_status`` only when T0 admitted the
    receipt and the adapter bound it to one exact earlier request. Any other claim is
    ``not_authoritative`` and carries no ``moment_id``, so it cannot support a suggestion.
    """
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
    host_status: str | None = None
    authority_verdict: AuthorityVerdict = AuthorityVerdict.UNPROVEN
    authority_reason: str = ""
    recorded_tick: int | None = None
    host_match_id: str | None = None
    host_action_id: str | None = None
    request_record_id: str | None = None
    proposal_id: str | None = None
    action_id: str | None = None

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
        require(isinstance(self.authority_verdict, AuthorityVerdict), "invalid authority_verdict")
        require(isinstance(self.authority_reason, str), "invalid authority_reason")
        if self.recorded_tick is not None:
            require(is_int(self.recorded_tick) and self.recorded_tick >= 0, "invalid recorded_tick")
        for name in ("host_match_id", "host_action_id", "request_record_id", "proposal_id", "action_id"):
            val = getattr(self, name)
            require(val is None or (isinstance(val, str) and bool(val.strip())), f"invalid {name}")
        self._check_verdict()

    def _check_verdict(self) -> None:
        verdict, status = self.authority_verdict, self.status
        if self.can_prove_real_live_execution:
            require(status == "accepted", "only a verified acceptance can carry live execution proof")
        if verdict == AuthorityVerdict.NOT_SUBMITTED or status == "not_submitted":
            require(verdict == AuthorityVerdict.NOT_SUBMITTED and status == "not_submitted"
                    and self.host_status is None and self.receipt_id is None,
                    "not_submitted must carry no host claim")
            return
        require(self.host_status in HOST_STATUSES and self.receipt_id is not None
                and self.recorded_tick is not None,
                "a host claim needs receipt_id, raw host_status, and recorded_tick")
        if verdict in UNADMITTED_VERDICTS:
            require(status == "not_authoritative" and bool(self.authority_reason.strip()),
                    "an unadmitted claim must be not_authoritative and explain why")
            require(self.moment_id is None and self.request_record_id is None
                    and self.proposal_id is None and self.action_id is None,
                    "an unadmitted claim cannot be attributed to a decision or request")
            return
        require(status != "not_authoritative", "a verified claim cannot be not_authoritative")
        require(self.host_match_id == self.match_id and self.lease_id is not None
                and self.lease_grant_seq is not None and self.tick <= self.recorded_tick,
                "a verified claim needs this match, an exact lease grant, and a non-future tick")
        if status == "fallback_reply":
            require(self.command_seq == 0 and self.moment_id is None and self.request_record_id is None,
                    "a fallback reply cannot be attributed to our command")
            return
        require(status == self.host_status, "verified status must equal the raw host_status")
        if status in COMMAND_STATUSES:
            require(self.command_seq > 0 and self.moment_id is not None
                    and self.request_record_id is not None and self.proposal_id is not None
                    and self.action_id is not None,
                    f"verified {status} must be bound to one exact command and action")
            require(self.host_action_id is None or self.host_action_id == self.action_id,
                    "host_action_id mismatches the bound action")
            if status == "accepted":
                require(self.unit_id is not None, "accepted requires the exact unit")
        else:
            require(self.command_seq == 0 and self.proposal_id is None and self.action_id is None,
                    "a lifecycle receipt cannot name a command")

    def names_request(self, req: ActionRequestRecord) -> bool:
        """Whether this is a trusted host claim, admitted or not, about exactly ``req``."""
        return (
            self.host_status is not None and self.provenance in RECEIPT_PROVENANCES
            and self.match_id == req.match_id and self.host_match_id == req.match_id
            and self.match_generation == req.match_generation
            and req.named_by(self, self.host_status)
        )

    def conflicts_with(self, req: ActionRequestRecord) -> bool:
        """Whether this claim about ``req`` was withheld because the host contradicted itself."""
        return (
            self.authority_verdict == AuthorityVerdict.CONFLICTING
            and self.match_id == req.match_id and self.match_generation == req.match_generation
            and req.lease_id is not None and self.lease_id == req.lease_id
            and self.lease_grant_seq == req.lease_grant_seq and self.command_seq == req.command_seq
        )

    def _reports(self, req: ActionRequestRecord, statuses: tuple[str, ...], settled: frozenset[str]) -> bool:
        """A trusted claim of one of ``statuses`` that fits ``req`` exactly.

        T0 either admitted it or turned it away for a ``settled`` reason, one that concerns only
        T0's own bookkeeping and not what the host did.
        """
        if self.host_status not in statuses or not self.names_request(req):
            return False
        if self.authority_verdict == AuthorityVerdict.VERIFIED:
            return self.request_record_id == req.record_id
        return (
            self.authority_verdict == AuthorityVerdict.REJECTED and self.authority_reason in settled
            and self.host_action_id in (None, req.action_id)
            and any(self.unit_id in (None, o.unit_id) and self.order_verb in ("", o.verb) for o in req.orders)
        )

    def reports_acceptance_of(self, req: ActionRequestRecord) -> bool:
        """Whether the host took this unit's order of ``req``, even if T0 had closed the lease."""
        return self.unit_id is not None and self._reports(req, ("accepted",), CLOSED_LEASE_REASONS)

    def reports_refusal_of(self, req: ActionRequestRecord) -> bool:
        """Whether the host refused ``req`` for this unit, or as a whole if no unit is given.

        T0 settles a command on its first refusal and turns the other units' refusals away.
        """
        return self._reports(req, ("rejected", "cancelled"), SETTLED_REFUSAL_REASONS)

    def contests_refusal_of(self, req: ActionRequestRecord) -> bool:
        """Whether this claim, however T0 ruled on it, may mean that ``req`` did run after all.

        One dated no later than a claim that preceded the submission may just repeat it.
        """
        return (
            self.host_status in ("accepted", "unknown") and self.names_request(req)
            and req.sent_by(self.tick)
            and (req.early_receipt_tick is None or self.tick > req.early_receipt_tick)
        )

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
            "host_status": self.host_status,
            "authority_verdict": self.authority_verdict.value,
            "authority_reason": self.authority_reason,
            "recorded_tick": self.recorded_tick,
            "host_match_id": self.host_match_id,
            "host_action_id": self.host_action_id,
            "request_record_id": self.request_record_id,
            "proposal_id": self.proposal_id,
            "action_id": self.action_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AcceptanceRecord:
        return strict_restore("AcceptanceRecord", data, cls._build)

    @classmethod
    def _build(cls, data: dict[str, Any]) -> AcceptanceRecord:
        require(data["layer"] == "3_host_acceptance", "invalid AcceptanceRecord")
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
            host_status=data["host_status"],
            authority_verdict=AuthorityVerdict(data["authority_verdict"]),
            authority_reason=data["authority_reason"],
            recorded_tick=data["recorded_tick"],
            host_match_id=data["host_match_id"],
            host_action_id=data["host_action_id"],
            request_record_id=data["request_record_id"],
            proposal_id=data["proposal_id"],
            action_id=data["action_id"],
        )


@dataclass(frozen=True, slots=True)
class StateTransitionEvidence:
    """Layer 4: Authentic TaskStateMachine transition and authority journal evidence.

    ``attribution`` states why a ``moment_id`` is present: the transition was applied by that
    moment's decision, or T0 confirmed that moment's exact command. Anything else (timeouts,
    deadlines, receipt faults, control loss) stays ``unattributed``.
    """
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
    attribution: str = ""
    proposal_id: str | None = None
    command_seq: int | None = None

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
        if not self.attribution:
            object.__setattr__(self, "attribution", "decision" if self.moment_id else "unattributed")
        require(self.attribution in VALID_TRANSITION_ATTRIBUTIONS, "invalid transition attribution")
        require((self.moment_id is None) == (self.attribution == "unattributed"),
                "transition moment_id must match its attribution")
        if self.attribution == "confirmed_command":
            require(self.transition_kind == TransitionKind.EXECUTE.value
                    and self.lease_id is not None and self.proposal_id is not None
                    and is_int(self.command_seq) and self.command_seq > 0
                    and self.reason == f"confirmed_seq={self.command_seq}",
                    "confirmed_command requires the exact T0 EXECUTE transition")
        else:
            require(self.proposal_id is None and self.command_seq is None,
                    "only a confirmed_command transition may name a command")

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
            "attribution": self.attribution,
            "proposal_id": self.proposal_id,
            "command_seq": self.command_seq,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateTransitionEvidence:
        return strict_restore("StateTransitionEvidence", data, cls._build)

    @classmethod
    def _build(cls, data: dict[str, Any]) -> StateTransitionEvidence:
        require(data["layer"] == "4_state_transition", "invalid StateTransitionEvidence")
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
            attribution=data["attribution"],
            proposal_id=data["proposal_id"],
            command_seq=data["command_seq"],
        )


# Attributions that say the suggestion never ran, and those that say nothing either way about it.
_NEVER_EXECUTED_ATTRIBUTIONS = frozenset((
    CausalAttributionStatus.NOT_EXECUTED_ON_HOST,
    CausalAttributionStatus.REJECTED_BY_HOST,
    CausalAttributionStatus.BLOCKED_BEFORE_DISPATCH,
))
_INVALIDATED_ATTRIBUTIONS = frozenset((
    CausalAttributionStatus.CONTROL_LOST_OR_INVALIDATED,
    CausalAttributionStatus.CLOCK_FAULT_INVALIDATED,
))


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
    effect_observed: bool = False

    def __post_init__(self) -> None:
        require(isinstance(self.attribution_status, CausalAttributionStatus),
                "invalid attribution_status")
        for flag in (
            "suggested_plan_executed", "unexecuted_proposal",
            "control_contended", "control_lost", "clock_fault",
            "payment_occurred", "is_formal_q_label", "not_full_match_outcome",
            "live_verified", "effect_observed",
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
        executed = self.attribution_status == CausalAttributionStatus.EXECUTED_AND_OBSERVED
        require(self.suggested_plan_executed == executed,
                "suggested_plan_executed must agree with EXECUTED_AND_OBSERVED")
        if executed:
            require(self.effect_observed, "EXECUTED_AND_OBSERVED requires an observed effect")
        if self.attribution_status in _NEVER_EXECUTED_ATTRIBUTIONS:
            require(self.unexecuted_proposal, f"{self.attribution_status.value} requires unexecuted_proposal")
        if self.unexecuted_proposal:
            require(self.attribution_status in _NEVER_EXECUTED_ATTRIBUTIONS | _INVALIDATED_ATTRIBUTIONS,
                    f"unexecuted_proposal contradicts {self.attribution_status.value}")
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
            "effect_observed": self.effect_observed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CausalBoundary:
        return strict_restore("CausalBoundary", data, cls._build)

    @classmethod
    def _build(cls, data: dict[str, Any]) -> CausalBoundary:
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
            effect_observed=data["effect_observed"],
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
        return strict_restore("ObservedEffectRecord", data, cls._build)

    @classmethod
    def _build(cls, data: dict[str, Any]) -> ObservedEffectRecord:
        require(data["layer"] == "5_observed_effect", "invalid ObservedEffectRecord")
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


class ExecutionVerdict(str, Enum):
    """What the evidence proves about one decision moment's own request.

    ``REJECTED`` and ``CANCELLED`` describe the command as a whole: it was refused and did not run in
    full. Whether no unit ran it is a separate question, see ``ExecutionProof.never_executed``.
    """
    PROVEN = "proven"
    NO_NEW_ORDER = "no_new_order"
    STATE_ONLY = "state_only"
    BLOCKED = "blocked"
    NOT_SUBMITTED = "not_submitted"
    PENDING = "pending"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"
    UNPROVEN = "unproven"


# Verdicts under which nothing ran, provided that the fate of every unit is known.
_UNEXECUTED_VERDICTS = frozenset((
    ExecutionVerdict.BLOCKED,
    ExecutionVerdict.NOT_SUBMITTED,
    ExecutionVerdict.REJECTED,
    ExecutionVerdict.CANCELLED,
))

_VERDICT_ATTRIBUTION = {
    ExecutionVerdict.NO_NEW_ORDER: CausalAttributionStatus.CONTINUE_NO_NEW_ORDER_OBSERVED,
    ExecutionVerdict.STATE_ONLY: CausalAttributionStatus.NO_HOST_ACTION_REQUIRED,
    ExecutionVerdict.BLOCKED: CausalAttributionStatus.BLOCKED_BEFORE_DISPATCH,
    ExecutionVerdict.NOT_SUBMITTED: CausalAttributionStatus.NOT_EXECUTED_ON_HOST,
    ExecutionVerdict.CANCELLED: CausalAttributionStatus.NOT_EXECUTED_ON_HOST,
    ExecutionVerdict.REJECTED: CausalAttributionStatus.REJECTED_BY_HOST,
    ExecutionVerdict.PENDING: CausalAttributionStatus.PENDING_HOST_OUTCOME,
    ExecutionVerdict.UNKNOWN: CausalAttributionStatus.UNKNOWN_HOST_OUTCOME,
    ExecutionVerdict.UNPROVEN: CausalAttributionStatus.UNKNOWN_HOST_OUTCOME,
}


@dataclass(frozen=True, slots=True)
class ExecutionProof:
    """Layer 2-4 chain for one moment. Says nothing about the Layer 5 battlefield effect."""
    moment_id: str
    verdict: ExecutionVerdict
    reason: str
    request_record_id: str | None = None
    acceptance_record_ids: tuple[str, ...] = ()
    transition_record_ids: tuple[str, ...] = ()
    # Units of a refused command that no uncontested refusal covers: they may have run it.
    undetermined_units: tuple[int, ...] = ()

    @property
    def proven(self) -> bool:
        return self.verdict == ExecutionVerdict.PROVEN

    @property
    def never_executed(self) -> bool:
        """Whether credible evidence says so for every unit; not being proven is not enough."""
        return self.verdict in _UNEXECUTED_VERDICTS and not self.undetermined_units


def request_effect_visible(
    request: ActionRequestRecord,
    observation: SeatObservation,
) -> bool:
    """Whether this seat can see the request in force on every unit it covers.

    An order counts only as the exact requested order, seen after the request was submitted.
    Production queues expose no per-order identity, so they never count.
    """
    if observation.match_id != request.match_id or observation.seat != request.seat:
        return False
    if request.submitted_tick is None or observation.tick <= request.submitted_tick:
        return False
    for order in request.orders:
        unit = observation.own_unit(order.unit_id)
        if unit is None or unit.is_producer or unit.observed_order_spec() != order:
            return False
    return bool(request.orders)


def units_visibly_holding(unit_ids: Sequence[int], observation: SeatObservation) -> bool:
    units = [observation.own_unit(uid) for uid in unit_ids]
    return bool(units) and all(
        u is not None and not u.is_producer and u.order_verb in ("guard", "idle") for u in units
    )


def attribute_execution(
    proof: ExecutionProof,
    *,
    effect_observed: bool,
    clock_fault: bool = False,
    control_lost: bool = False,
) -> tuple[CausalAttributionStatus, bool, bool]:
    """Map a proof to ``(status, suggested_plan_executed, unexecuted_proposal)``."""
    unexecuted = proof.never_executed
    if clock_fault:
        return CausalAttributionStatus.CLOCK_FAULT_INVALIDATED, False, unexecuted
    if control_lost:
        return CausalAttributionStatus.CONTROL_LOST_OR_INVALIDATED, False, unexecuted
    if proof.proven:
        if effect_observed:
            return CausalAttributionStatus.EXECUTED_AND_OBSERVED, True, False
        return CausalAttributionStatus.ACCEPTED_EFFECT_UNOBSERVED, False, False
    if proof.verdict in _UNEXECUTED_VERDICTS and not unexecuted:
        return CausalAttributionStatus.UNKNOWN_HOST_OUTCOME, False, False
    return _VERDICT_ATTRIBUTION[proof.verdict], False, unexecuted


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
        self.withdraw_unsupported_effects()

    def add_action_request(self, record: ActionRequestRecord) -> ActionRequestRecord:
        """Store a request together with what claims logged before it existed say about it."""
        require(isinstance(record, ActionRequestRecord), "expected ActionRequestRecord")
        record = self._learn(record, (), self._acceptances)
        self._append_bounded(self._action_requests, record)
        self.withdraw_unsupported_effects()
        return record

    @staticmethod
    def _learn(
        req: ActionRequestRecord,
        held: Sequence[AcceptanceRecord],
        claims: Sequence[AcceptanceRecord],
    ) -> ActionRequestRecord:
        """``req`` after ``claims``, logged behind the ``held`` ones."""
        for i, claim in enumerate(claims):
            if claim.request_record_id == req.record_id and claim.status == "not_submitted":
                req = replace(req, declared_unsent=True)
            if claim.conflicts_with(req):
                ids = sorted({*req.conflicting_ids, claim.receipt_id})[:MAX_CONFLICTING_IDS]
                req = replace(req, receipts_conflict=True, conflicting_ids=tuple(ids))
            if not claim.names_request(req):
                continue
            req = req.with_claim_date(claim.tick, seen=claim.recorded_tick, source=claim.record_id)
            if claim.contests_refusal_of(req):
                req = req.with_contested(req.units_meant_by(claim))
            if (
                claim.request_record_id == req.record_id and claim.reason in HOST_CLOSURE_REASONS
                and req.request_kind in DIRECTIVE_REQUEST_KINDS and req.host_closure is None
            ):
                req = replace(req, host_closure=claim.reason)
            if claim.unit_id in req.accepted_units or not claim.reports_acceptance_of(req):
                continue
            # The host may contradict itself about one unit; T0 settled that by the first outcome.
            if claim.authority_verdict == AuthorityVerdict.VERIFIED or (
                req.answerable_at(claim.tick) and not any(
                    a.request_record_id == req.record_id and a.status in ("rejected", "cancelled")
                    and a.unit_id in (None, claim.unit_id)
                    for a in (*held, *claims[:i])
                )
            ):
                req = replace(req, accepted_units=tuple(sorted((*req.accepted_units, claim.unit_id))))
        return req

    def find_requests(
        self,
        *,
        match_id: str,
        match_generation: int,
        proposal_id: str | None = None,
        lease_id: int | None = None,
        lease_grant_seq: int | None = None,
        command_seq: int | None = None,
        request_kinds: Sequence[str] = ("order_proposal",),
    ) -> tuple[ActionRequestRecord, ...]:
        """Requests matching every given identity. T0 ids restart per match, so match is required."""
        return tuple(
            r for r in self._action_requests
            if r.match_id == match_id
            and r.match_generation == match_generation
            and r.request_kind in request_kinds
            and (proposal_id is None or r.proposal_id == proposal_id)
            and (lease_id is None or r.lease_id == lease_id)
            and (lease_grant_seq is None or r.lease_grant_seq == lease_grant_seq)
            and (command_seq is None or r.command_seq == command_seq)
        )

    def mark_request_submitted(
        self,
        record_id: str,
        *,
        submitted_tick: int,
        execution_stage: str = "submitted_to_offline_surrogate",
    ) -> ActionRequestRecord:
        """Record that an external adapter really dispatched this request.

        Marking it again keeps the first submission tick, so neither an earlier nor a later mark
        can change which receipts came after the submission.
        """
        for idx in range(len(self._action_requests) - 1, -1, -1):
            rec = self._action_requests[idx]
            if rec.record_id == record_id:
                require(not rec.declared_unsent, "request already recorded as not submitted")
                updated = rec.with_submission(
                    submitted_tick=submitted_tick if rec.submitted_tick is None else rec.submitted_tick,
                    execution_stage=execution_stage,
                )
                self._action_requests[idx] = updated
                self.withdraw_unsupported_effects()
                return updated
        raise ValueError(f"unknown request record: {record_id!r}")

    def void_receipt_ids(self, *, match_id: str, match_generation: int) -> dict[str, str]:
        """Receipt ids of one match that can support no proof, with the reason for each.

        An id names one host outcome across the whole seat, so differing content voids it for every
        squad and lease that used it. An id first ruled unproven (for instance because the command
        had not been sent) stays unusable when the same receipt is delivered again.
        """
        contents: dict[str, tuple[Any, ...]] = {}
        void: dict[str, str] = {}
        for a in self._acceptances:
            if (
                a.receipt_id is None or a.match_id != match_id or a.host_match_id != match_id
                or a.match_generation != match_generation or a.provenance not in RECEIPT_PROVENANCES
            ):
                continue
            content = (a.tick, a.lease_id, a.lease_grant_seq, a.command_seq, a.host_status,
                       a.unit_id, a.order_verb, a.reason, a.host_action_id)
            if (
                a.authority_verdict == AuthorityVerdict.CONFLICTING
                or contents.setdefault(a.receipt_id, content) != content
            ):
                void[a.receipt_id] = "conflicting_receipts"
            elif a.authority_verdict == AuthorityVerdict.UNPROVEN:
                void.setdefault(a.receipt_id, "receipt_ruled_unproven")
        return void

    def prove_execution(self, moment_id: str) -> ExecutionProof:
        """Decide what Layers 2-4 prove about the request made at ``moment_id``.

        ``PROVEN`` needs one submitted request, a verified receipt for exactly that command on
        every unit it covers, and T0's own matching transition, in that order. No receipt may
        carry a void id or leave its order to the submission ambiguous. Missing links are reported
        as pending, unknown or unproven, never as success.
        """
        reqs = [r for r in self._action_requests if r.moment_id == moment_id]

        def _proof(verdict: ExecutionVerdict, reason: str, accs=(), trns=(), open_units=()) -> ExecutionProof:
            return ExecutionProof(
                moment_id=moment_id,
                verdict=verdict,
                reason=reason,
                request_record_id=reqs[0].record_id if len(reqs) == 1 else None,
                acceptance_record_ids=tuple(a.record_id for a in accs),
                transition_record_ids=tuple(t.record_id for t in trns),
                undetermined_units=tuple(sorted(open_units)),
            )

        if len(reqs) != 1:
            return _proof(ExecutionVerdict.UNPROVEN, "missing_request" if not reqs else "ambiguous_request")
        req = reqs[0]
        if req.request_kind == "no_order_continue":
            return _proof(ExecutionVerdict.NO_NEW_ORDER, "continue_issues_no_order")
        if req.request_kind == "blocked_no_request":
            return _proof(ExecutionVerdict.BLOCKED, req.reason or "blocked")
        if req.lease_id is None or req.lease_grant_seq is None:
            return _proof(ExecutionVerdict.STATE_ONLY, "no_lease_to_withdraw")
        if not req.submitted_to_host:
            return _proof(ExecutionVerdict.NOT_SUBMITTED, "request_not_submitted")

        def _same_epoch(rec: Any) -> bool:
            return rec.match_id == req.match_id and rec.match_generation == req.match_generation

        claims = [
            a for a in self._acceptances
            if _same_epoch(a) and a.lease_id == req.lease_id and a.lease_grant_seq == req.lease_grant_seq
        ]
        void = self.void_receipt_ids(match_id=req.match_id, match_generation=req.match_generation)
        bound = [a for a in claims if a.request_record_id == req.record_id]
        if req.request_kind == "order_proposal" and not req.receipts_conflict:
            # Settled whatever T0 made of each claim: a doubtful one is neither needed nor in the way.
            refusals = [
                a for a in claims
                if a.reports_refusal_of(req) and a.receipt_id not in void and req.answerable_at(a.tick)
            ]
            refused = set().union(*(req.units_meant_by(a) for a in refusals)) - set(req.contested_units)
            open_units = {o.unit_id for o in req.orders} - refused
            if not open_units:
                told = next((a for a in refusals if a.host_status == "rejected"), refusals[0])
                return _proof(ExecutionVerdict(told.host_status), told.reason or told.host_status, refusals)
        voided = sorted(void[a.receipt_id] for a in bound if a.receipt_id in void)
        if voided:
            return _proof(ExecutionVerdict.UNPROVEN, voided[0], bound)
        # The early claim may surface only after T0 admitted a receipt that it makes doubtful.
        if not all(req.answerable_at(a.tick) for a in bound):
            return _proof(ExecutionVerdict.UNPROVEN, "receipt_order_ambiguous", bound)
        trns = sorted(
            (t for t in self._transitions if _same_epoch(t) and t.lease_id == req.lease_id),
            key=lambda t: t.transition_seq,
        )
        if req.request_kind == "order_proposal":
            if req.receipts_conflict:
                return _proof(ExecutionVerdict.UNPROVEN, "conflicting_receipts", bound)
            return self._prove_command(req, bound, open_units, trns, _proof)
        return self._prove_withdrawal(req, claims, trns, _proof)

    @staticmethod
    def _prove_command(req, bound, open_units, trns, _proof) -> ExecutionProof:
        """A sent command that some unit, ``open_units``, has not credibly refused."""
        for status, verdict in (
            ("unknown", ExecutionVerdict.UNKNOWN),
            ("rejected", ExecutionVerdict.REJECTED),
            ("cancelled", ExecutionVerdict.CANCELLED),
        ):
            hits = [a for a in bound if a.status == status]
            if hits:
                if req.accepted_units:
                    return _proof(ExecutionVerdict.UNPROVEN, f"partial_batch_{status}", bound)
                return _proof(verdict, hits[0].reason or status, hits, (),
                              open_units if verdict in _UNEXECUTED_VERDICTS else ())

        accepted = [a for a in bound if a.status == "accepted"]
        executes = [
            t for t in trns
            if t.attribution == "confirmed_command" and t.proposal_id == req.proposal_id
            and t.command_seq == req.command_seq and t.task_id == req.task_id
            and t.moment_id == req.moment_id
        ]
        # Only T0 transitions up to the next command on this lease can speak about this one.
        start = executes[0].transition_seq if executes else 0
        tail = []
        for t in trns:
            if t.transition_seq <= start or t.tick < req.tick:
                continue
            if t.transition_kind == TransitionKind.ADJUST.value and t.moment_id != req.moment_id:
                break
            tail.append(t)
        lost = [
            t for t in tail
            if (t.transition_kind == TransitionKind.OUT_OF_CONTROL.value
                and (not executes or t.reason.startswith("receipt_unknown")))
            or (not executes and t.transition_kind in (
                TransitionKind.LEASE_HOLD_UNKNOWN.value, TransitionKind.INVALIDATE.value))
        ]
        if lost:
            return _proof(ExecutionVerdict.UNKNOWN, lost[0].reason, accepted, (*executes, *lost))
        units = {o.unit_id for o in req.orders}
        if {a.unit_id for a in accepted} != units:
            return _proof(ExecutionVerdict.PENDING,
                          "partial_batch_pending" if req.accepted_units else "awaiting_host_receipt", accepted)
        if len(accepted) != len(units) or len(executes) != 1:
            return _proof(ExecutionVerdict.UNPROVEN, "no_unique_execute_transition", accepted, executes)
        if executes[0].tick < max(a.recorded_tick for a in accepted):
            return _proof(ExecutionVerdict.UNPROVEN, "transition_before_receipt", accepted, executes)
        return _proof(ExecutionVerdict.PROVEN, "verified_receipts_and_execute_transition", accepted, executes)

    @staticmethod
    def _prove_withdrawal(req, claims, trns, _proof) -> ExecutionProof:
        if req.receipts_conflict:
            return _proof(ExecutionVerdict.UNPROVEN, "conflicting_receipts")
        decided = [
            t for t in trns
            if t.attribution == "decision" and t.moment_id == req.moment_id
            and t.transition_kind == TransitionKind.LEASE_REVOKE.value
        ]
        if len(decided) != 1:
            return _proof(ExecutionVerdict.UNPROVEN, "no_unique_revoke_transition", (), decided)
        later = [t for t in trns if t.transition_seq > decided[0].transition_seq]
        lost = [t for t in later if t.transition_kind == TransitionKind.LEASE_HOLD_UNKNOWN.value]
        if lost:
            return _proof(ExecutionVerdict.UNKNOWN, lost[0].reason, (), lost)
        bound = [a for a in claims if a.request_record_id == req.record_id]
        if req.host_closure is not None:
            return _proof(ExecutionVerdict.UNPROVEN, f"host_closed_lease:{req.host_closure}",
                          [a for a in bound if a.reason in HOST_CLOSURE_REASONS])
        released = [a for a in bound if a.status == "released"]
        settled = [t for t in later if t.transition_kind == TransitionKind.LEASE_RELEASE.value]
        if not released and not settled:
            return _proof(ExecutionVerdict.PENDING, "awaiting_host_release", bound, decided)
        if len(released) != 1 or len(settled) != 1:
            return _proof(ExecutionVerdict.UNPROVEN, "no_unique_release_transition", bound, settled)
        return _proof(ExecutionVerdict.PROVEN, "verified_release_and_transition",
                      released, (decided[0], settled[0]))

    def add_acceptance(self, record: AcceptanceRecord) -> None:
        self.add_acceptances((record,))

    def add_acceptances(self, records: Sequence[AcceptanceRecord]) -> None:
        """Log one batch as a whole: every request learns from all of it before anything is evicted."""
        for record in records:
            require(isinstance(record, AcceptanceRecord), "expected AcceptanceRecord")
        if not records:
            return
        held = tuple(self._acceptances)
        self._acceptances.extend(records)
        clashing = self._clashing_claims()
        answered = {a.request_record_id for a in clashing}
        for idx, req in enumerate(self._action_requests):
            req = self._learn(req, held, records)
            if req.record_id in answered and not req.receipts_conflict:
                req = replace(req, receipts_conflict=True)
            for a in clashing:
                if a.reports_refusal_of(req) and req.answerable_at(a.tick):
                    req = req.with_contested(req.units_meant_by(a))
            self._action_requests[idx] = req
        del self._acceptances[:-self._max_entries]
        self.withdraw_unsupported_effects()

    def _clashing_claims(self) -> tuple[AcceptanceRecord, ...]:
        """Held claims whose receipt id the host also used for something else."""
        void: dict[tuple[str, int], dict[str, str]] = {}
        out: list[AcceptanceRecord] = []
        for a in self._acceptances:
            if a.receipt_id is None:
                continue
            epoch = (a.match_id, a.match_generation)
            if epoch not in void:
                void[epoch] = self.void_receipt_ids(match_id=epoch[0], match_generation=epoch[1])
            if void[epoch].get(a.receipt_id) == "conflicting_receipts":
                out.append(a)
        return tuple(out)

    def add_transition(self, record: StateTransitionEvidence) -> None:
        require(isinstance(record, StateTransitionEvidence), "expected StateTransitionEvidence")
        self._append_bounded(self._transitions, record)
        self.withdraw_unsupported_effects()

    def add_effect(self, record: ObservedEffectRecord) -> None:
        require(isinstance(record, ObservedEffectRecord), "expected ObservedEffectRecord")
        self._require_supported(record)
        self._append_bounded(self._effects, record)

    def attribute_effect(
        self,
        moment_id: str,
        *,
        effect_observed: bool,
        clock_fault: bool = False,
        control_lost: bool = False,
    ) -> tuple[CausalAttributionStatus, bool, bool]:
        """What the evidence held now says about the suggestion made at ``moment_id``.

        Every Layer 5 attribution, new, re-checked or restored, has to agree with this. The result
        has the form of ``attribute_execution``.
        """
        suggested = [s for s in self._suggestions if s.moment_id == moment_id]
        proof = self.prove_execution(moment_id)
        if not suggested:
            # Without Layer 1 nobody can tell whether the request was the suggestion or a fallback.
            proof = ExecutionProof(moment_id, ExecutionVerdict.UNPROVEN, "missing_suggestion")
        elif not (clock_fault or control_lost) and any(s.fallback_triggered for s in suggested):
            # The scorer's own choice was refused; what ran is the base fallback, not a suggestion.
            return CausalAttributionStatus.BLOCKED_BEFORE_DISPATCH, False, True
        return attribute_execution(
            proof, effect_observed=effect_observed, clock_fault=clock_fault, control_lost=control_lost,
        )

    def _supported_attribution(self, e: ObservedEffectRecord) -> tuple[CausalAttributionStatus, bool, bool]:
        cb = e.causal_boundary
        return self.attribute_effect(
            e.moment_id, effect_observed=cb.effect_observed,
            clock_fault=cb.clock_fault, control_lost=cb.control_lost,
        )

    def _require_supported(self, e: ObservedEffectRecord) -> None:
        """Refuse an effect that says "executed" or "never executed" without proof of it."""
        cb = e.causal_boundary
        if cb.suggested_plan_executed or cb.unexecuted_proposal:
            _, executed, unexecuted = self._supported_attribution(e)
            require(executed or not cb.suggested_plan_executed,
                    "effect claims execution without a verified receipt and transition")
            require(unexecuted or not cb.unexecuted_proposal,
                    "effect claims non-execution without evidence for every unit")

    def withdraw_unsupported_effects(self) -> tuple[ObservedEffectRecord, ...]:
        """Bring the attribution of recorded effects in line with the evidence held now.

        Runs after every change to Layers 1-4 and treats both directions alike: "executed" and
        "never executed" each fall as soon as their proof is refuted or no longer complete. A
        proof that completes later is taken over too, except that an effect seen before the
        execution was proven is never credited to it. Observed facts stay as recorded.
        """
        changed: list[ObservedEffectRecord] = []
        for idx, e in enumerate(self._effects):
            cb = e.causal_boundary
            status, executed, unexecuted = self._supported_attribution(e)
            if executed and not cb.suggested_plan_executed:
                status, executed = CausalAttributionStatus.ACCEPTED_EFFECT_UNOBSERVED, False
            if (status, executed, unexecuted) == (
                cb.attribution_status, cb.suggested_plan_executed, cb.unexecuted_proposal
            ):
                continue
            self._effects[idx] = replace(e, causal_boundary=replace(
                cb, attribution_status=status,
                suggested_plan_executed=executed, unexecuted_proposal=unexecuted,
            ))
            changed.append(self._effects[idx])
        return tuple(changed)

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
        require(len(moment_by_id) == len(self._moments), "duplicate moment_id in ledger")
        for name, stream in (
            ("suggestion", self._suggestions), ("action_request", self._action_requests),
            ("acceptance", self._acceptances), ("state_transition", self._transitions),
            ("observed_effect", self._effects),
        ):
            require(len({r.record_id for r in stream}) == len(stream), f"duplicate {name} record_id")
            if len(self._moments) < self._max_entries:
                # Nothing has been evicted, so every reference must resolve.
                require(all(r.moment_id is None or r.moment_id in moment_by_id for r in stream),
                        f"{name} references an unknown moment_id")
        self._verify_receipt_bindings()
        self._verify_receipt_order()
        for m in self._moments:
            m.verify_identity()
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
                    and s.squad_id == m.squad.squad_id
                    and s.tick == m.tick
                    and s.task_id == m.intent.task_id
                    and s.goal_id == m.intent.goal_id
                    and s.legal_candidate_ids == m.legal_candidate_ids(),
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
            self._require_supported(e)
            m = moment_by_id.get(e.moment_id)
            if m is not None:
                require(
                    e.match_id == m.match_id
                    and e.match_generation == m.match_generation
                    and e.seat == m.seat
                    and e.squad_id == m.squad.squad_id,
                    "observed_effect identity mismatch against moment",
                )

    def _verify_receipt_bindings(self) -> None:
        """Cross-check every bound receipt and confirmed command against its Layer 2 request."""
        req_by_id = {r.record_id: r for r in self._action_requests}
        complete = len(self._action_requests) < self._max_entries
        seen: set[tuple[Any, ...]] = set()
        for a in self._acceptances:
            if a.request_record_id is None:
                continue
            r = req_by_id.get(a.request_record_id)
            if r is None:
                require(not complete, "acceptance references an unknown request")
                continue
            require(
                a.match_id == r.match_id and a.match_generation == r.match_generation
                and a.seat == r.seat and a.task_id == r.task_id and a.squad_id == r.squad_id
                and a.moment_id == r.moment_id and a.lease_id == r.lease_id
                and a.lease_grant_seq == r.lease_grant_seq and a.tick >= r.tick,
                "acceptance identity mismatch against its request",
            )
            if a.status == "not_submitted":
                require(not r.submitted_to_host, "submitted request also recorded as not submitted")
            else:
                require(r.sent_by(a.tick), "acceptance precedes the submission of its request")
            if a.status in COMMAND_STATUSES:
                verbs = {o.unit_id: o.verb for o in r.orders}
                require(
                    a.proposal_id == r.proposal_id and a.action_id == r.action_id
                    and a.command_seq == r.command_seq
                    and (a.unit_id is None or a.unit_id in verbs)
                    and (not a.order_verb or a.order_verb in (
                        (verbs[a.unit_id],) if a.unit_id is not None else tuple(verbs.values()))),
                    "acceptance command mismatch against its request",
                )
                if a.status == "accepted":
                    key = (r.record_id, a.unit_id)
                    require(key not in seen, "duplicate verified acceptance for one unit command")
                    seen.add(key)
        for t in self._transitions:
            if t.attribution != "confirmed_command":
                continue
            hits = [
                r for r in self.find_requests(
                    match_id=t.match_id, match_generation=t.match_generation, proposal_id=t.proposal_id,
                )
                if r.moment_id == t.moment_id and r.task_id == t.task_id
                and r.lease_id == t.lease_id and r.command_seq == t.command_seq
                and r.sent_by(t.tick)
            ]
            require(len(hits) == 1 or (not hits and not complete),
                    "confirmed transition mismatches its request")

    def _verify_receipt_order(self) -> None:
        """Cross-check every fact kept on a request against the Layer 3 claims still held."""
        position = {a.record_id: i for i, a in enumerate(self._acceptances)}
        complete = len(self._acceptances) < self._max_entries
        clashing = self._clashing_claims()
        answered = {a.request_record_id for a in clashing}
        by_lease: dict[tuple[Any, ...], list[tuple[int, AcceptanceRecord]]] = {}
        for i, a in enumerate(self._acceptances):
            by_lease.setdefault((a.lease_id, a.lease_grant_seq), []).append((i, a))
        for r in self._action_requests:
            known, source = r.early_receipt_tick, position.get(r.early_receipt_record_id)
            if known is not None:
                require(source is not None or not complete, "early receipt references an unknown record")
                if source is not None:
                    claim = self._acceptances[source]
                    require(claim.names_request(r) and claim.tick == known,
                            "early receipt mismatches its record")
            claims = by_lease.get((r.lease_id, r.lease_grant_seq), ())
            for i, a in claims:
                if not a.names_request(r):
                    continue
                if a.authority_reason in EARLY_RECEIPT_REASONS or r.submitted_tick is None or (
                    a.tick < r.submitted_tick
                ):
                    require(known is not None and a.tick <= known,
                            "request does not carry the early receipt recorded for it")
                elif known is None or a.tick > known:
                    require(r.with_claim_date(a.tick, seen=a.recorded_tick, source=a.record_id) == r,
                            "request does not carry the false date recorded for it")
                if a.authority_reason == "receipt_order_ambiguous":
                    require(known is not None, "ambiguous receipt without an early one")
                if a.request_record_id == r.record_id and known is not None and (source is None or i > source):
                    require(r.answerable_at(a.tick), "receipt bound although its order is ambiguous")
            # What is held must be kept on the request; with nothing evicted, nothing else may be.
            bound = [a for _, a in claims if a.request_record_id == r.record_id]
            conflicting = {a.receipt_id for _, a in claims if a.conflicts_with(r)}
            conflict = r.record_id in answered or bool(conflicting)
            accepted = {a.unit_id for a in bound if a.status == "accepted"}
            closures = {a.reason for a in bound if a.reason in HOST_CLOSURE_REASONS
                        and r.request_kind in DIRECTIVE_REQUEST_KINDS}
            unsent = any(a.status == "not_submitted" for a in bound)
            void_refusals = [a for a in clashing if a.reports_refusal_of(r)]
            contested = set().union(
                *(r.units_meant_by(a) for a in void_refusals if r.answerable_at(a.tick)),
                *(r.units_meant_by(a) for _, a in claims if a.contests_refusal_of(r)),
            )
            require(
                conflict <= r.receipts_conflict and all(r.bars_receipt_id(i) for i in conflicting)
                and accepted <= set(r.accepted_units) and contested <= set(r.contested_units)
                and (not closures or r.host_closure is not None) and unsent <= r.declared_unsent,
                "request does not carry a fact recorded for it",
            )
            if complete:
                ahead = {a.tick for _, a in claims if a.names_request(r) and a.tick > a.recorded_tick}
                reported = {a.unit_id for _, a in claims if a.reports_acceptance_of(r)}
                # Some of these stopped counting when an earlier claim surfaced; the doubt stays.
                doubted = set().union(*(
                    r.units_meant_by(a) for a in (*void_refusals, *(
                        a for _, a in claims
                        if a.names_request(r) and a.host_status in ("accepted", "unknown")))))
                require(
                    conflict == r.receipts_conflict and set(r.conflicting_ids) <= conflicting
                    and set(r.accepted_units) <= reported
                    and set(r.contested_units) <= doubted
                    and (r.host_closure is None or r.host_closure in closures)
                    and unsent == r.declared_unsent and set(r.false_dates) <= ahead
                    and (r.false_dates_from is None or r.false_dates_from in ahead),
                    "request carries a fact that no record supports",
                )

    def to_dict(self) -> dict[str, Any]:
        for m in self._moments:
            m.verify_identity()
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
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        allow_trained_weights: bool = False,
    ) -> TaskEvidenceLedger:
        require(isinstance(data, dict) and data.get("schema") == EVIDENCE_SCHEMA_VERSION,
                "unsupported TaskEvidenceLedger schema")
        ledger = strict_restore("TaskEvidenceLedger", data, cls._build)
        ledger.verify_layer_separation(allow_trained_weights=allow_trained_weights)
        return ledger

    @classmethod
    def _build(cls, data: dict[str, Any]) -> TaskEvidenceLedger:
        ledger = cls(max_entries_per_stream=data["max_entries"])
        raw_seq = data["seq"]
        require(isinstance(raw_seq, dict) and set(raw_seq) == set(ledger._seq), "invalid ledger seq")
        for k, v in raw_seq.items():
            require(is_int(v) and v >= 0, f"invalid ledger seq[{k}]")
            ledger._seq[k] = v
        for key, build, add in (
            ("moments", TaskDecisionMoment.from_dict, ledger.add_moment),
            ("suggestions", SuggestionRecord.from_dict, ledger.add_suggestion),
            # Stored as saved: re-deriving early receipts here would hide a snapshot that lost them.
            ("action_requests", ActionRequestRecord.from_dict, ledger._action_requests.append),
            ("acceptances", AcceptanceRecord.from_dict, ledger._acceptances.append),
            ("state_transitions", StateTransitionEvidence.from_dict, ledger.add_transition),
            ("observed_effects", ObservedEffectRecord.from_dict, ledger._effects.append),
        ):
            require(isinstance(data[key], list) and len(data[key]) <= ledger.max_entries,
                    f"ledger {key} is not a bounded list")
            for item in data[key]:
                add(build(item))
        return ledger
