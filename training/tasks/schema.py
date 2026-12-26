"""Independent training-side task decision schemas and bounded seat-visible feature specs.

Pure Python standard library ONLY (reuses public types from ``tools.task_model`` and
``tools.task_host_adapter``; ZERO dependency on ``sim``, ``tools.command_control``,
``training.loop``, ``numpy``, or ``torch``).

Strict T5 preparation boundaries:
- Explicit standalone schema versions separate from frozen ``training/loop`` v4/v3/v1 schemas.
- Seat-visible inputs ONLY: ``uses_referee_state`` is strictly forced to ``False``; no raw
  unit, contact, seat, or match IDs ever enter numeric feature vectors.
- Explicitly declares ``USES_TRAINED_WEIGHTS = False``, ``LIVE_HOST_VERIFIED = False``,
  and ``FORMAL_TACTICAL_Q_LABELS = False``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
from typing import Any, Callable, Sequence, TypeVar

from tools.task_host_adapter import ObservationSource
from tools.task_model import (
    DecisionKind,
    InterruptCause,
    LeaseKind,
    PlanCandidate,
    TaskState,
    UnitOrderSpec,
    canonical_digest,
    canonical_encode,
)

PACKAGE_SCHEMA_VERSION = "aoe2.training.tasks.v1"
MOMENT_SCHEMA_VERSION = "aoe2.training.tasks.moment.v2"
EVIDENCE_SCHEMA_VERSION = "aoe2.training.tasks.evidence.v3"
CONTROLLER_SCHEMA_VERSION = "aoe2.training.tasks.controller.v3"
SURROGATE_SCHEMA_VERSION = "aoe2.training.tasks.surrogate.v2"

USES_TRAINED_WEIGHTS = False
LIVE_HOST_VERIFIED = False
FORMAL_TACTICAL_Q_LABELS = False


def is_int(value: Any) -> bool:
    return type(value) is int


def is_finite_number(value: Any) -> bool:
    if type(value) is not int and type(value) is not float:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        # An int too large for a float cannot be a usable score or feature.
        return False


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


_T = TypeVar("_T")


def strict_restore(label: str, data: Any, build: Callable[[dict[str, Any]], _T]) -> _T:
    """Rebuild a record and require its canonical form to equal the input field for field.

    Missing, extra, or silently coerced fields (``1`` for ``true``, ``"2"`` for ``2``) are
    rejected with ``ValueError`` rather than repaired.
    """
    require(isinstance(data, dict), f"{label} must be dict")
    try:
        restored = build(data)
        same = canonical_encode(restored.to_dict()) == canonical_encode(data)  # type: ignore[attr-defined]
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f"malformed {label}: {type(exc).__name__}: {exc}") from exc
    require(same, f"{label} restore mismatch: missing, unknown, or non-canonical fields")
    return restored


def strict_json_loads(raw: str) -> Any:
    """Parse JSON, rejecting duplicate object keys and non-finite constants."""
    def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            require(key not in out, f"duplicate JSON key: {key!r}")
            out[key] = value
        return out

    def _constant(name: str) -> Any:
        raise ValueError(f"non-finite JSON constant: {name}")

    require(isinstance(raw, str), "expected JSON string")
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)


def clamp01(value: float) -> float:
    require(is_finite_number(value), "non-finite feature value")
    return round(max(0.0, min(1.0, float(value))), 6)


def norm_pos(value: float, scale: float) -> float:
    require(is_finite_number(value) and is_finite_number(scale) and scale > 0.0,
            "invalid norm_pos inputs")
    v = max(0.0, float(value))
    return round(v / (float(scale) + v), 6)


def norm_signed(value: float, scale: float) -> float:
    require(is_finite_number(value) and is_finite_number(scale) and scale > 0.0,
            "invalid norm_signed inputs")
    v = float(value)
    return round(v / (float(scale) + abs(v)), 6)


class TriggerKind(str, Enum):
    """Distinguishes genuine event-driven re-comparison from routine low-frequency review."""
    EVENT_RECOMPARE = "event_recompare"
    PERIODIC_REVIEW = "periodic_review"
    INITIAL_PROPOSAL = "initial_proposal"


class AcceptanceProvenance(str, Enum):
    """Exact provenance of host acceptance/receipt feedback (never conflated with live proof)."""
    NOT_SUBMITTED_TO_HOST = "not_submitted_to_host"
    SHADOW_UNEXECUTED = "shadow_unexecuted"
    OFFLINE_COMMAND_CONTROL_SURROGATE = "offline_command_control_surrogate"
    REAL_HOST_READBACK = "real_host_readback"
    UNPROVEN_SOURCE = "unproven_source"


class AuthorityVerdict(str, Enum):
    """What the authoritative T0 state machine (or the adapter in front of it) made of a receipt."""
    VERIFIED = "verified"
    REJECTED = "rejected"
    DUPLICATE_IGNORED = "duplicate_ignored"
    CONFLICTING = "conflicting"
    UNPROVEN = "unproven"
    NOT_SUBMITTED = "not_submitted"


class CausalAttributionStatus(str, Enum):
    """Explicit causal boundary between a suggested decision and observed battlefield effects."""
    EXECUTED_AND_OBSERVED = "executed_and_observed"
    ACCEPTED_EFFECT_UNOBSERVED = "accepted_effect_unobserved"
    PENDING_HOST_OUTCOME = "pending_host_outcome"
    NO_HOST_ACTION_REQUIRED = "no_host_action_required"
    CONTINUE_NO_NEW_ORDER_OBSERVED = "continue_no_new_order_observed"
    NOT_EXECUTED_ON_HOST = "not_executed_on_host"
    REJECTED_BY_HOST = "rejected_by_host"
    UNKNOWN_HOST_OUTCOME = "unknown_host_outcome"
    BLOCKED_BEFORE_DISPATCH = "blocked_before_dispatch"
    CONTROL_LOST_OR_INVALIDATED = "control_lost_or_invalidated"
    CLOCK_FAULT_INVALIDATED = "clock_fault_invalidated"


# Canonical ordered candidate slot catalog. Stable slot indices and IDs for future networks.
CANDIDATE_SLOTS: tuple[tuple[str, DecisionKind], ...] = (
    ("yield_to_base", DecisionKind.YIELD_TO_BASE),
    ("continue_current", DecisionKind.CONTINUE),
    ("adjust_engage_primary", DecisionKind.ADJUST),
    ("adjust_detour_north", DecisionKind.ADJUST),
    ("adjust_detour_south", DecisionKind.ADJUST),
    ("adjust_disengage_safe", DecisionKind.ADJUST),
    ("adjust_guard_hold", DecisionKind.ADJUST),
    ("interrupt_pause", DecisionKind.INTERRUPT_PAUSE),
    ("resume_primary_cleared", DecisionKind.RESUME),
    ("resume_detour_north", DecisionKind.RESUME),
    ("resume_detour_south", DecisionKind.RESUME),
    ("complete_task", DecisionKind.COMPLETE),
    ("abandon_task", DecisionKind.ABANDON),
)
CANDIDATE_SLOT_IDS: tuple[str, ...] = tuple(cid for cid, _ in CANDIDATE_SLOTS)
CANDIDATE_SLOT_INDEX: dict[str, int] = {cid: idx for idx, (cid, _) in enumerate(CANDIDATE_SLOTS)}
CANDIDATE_CATALOG_ID: str = canonical_digest([[cid, kind.value] for cid, kind in CANDIDATE_SLOTS])

# Bounded seat-visible observation feature names (NO object/match/seat IDs as numeric inputs).
OBSERVATION_FEATURE_NAMES: tuple[str, ...] = (
    # Squad composition & live order distribution (9)
    "squad_size",
    "squad_hp_ratio",
    "squad_min_hp_ratio",
    "squad_wounded_fraction",
    "squad_is_producer",
    "squad_idle_fraction",
    "squad_attacking_fraction",
    "squad_moving_fraction",
    "squad_guarding_fraction",
    # Goal & target visibility (7)
    "has_target_contact",
    "target_visible",
    "target_in_memory",
    "target_distance",
    "target_hp_ratio",
    "has_target_point",
    "target_point_distance",
    # Seat-visible local threat & hazards (7)
    "visible_enemy_count",
    "visible_enemy_near_count",
    "visible_defense_count",
    "nearest_defense_distance",
    "active_hazard_count",
    "squad_hazard_active",
    "cleared_cause_count",
    # Persistent task intent & authority timers (13)
    "is_executing",
    "is_paused",
    "is_initial_proposal",
    "within_commitment",
    "ticks_to_commitment",
    "ticks_to_deadline",
    "lease_remaining_ticks",
    "progress_metric",
    "ticks_since_progress",
    "is_stalled",
    "resume_count",
    "adjust_count",
    "cause_cleared",
    # Trigger & seat-local event flags (9)
    "is_event_trigger",
    "is_periodic_review",
    "trigger_under_attack",
    "trigger_hazard",
    "trigger_route_blocked",
    "trigger_target_invisible",
    "trigger_stalled",
    "trigger_resume_check",
    "trigger_event_count",
    # Seat-local economy & own task history summary (9)
    "stock_food",
    "stock_wood",
    "stock_gold",
    "stock_stone",
    "pop_ratio",
    "own_history_len",
    "recent_continue_count",
    "recent_adjust_count",
    "recent_pause_count",
)
OBSERVATION_SCHEMA_ID: str = canonical_digest(list(OBSERVATION_FEATURE_NAMES))

# Bounded per-candidate feature names (NO raw object/match/seat IDs).
CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    # Action kind one-hot (7)
    "is_yield_to_base",
    "is_continue",
    "is_adjust",
    "is_interrupt_pause",
    "is_resume",
    "is_complete",
    "is_abandon",
    # Continuity, safety, geometry & authority semantics (15)
    "emits_new_order",
    "preserves_current_plan",
    "preserves_current_route",
    "changes_orders",
    "matches_suspended_plan",
    "matches_suspended_route",
    "route_safe",
    "requires_new_lease",
    "estimated_displacement",
    "moves_away_from_defense",
    "moves_toward_target",
    "order_count",
    "targets_visible_contact",
    "is_defensive_or_detour",
    "is_fallback",
)
CANDIDATE_SCHEMA_ID: str = canonical_digest(list(CANDIDATE_FEATURE_NAMES))


def _check_feature_vector(values: Sequence[float], expected_len: int, label: str) -> tuple[float, ...]:
    raw = tuple(values)
    require(len(raw) == expected_len, f"{label}: expected {expected_len} features, got {len(raw)}")
    for idx, v in enumerate(raw):
        require(is_finite_number(v) and -1.0 <= v <= 1.0,
                f"{label}[{idx}] out of bounded finite range [-1, 1]: {v!r}")
    return tuple(float(v) for v in raw)


@dataclass(frozen=True, slots=True)
class SquadIdentity:
    """Stable seat-scoped squad/group identity linking units, group slots, and generations."""
    match_id: str
    match_generation: int
    seat: int
    squad_id: str
    lease_kind: LeaseKind
    unit_ids: tuple[int, ...]
    unit_generations: dict[int, int] = field(default_factory=dict)
    group_slot: int | None = None
    group_generation: int | None = None

    def __post_init__(self) -> None:
        require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        require(is_int(self.match_generation) and self.match_generation >= 1, "invalid match_generation")
        require(is_int(self.seat) and self.seat >= 0, "invalid seat")
        require(isinstance(self.squad_id, str) and bool(self.squad_id.strip()), "invalid squad_id")
        require(isinstance(self.lease_kind, LeaseKind), "invalid lease_kind")
        uids = tuple(sorted(self.unit_ids))
        require(bool(uids) and all(is_int(u) and u >= 0 for u in uids), "invalid unit_ids")
        require(len(set(uids)) == len(uids), "duplicate unit_ids in SquadIdentity")
        if self.lease_kind == LeaseKind.QUEUE:
            require(len(uids) == 1, "queue squad must cover exactly one producer")
        object.__setattr__(self, "unit_ids", uids)
        gens: dict[int, int] = {}
        for k, v in self.unit_generations.items():
            require(is_int(k) and k in uids and is_int(v) and v >= 1, "invalid unit_generations")
            gens[k] = v
        object.__setattr__(self, "unit_generations", dict(sorted(gens.items())))
        if self.group_slot is not None:
            require(is_int(self.group_slot) and 0 <= self.group_slot <= 19, "invalid group_slot")
        if self.group_generation is not None:
            require(is_int(self.group_generation) and self.group_generation >= 1,
                    "invalid group_generation")

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "squad_id": self.squad_id,
            "lease_kind": self.lease_kind.value,
            "unit_ids": list(self.unit_ids),
            "unit_generations": {str(k): v for k, v in sorted(self.unit_generations.items())},
            "group_slot": self.group_slot,
            "group_generation": self.group_generation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SquadIdentity:
        return strict_restore("SquadIdentity", data, cls._build)

    @classmethod
    def _build(cls, data: dict[str, Any]) -> SquadIdentity:
        raw_gens = data.get("unit_generations", {})
        require(isinstance(raw_gens, dict), "unit_generations must be dict")
        return cls(
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            squad_id=data["squad_id"],
            lease_kind=LeaseKind(data["lease_kind"]),
            unit_ids=tuple(data["unit_ids"]),
            unit_generations={int(k): int(v) for k, v in raw_gens.items()},
            group_slot=data.get("group_slot"),
            group_generation=data.get("group_generation"),
        )


@dataclass(frozen=True, slots=True)
class TaskIntentSummary:
    """Persistent task intent and authority context carried across decision moments."""
    task_id: str | None
    goal_id: str
    goal_kind: str
    task_state: str
    plan_id: str
    plan_signature: str
    route_tag: str
    commitment_until_tick: int
    within_commitment: bool
    deadline_tick: int | None
    progress_metric: float
    last_progress_tick: int
    stalled: bool
    resume_count: int
    adjust_count: int
    interrupt_cause: InterruptCause | None
    cause_cleared: bool
    suspended_plan_signature: str | None
    suspended_action_signature: str | None
    suspended_route_tag: str | None
    active_lease_id: int | None
    active_lease_grant_seq: int | None
    lease_expires_tick: int | None
    own_history_digest: str
    own_history_count: int

    def __post_init__(self) -> None:
        if self.task_id is not None:
            require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        require(isinstance(self.goal_id, str) and bool(self.goal_id.strip()), "invalid goal_id")
        require(isinstance(self.goal_kind, str) and bool(self.goal_kind.strip()), "invalid goal_kind")
        valid_states = {s.value for s in TaskState} | {"unopened"}
        require(self.task_state in valid_states, f"invalid task_state: {self.task_state!r}")
        require(isinstance(self.plan_id, str), "invalid plan_id")
        require(isinstance(self.plan_signature, str), "invalid plan_signature")
        require(isinstance(self.route_tag, str), "invalid route_tag")
        require(is_int(self.commitment_until_tick) and self.commitment_until_tick >= 0,
                "invalid commitment_until_tick")
        require(isinstance(self.within_commitment, bool), "within_commitment must be bool")
        if self.deadline_tick is not None:
            require(is_int(self.deadline_tick) and self.deadline_tick > 0, "invalid deadline_tick")
        require(is_finite_number(self.progress_metric), "invalid progress_metric")
        object.__setattr__(self, "progress_metric", float(self.progress_metric))
        require(is_int(self.last_progress_tick) and self.last_progress_tick >= 0,
                "invalid last_progress_tick")
        require(isinstance(self.stalled, bool), "stalled must be bool")
        require(is_int(self.resume_count) and self.resume_count >= 0, "invalid resume_count")
        require(is_int(self.adjust_count) and self.adjust_count >= 0, "invalid adjust_count")
        if self.interrupt_cause is not None:
            require(isinstance(self.interrupt_cause, InterruptCause), "invalid interrupt_cause")
        require(isinstance(self.cause_cleared, bool), "cause_cleared must be bool")
        if self.active_lease_id is not None:
            require(is_int(self.active_lease_id) and self.active_lease_id > 0, "invalid active_lease_id")
        if self.active_lease_grant_seq is not None:
            require(is_int(self.active_lease_grant_seq) and self.active_lease_grant_seq > 0,
                    "invalid active_lease_grant_seq")
        if self.lease_expires_tick is not None:
            require(is_int(self.lease_expires_tick) and self.lease_expires_tick > 0,
                    "invalid lease_expires_tick")
        require(isinstance(self.own_history_digest, str) and bool(self.own_history_digest),
                "invalid own_history_digest")
        require(is_int(self.own_history_count) and self.own_history_count >= 0,
                "invalid own_history_count")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "goal_id": self.goal_id,
            "goal_kind": self.goal_kind,
            "task_state": self.task_state,
            "plan_id": self.plan_id,
            "plan_signature": self.plan_signature,
            "route_tag": self.route_tag,
            "commitment_until_tick": self.commitment_until_tick,
            "within_commitment": self.within_commitment,
            "deadline_tick": self.deadline_tick,
            "progress_metric": self.progress_metric,
            "last_progress_tick": self.last_progress_tick,
            "stalled": self.stalled,
            "resume_count": self.resume_count,
            "adjust_count": self.adjust_count,
            "interrupt_cause": self.interrupt_cause.to_dict() if self.interrupt_cause else None,
            "cause_cleared": self.cause_cleared,
            "suspended_plan_signature": self.suspended_plan_signature,
            "suspended_action_signature": self.suspended_action_signature,
            "suspended_route_tag": self.suspended_route_tag,
            "active_lease_id": self.active_lease_id,
            "active_lease_grant_seq": self.active_lease_grant_seq,
            "lease_expires_tick": self.lease_expires_tick,
            "own_history_digest": self.own_history_digest,
            "own_history_count": self.own_history_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskIntentSummary:
        return strict_restore("TaskIntentSummary", data, cls._build)

    @classmethod
    def _build(cls, data: dict[str, Any]) -> TaskIntentSummary:
        ic = data.get("interrupt_cause")
        return cls(
            task_id=data.get("task_id"),
            goal_id=data["goal_id"],
            goal_kind=data["goal_kind"],
            task_state=data["task_state"],
            plan_id=data.get("plan_id", ""),
            plan_signature=data.get("plan_signature", ""),
            route_tag=data.get("route_tag", ""),
            commitment_until_tick=data["commitment_until_tick"],
            within_commitment=data["within_commitment"],
            deadline_tick=data.get("deadline_tick"),
            progress_metric=data["progress_metric"],
            last_progress_tick=data["last_progress_tick"],
            stalled=data["stalled"],
            resume_count=data["resume_count"],
            adjust_count=data["adjust_count"],
            interrupt_cause=InterruptCause.from_dict(ic) if ic is not None else None,
            cause_cleared=data["cause_cleared"],
            suspended_plan_signature=data.get("suspended_plan_signature"),
            suspended_action_signature=data.get("suspended_action_signature"),
            suspended_route_tag=data.get("suspended_route_tag"),
            active_lease_id=data.get("active_lease_id"),
            active_lease_grant_seq=data.get("active_lease_grant_seq"),
            lease_expires_tick=data.get("lease_expires_tick"),
            own_history_digest=data["own_history_digest"],
            own_history_count=data["own_history_count"],
        )


def _required_digest(data: dict[str, Any], key: str) -> str:
    """A restored record must carry its identity; only live construction may derive it."""
    value = data.get(key)
    require(isinstance(value, str) and len(value) == 64, f"missing or invalid {key}")
    return value


def _plan_candidate_to_dict(plan: PlanCandidate) -> dict[str, Any]:
    return {
        "plan_id": plan.plan_id,
        "plan_signature": plan.plan_signature,
        "route_tag": plan.route_tag,
        "route_safe": plan.route_safe,
        "commitment_ticks": plan.commitment_ticks,
        "orders": [o.to_dict() for o in plan.orders],
        "metadata": dict(plan.metadata),
    }


def _plan_candidate_from_dict(data: dict[str, Any]) -> PlanCandidate:
    require(isinstance(data, dict), "PlanCandidate dict expected")
    return PlanCandidate(
        plan_id=data["plan_id"],
        plan_signature=data.get("plan_signature", ""),
        route_tag=data.get("route_tag", ""),
        route_safe=data.get("route_safe", True),
        commitment_ticks=data.get("commitment_ticks"),
        orders=tuple(UnitOrderSpec.from_dict(o) for o in data["orders"]),
        metadata=dict(data.get("metadata", {})),
    )


@dataclass(frozen=True, slots=True)
class TaskCandidateSpec:
    """One slot in a decision moment's stable candidate menu."""
    slot_index: int
    candidate_id: str
    decision_kind: DecisionKind
    legal: bool
    illegal_reason: str
    plan: PlanCandidate | None
    features: tuple[float, ...]
    tags: dict[str, str] = field(default_factory=dict)
    candidate_digest: str = ""

    def __post_init__(self) -> None:
        require(is_int(self.slot_index) and 0 <= self.slot_index < len(CANDIDATE_SLOTS),
                "slot_index out of canonical catalog bounds")
        expected_id, expected_kind = CANDIDATE_SLOTS[self.slot_index]
        require(self.candidate_id == expected_id,
                f"candidate_id {self.candidate_id!r} mismatches slot {self.slot_index} ({expected_id!r})")
        require(self.decision_kind == expected_kind,
                f"decision_kind {self.decision_kind!r} mismatches slot {self.slot_index}")
        require(isinstance(self.legal, bool), "legal must be bool")
        require(isinstance(self.illegal_reason, str), "illegal_reason must be str")
        if self.legal:
            require(self.illegal_reason == "", "legal candidate must have empty illegal_reason")
        else:
            require(bool(self.illegal_reason.strip()), "illegal candidate must explain illegal_reason")
        if self.plan is not None:
            require(isinstance(self.plan, PlanCandidate), "plan must be PlanCandidate or None")
        if self.legal and self.decision_kind in (DecisionKind.ADJUST, DecisionKind.RESUME):
            require(self.plan is not None, f"legal {self.decision_kind.value} candidate requires PlanCandidate")
        vec = _check_feature_vector(self.features, len(CANDIDATE_FEATURE_NAMES),
                                    f"candidate[{self.candidate_id}].features")
        object.__setattr__(self, "features", vec)
        tags = {str(k): str(v) for k, v in sorted(self.tags.items())}
        object.__setattr__(self, "tags", tags)
        computed = self.compute_digest()
        if self.candidate_digest:
            require(self.candidate_digest == computed,
                    f"candidate_digest mismatch for slot {self.slot_index} ({self.candidate_id})")
        object.__setattr__(self, "candidate_digest", computed)

    def compute_digest(self) -> str:
        """Digest of the candidate's actual current content; never trusts the stored digest."""
        return canonical_digest({
            "slot_index": self.slot_index,
            "candidate_id": self.candidate_id,
            "decision_kind": self.decision_kind.value,
            "legal": self.legal,
            "illegal_reason": self.illegal_reason,
            "plan": _plan_candidate_to_dict(self.plan) if self.plan is not None else None,
            "features": list(self.features),
            "tags": dict(self.tags),
        })

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "candidate_id": self.candidate_id,
            "decision_kind": self.decision_kind.value,
            "legal": self.legal,
            "illegal_reason": self.illegal_reason,
            "plan": _plan_candidate_to_dict(self.plan) if self.plan is not None else None,
            "features": list(self.features),
            "tags": dict(self.tags),
            "candidate_digest": self.candidate_digest,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskCandidateSpec:
        return strict_restore("TaskCandidateSpec", data, cls._build)

    @classmethod
    def _build(cls, data: dict[str, Any]) -> TaskCandidateSpec:
        raw_plan = data.get("plan")
        return cls(
            slot_index=data["slot_index"],
            candidate_id=data["candidate_id"],
            decision_kind=DecisionKind(data["decision_kind"]),
            legal=data["legal"],
            illegal_reason=data["illegal_reason"],
            plan=_plan_candidate_from_dict(raw_plan) if raw_plan is not None else None,
            features=tuple(data["features"]),
            tags=dict(data.get("tags", {})),
            candidate_digest=_required_digest(data, "candidate_digest"),
        )


@dataclass(frozen=True, slots=True)
class TaskDecisionMoment:
    """Seat-isolated, deterministic decision moment with stable ID, mask, and features."""
    match_id: str
    match_generation: int
    seat: int
    tick: int
    time_ms: int
    decision_seq: int
    squad: SquadIdentity
    intent: TaskIntentSummary
    trigger_kind: TriggerKind
    trigger_reason: str
    trigger_event_ids: tuple[str, ...]
    observation_digest: str
    observation_source: str
    unknown_fields: tuple[str, ...]
    observation_features: tuple[float, ...]
    candidates: tuple[TaskCandidateSpec, ...]
    legal_mask: tuple[bool, ...]
    legal_indices: tuple[int, ...]
    authority_proven: bool
    authority_issue: str = ""
    trigger_cause_keys: tuple[str, ...] = ()
    active_squad_hazards: tuple[str, ...] = ()
    evidence_source: str = "offline_stdlib_unit"
    schema: str = MOMENT_SCHEMA_VERSION
    observation_schema_id: str = OBSERVATION_SCHEMA_ID
    candidate_schema_id: str = CANDIDATE_SCHEMA_ID
    candidate_catalog_id: str = CANDIDATE_CATALOG_ID
    uses_referee_state: bool = False
    moment_id: str = ""

    def __post_init__(self) -> None:
        require(self.schema == MOMENT_SCHEMA_VERSION, f"unsupported moment schema: {self.schema!r}")
        require(self.observation_schema_id == OBSERVATION_SCHEMA_ID, "observation_schema_id mismatch")
        require(self.candidate_schema_id == CANDIDATE_SCHEMA_ID, "candidate_schema_id mismatch")
        require(self.candidate_catalog_id == CANDIDATE_CATALOG_ID, "candidate_catalog_id mismatch")
        require(self.uses_referee_state is False,
                "TaskDecisionMoment MUST NOT accept referee or hidden opponent state")
        require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        require(is_int(self.match_generation) and self.match_generation >= 1, "invalid match_generation")
        require(is_int(self.seat) and self.seat >= 0, "invalid seat")
        require(is_int(self.tick) and self.tick >= 0, "invalid tick")
        require(is_int(self.time_ms) and self.time_ms >= 0, "invalid time_ms")
        require(is_int(self.decision_seq) and self.decision_seq >= 1, "invalid decision_seq")
        require(isinstance(self.squad, SquadIdentity), "invalid squad")
        require(
            self.squad.match_id == self.match_id
            and self.squad.match_generation == self.match_generation
            and self.squad.seat == self.seat,
            "squad identity mismatches moment match/seat/generation",
        )
        require(isinstance(self.intent, TaskIntentSummary), "invalid intent")
        require(isinstance(self.trigger_kind, TriggerKind), "invalid trigger_kind")
        require(isinstance(self.trigger_reason, str) and bool(self.trigger_reason.strip()),
                "invalid trigger_reason")
        ev_ids = tuple(self.trigger_event_ids)
        require(all(isinstance(e, str) and bool(e.strip()) for e in ev_ids), "invalid trigger_event_ids")
        object.__setattr__(self, "trigger_event_ids", ev_ids)
        ckeys = tuple(self.trigger_cause_keys)
        require(all(isinstance(k, str) and bool(k.strip()) for k in ckeys), "invalid trigger_cause_keys")
        object.__setattr__(self, "trigger_cause_keys", ckeys)
        shaz = tuple(sorted(set(self.active_squad_hazards)))
        require(all(isinstance(h, str) and bool(h.strip()) for h in shaz), "invalid active_squad_hazards")
        object.__setattr__(self, "active_squad_hazards", shaz)
        require(isinstance(self.observation_digest, str) and len(self.observation_digest) == 64,
                "invalid observation_digest")
        valid_sources = {s.value for s in ObservationSource}
        require(self.observation_source in valid_sources, f"invalid observation_source: {self.observation_source!r}")
        uf = tuple(sorted({str(x) for x in self.unknown_fields}))
        object.__setattr__(self, "unknown_fields", uf)
        obs_vec = _check_feature_vector(
            self.observation_features, len(OBSERVATION_FEATURE_NAMES), "observation_features"
        )
        object.__setattr__(self, "observation_features", obs_vec)

        cands = tuple(self.candidates)
        require(len(cands) == len(CANDIDATE_SLOTS),
                f"expected {len(CANDIDATE_SLOTS)} canonical candidate slots, got {len(cands)}")
        for idx, c in enumerate(cands):
            require(isinstance(c, TaskCandidateSpec) and c.slot_index == idx,
                    f"candidate slot {idx} out of order")
        object.__setattr__(self, "candidates", cands)

        mask = tuple(self.legal_mask)
        expected_mask = tuple(c.legal for c in cands)
        require(mask == expected_mask, "legal_mask mismatches candidate legal flags")
        object.__setattr__(self, "legal_mask", expected_mask)

        indices = tuple(self.legal_indices)
        expected_indices = tuple(i for i, ok in enumerate(mask) if ok)
        require(indices == expected_indices, "legal_indices mismatches legal_mask")
        object.__setattr__(self, "legal_indices", expected_indices)

        require(isinstance(self.authority_proven, bool), "authority_proven must be bool")
        require(isinstance(self.authority_issue, str), "authority_issue must be str")
        if self.authority_proven:
            require(self.authority_issue == "", "proven authority cannot carry authority_issue")
        else:
            require(bool(self.authority_issue.strip()), "unproven authority must explain authority_issue")
        require(isinstance(self.evidence_source, str) and bool(self.evidence_source.strip()),
                "invalid evidence_source")

        computed_id = self.compute_moment_id()
        if self.moment_id:
            require(self.moment_id == computed_id, "moment_id digest mismatch")
        object.__setattr__(self, "moment_id", computed_id)

    def compute_moment_id(self) -> str:
        """Digest over every field except ``moment_id``, after re-deriving each candidate digest."""
        digests = [c.compute_digest() for c in self.candidates]
        for c, digest in zip(self.candidates, digests):
            require(c.candidate_digest == digest,
                    f"candidate_digest mismatch for slot {c.slot_index} ({c.candidate_id})")
        return canonical_digest({**self._body_dict(), "candidate_digests": digests})

    def verify_identity(self) -> None:
        """Reject content that no longer matches its candidate digests or ``moment_id``.

        Detects partial edits and in-place mutation. It is an integrity check, not a
        signature: a fully re-derived, self-consistent forgery is out of scope.
        """
        require(self.moment_id == self.compute_moment_id(), "moment_id digest mismatch")

    def candidate_by_id(self, candidate_id: str) -> TaskCandidateSpec | None:
        idx = CANDIDATE_SLOT_INDEX.get(candidate_id)
        return self.candidates[idx] if idx is not None else None

    def legal_candidate_ids(self) -> tuple[str, ...]:
        return tuple(self.candidates[i].candidate_id for i in self.legal_indices)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self._body_dict(),
            "moment_id": self.moment_id,
            "candidates": [c.to_dict() for c in self.candidates],
        }

    def _body_dict(self) -> dict[str, Any]:
        """Every serialized field other than ``moment_id`` and the candidate bodies."""
        return {
            "schema": self.schema,
            "observation_schema_id": self.observation_schema_id,
            "candidate_schema_id": self.candidate_schema_id,
            "candidate_catalog_id": self.candidate_catalog_id,
            "uses_referee_state": self.uses_referee_state,
            "match_id": self.match_id,
            "match_generation": self.match_generation,
            "seat": self.seat,
            "tick": self.tick,
            "time_ms": self.time_ms,
            "decision_seq": self.decision_seq,
            "squad": self.squad.to_dict(),
            "intent": self.intent.to_dict(),
            "trigger_kind": self.trigger_kind.value,
            "trigger_reason": self.trigger_reason,
            "trigger_event_ids": list(self.trigger_event_ids),
            "trigger_cause_keys": list(self.trigger_cause_keys),
            "active_squad_hazards": list(self.active_squad_hazards),
            "observation_digest": self.observation_digest,
            "observation_source": self.observation_source,
            "unknown_fields": list(self.unknown_fields),
            "observation_features": list(self.observation_features),
            "legal_mask": list(self.legal_mask),
            "legal_indices": list(self.legal_indices),
            "authority_proven": self.authority_proven,
            "authority_issue": self.authority_issue,
            "evidence_source": self.evidence_source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskDecisionMoment:
        return strict_restore("TaskDecisionMoment", data, cls._build)

    @classmethod
    def _build(cls, data: dict[str, Any]) -> TaskDecisionMoment:
        return cls(
            schema=data["schema"],
            moment_id=_required_digest(data, "moment_id"),
            observation_schema_id=data["observation_schema_id"],
            candidate_schema_id=data["candidate_schema_id"],
            candidate_catalog_id=data["candidate_catalog_id"],
            uses_referee_state=data["uses_referee_state"],
            match_id=data["match_id"],
            match_generation=data["match_generation"],
            seat=data["seat"],
            tick=data["tick"],
            time_ms=data["time_ms"],
            decision_seq=data["decision_seq"],
            squad=SquadIdentity.from_dict(data["squad"]),
            intent=TaskIntentSummary.from_dict(data["intent"]),
            trigger_kind=TriggerKind(data["trigger_kind"]),
            trigger_reason=data["trigger_reason"],
            trigger_event_ids=tuple(data["trigger_event_ids"]),
            trigger_cause_keys=tuple(data.get("trigger_cause_keys", ())),
            active_squad_hazards=tuple(data.get("active_squad_hazards", ())),
            observation_digest=data["observation_digest"],
            observation_source=data["observation_source"],
            unknown_fields=tuple(data["unknown_fields"]),
            observation_features=tuple(data["observation_features"]),
            candidates=tuple(TaskCandidateSpec.from_dict(c) for c in data["candidates"]),
            legal_mask=tuple(data["legal_mask"]),
            legal_indices=tuple(data["legal_indices"]),
            authority_proven=data["authority_proven"],
            authority_issue=data.get("authority_issue", ""),
            evidence_source=data.get("evidence_source", "offline_stdlib_unit"),
        )
