"""Pure reference interruptible task state machine (v1).

Separates goals, task instances, unit authorizations (leases), current action
intents, events, and real host receipts. Uses only the Python standard library
and has zero dependency on ``sim``, ``training/loop``, or live game scripts.

This module proposes pure reference intents (``OrderProposal``,
``LeaseDirective``, ``BaseYield``). It does NOT execute host commands or claim
live takeover. Real execution requires an external host adapter (such as the
offline ``tools/task_surrogate.py`` harness over ``tools/command_control.py``,
or a future verified PER/XS host) that returns authentic ``HostReceipt`` records.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
import json
import math
from typing import Any, Protocol, Sequence

SCHEMA_VERSION = "aoe2.task_model.v1"
SQUAD_VERBS = frozenset(("attack", "move", "assault", "guard", "idle"))
QUEUE_VERBS = frozenset(("train", "research", "cancel"))
SNAPSHOT_BODY_KEYS = frozenset((
    "match_id",
    "seat",
    "match_generation",
    "last_tick",
    "clock_fault",
    "authority_seq",
    "transition_seq",
    "next_lease_id",
    "next_task_id",
    "next_proposal_id",
    "next_action_id",
    "config",
    "goals",
    "tasks",
    "leases",
    "unit_owners",
    "seen_event_ids",
    "seen_receipt_ids",
    "debounce_ticks",
    "authority_journal",
    "transitions",
))


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_number(value: Any) -> bool:
    return (type(value) is int or type(value) is float) and math.isfinite(value)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _parse_canonical_nonneg_int(raw: Any) -> int | None:
    if not isinstance(raw, str) or not raw.isascii() or not raw.isdigit():
        return None
    val = int(raw)
    return val if str(val) == raw else None


def _parse_clock_rollback_reason(reason: Any) -> tuple[int, int] | None:
    if not isinstance(reason, str) or not reason.startswith("clock_rollback:"):
        return None
    body = reason[len("clock_rollback:"):]
    parts = body.split("->")
    if len(parts) != 2:
        return None
    from_tick = _parse_canonical_nonneg_int(parts[0])
    to_tick = _parse_canonical_nonneg_int(parts[1])
    if from_tick is None or to_tick is None:
        return None
    return (from_tick, to_tick)


def _canonical_json(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if _is_int(value):
        return value
    if type(value) is float:
        _require(math.isfinite(value), "non-finite float in canonical data")
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (tuple, list)):
        return [_canonical_json(v) for v in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            _require(isinstance(k, str), "metadata keys must be strings")
            out[k] = _canonical_json(v)
        return out
    raise ValueError(f"unsupported canonical type: {type(value).__name__}")


def canonical_encode(value: Any) -> bytes:
    return json.dumps(
        _canonical_json(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_digest(value: Any) -> str:
    return sha256(canonical_encode(value)).hexdigest()


def _norm_point(point: Any) -> tuple[float, float] | None:
    if point is None:
        return None
    _require(
        isinstance(point, tuple) and len(point) == 2
        and _is_number(point[0]) and _is_number(point[1]),
        "point must be a 2-tuple of finite numbers",
    )
    return (float(point[0]), float(point[1]))


def _norm_point_from_json(point: Any) -> tuple[float, float] | None:
    if point is None:
        return None
    _require(
        isinstance(point, (list, tuple)) and len(point) == 2
        and _is_number(point[0]) and _is_number(point[1]),
        "serialized point must be a 2-element finite number sequence",
    )
    return (float(point[0]), float(point[1]))


def _norm_unit_ids(unit_ids: Sequence[int], *, allow_empty: bool = False) -> tuple[int, ...]:
    items = tuple(unit_ids)
    _require(allow_empty or bool(items), "unit_ids must be non-empty")
    _require(all(_is_int(u) and u >= 0 for u in items), "unit_ids must be non-negative ints")
    _require(len(set(items)) == len(items), "unit_ids must not contain duplicates")
    return tuple(sorted(items))


class TaskState(str, Enum):
    PROPOSED = "proposed"
    EXECUTING = "executing"
    ADJUSTING = "adjusting"
    INTERRUPTED = "interrupted"
    PAUSED = "paused"
    RESUMING = "resuming"
    COMPLETED = "completed"
    ABANDONED = "abandoned"
    OUT_OF_CONTROL = "out_of_control"
    INVALIDATED = "invalidated"


TERMINAL_TASK_STATES = frozenset((
    TaskState.COMPLETED,
    TaskState.ABANDONED,
    TaskState.OUT_OF_CONTROL,
    TaskState.INVALIDATED,
))

ACTIVE_TASK_STATES = frozenset((
    TaskState.PROPOSED,
    TaskState.EXECUTING,
    TaskState.ADJUSTING,
    TaskState.INTERRUPTED,
    TaskState.RESUMING,
))

TASK_STATE_VALUES = frozenset(s.value for s in TaskState)


class GoalState(str, Enum):
    ACTIVE = "active"
    SATISFIED = "satisfied"
    VANISHED = "vanished"
    EXPIRED = "expired"
    ABANDONED = "abandoned"
    INVALIDATED = "invalidated"


class LeaseKind(str, Enum):
    SQUAD = "squad"
    QUEUE = "queue"


class LeaseState(str, Enum):
    ACTIVE = "active"
    REVOKING = "revoking"
    UNKNOWN_HOLD = "unknown_hold"
    RELEASED = "released"
    EXPIRED = "expired"
    INVALIDATED = "invalidated"


OWNING_LEASE_STATES = frozenset((
    LeaseState.ACTIVE,
    LeaseState.REVOKING,
    LeaseState.UNKNOWN_HOLD,
))

CLOSED_LEASE_STATES = frozenset((
    LeaseState.RELEASED,
    LeaseState.EXPIRED,
    LeaseState.INVALIDATED,
))

LEASE_STATE_VALUES = frozenset(s.value for s in LeaseState)

AUTHORITY_ACTIONS = frozenset((
    "grant",
    "revoke",
    "unknown_hold",
    "release",
    "expire",
    "invalidate",
    "deny",
    "time_rollback",
))


class ActionStatus(str, Enum):
    PROPOSED = "proposed"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"
    COMPLETED = "completed"
    SUPERSEDED = "superseded"


class EventKind(str, Enum):
    UNDER_ATTACK = "under_attack"
    HAZARD_DETECTED = "hazard_detected"
    HAZARD_CLEARED = "hazard_cleared"
    ROUTE_BLOCKED = "route_blocked"
    ROUTE_CLEARED = "route_cleared"
    TARGET_NOT_VISIBLE = "target_not_visible"
    TARGET_SPOTTED = "target_spotted"
    TARGET_VANISHED = "target_vanished"
    PROGRESS_STALLED = "progress_stalled"
    COMMITMENT_EXPIRED = "commitment_expired"
    GOAL_UPDATED = "goal_updated"
    PRIORITY_CONFLICT = "priority_conflict"
    PAUSE_REQUESTED = "pause_requested"
    RESUME_CHECK = "resume_check"
    UNIT_INVALID = "unit_invalid"
    CONTROL_LOST = "control_lost"
    EXTERNAL_REVOKE = "external_revoke"
    LEASE_EXPIRED = "lease_expired"
    CUSTOM = "custom"


NON_DEBOUNCEABLE_EVENTS = frozenset((
    EventKind.UNIT_INVALID,
    EventKind.CONTROL_LOST,
    EventKind.EXTERNAL_REVOKE,
    EventKind.LEASE_EXPIRED,
    EventKind.TARGET_VANISHED,
    EventKind.HAZARD_CLEARED,
    EventKind.ROUTE_CLEARED,
))

LEASE_LIFECYCLE_EVENTS = frozenset((
    EventKind.CONTROL_LOST,
    EventKind.EXTERNAL_REVOKE,
    EventKind.LEASE_EXPIRED,
))


class ReceiptStatus(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"
    REVOKED = "revoked"
    RELEASED = "released"


class DecisionKind(str, Enum):
    CONTINUE = "continue"
    ADJUST = "adjust"
    INTERRUPT_PAUSE = "interrupt_pause"
    RESUME = "resume"
    COMPLETE = "complete"
    ABANDON = "abandon"
    YIELD_TO_BASE = "yield_to_base"


class TransitionKind(str, Enum):
    PROPOSE = "propose"
    EXECUTE = "execute"
    CONTINUE = "continue"
    ADJUST = "adjust"
    INTERRUPT = "interrupt"
    PAUSE = "pause"
    RESUME = "resume"
    COMPLETE = "complete"
    ABANDON = "abandon"
    OUT_OF_CONTROL = "out_of_control"
    INVALIDATE = "invalidate"
    YIELD_TO_BASE = "yield_to_base"
    LEASE_GRANT = "lease_grant"
    LEASE_REVOKE = "lease_revoke"
    LEASE_HOLD_UNKNOWN = "lease_hold_unknown"
    LEASE_RELEASE = "lease_release"
    LEASE_EXPIRE = "lease_expire"
    LEASE_DENIED = "lease_denied"
    RESUME_BLOCKED = "resume_blocked"
    TIME_ROLLBACK = "time_rollback"
    NEW_MATCH = "new_match"


@dataclass(frozen=True, slots=True)
class TaskConfig:
    """Explicit bounded parameters for commitment, deadlines, progress, debounce, and capacity."""
    default_commitment_ticks: int = 8
    max_commitment_ticks: int = 120
    default_lease_ttl_ticks: int = 40
    max_lease_ttl_ticks: int = 400
    default_task_deadline_ticks: int = 240
    max_task_duration_ticks: int = 2400
    default_stall_limit_ticks: int = 24
    progress_epsilon: float = 1e-6
    event_debounce_ticks: int = 4
    receipt_timeout_ticks: int = 2
    max_pause_duration_ticks: int = 80
    max_resumes_per_task: int = 4
    max_goals_per_seat: int = 32
    max_active_tasks_per_seat: int = 16
    max_paused_tasks_per_seat: int = 16
    max_units_per_task: int = 32
    max_events_per_tick: int = 64
    max_seen_event_ids: int = 512
    max_seen_receipt_ids: int = 512
    max_history_entries: int = 256
    max_event_lag_ticks: int = 16
    require_host_release_ack: bool = True

    def __post_init__(self) -> None:
        for name in (
            "default_commitment_ticks", "max_commitment_ticks",
            "default_lease_ttl_ticks", "max_lease_ttl_ticks",
            "default_task_deadline_ticks", "max_task_duration_ticks",
            "default_stall_limit_ticks", "receipt_timeout_ticks",
            "max_pause_duration_ticks", "max_goals_per_seat",
            "max_active_tasks_per_seat", "max_paused_tasks_per_seat",
            "max_units_per_task", "max_events_per_tick",
            "max_seen_event_ids", "max_seen_receipt_ids",
            "max_history_entries",
        ):
            val = getattr(self, name)
            _require(_is_int(val) and val > 0, f"{name} must be a positive int")
        for name in ("event_debounce_ticks", "max_resumes_per_task", "max_event_lag_ticks"):
            val = getattr(self, name)
            _require(_is_int(val) and val >= 0, f"{name} must be a non-negative int")
        _require(_is_number(self.progress_epsilon) and self.progress_epsilon >= 0.0,
                 "progress_epsilon must be a finite non-negative number")
        _require(isinstance(self.require_host_release_ack, bool),
                 "require_host_release_ack must be bool")
        _require(self.default_commitment_ticks <= self.max_commitment_ticks,
                 "default_commitment_ticks exceeds max_commitment_ticks")
        _require(self.default_lease_ttl_ticks <= self.max_lease_ttl_ticks,
                 "default_lease_ttl_ticks exceeds max_lease_ttl_ticks")
        _require(self.default_task_deadline_ticks <= self.max_task_duration_ticks,
                 "default_task_deadline_ticks exceeds max_task_duration_ticks")

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_commitment_ticks": self.default_commitment_ticks,
            "max_commitment_ticks": self.max_commitment_ticks,
            "default_lease_ttl_ticks": self.default_lease_ttl_ticks,
            "max_lease_ttl_ticks": self.max_lease_ttl_ticks,
            "default_task_deadline_ticks": self.default_task_deadline_ticks,
            "max_task_duration_ticks": self.max_task_duration_ticks,
            "default_stall_limit_ticks": self.default_stall_limit_ticks,
            "progress_epsilon": self.progress_epsilon,
            "event_debounce_ticks": self.event_debounce_ticks,
            "receipt_timeout_ticks": self.receipt_timeout_ticks,
            "max_pause_duration_ticks": self.max_pause_duration_ticks,
            "max_resumes_per_task": self.max_resumes_per_task,
            "max_goals_per_seat": self.max_goals_per_seat,
            "max_active_tasks_per_seat": self.max_active_tasks_per_seat,
            "max_paused_tasks_per_seat": self.max_paused_tasks_per_seat,
            "max_units_per_task": self.max_units_per_task,
            "max_events_per_tick": self.max_events_per_tick,
            "max_seen_event_ids": self.max_seen_event_ids,
            "max_seen_receipt_ids": self.max_seen_receipt_ids,
            "max_history_entries": self.max_history_entries,
            "max_event_lag_ticks": self.max_event_lag_ticks,
            "require_host_release_ack": self.require_host_release_ack,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskConfig:
        _require(isinstance(data, dict), "config must be a dict")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class UnitIdentity:
    """Unique seat-scoped unit identity within a match."""
    match_id: str
    seat: int
    unit_id: int

    def __post_init__(self) -> None:
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(_is_int(self.unit_id) and self.unit_id >= 0, "invalid unit_id")


@dataclass(frozen=True, slots=True)
class ObservedOwnUnit:
    """Seat-local observable state for one unit owned by this seat."""
    unit_id: int
    kind: str
    pos: tuple[float, float]
    hp: float
    max_hp: float
    finished: bool = True
    inside: bool = False
    is_producer: bool = False
    order_verb: str = "idle"
    order_target: int = 0
    order_point: tuple[float, float] | None = None
    order_item: str = ""
    queue: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(_is_int(self.unit_id) and self.unit_id >= 0, "invalid unit_id")
        _require(isinstance(self.kind, str) and bool(self.kind.strip()), "invalid unit kind")
        object.__setattr__(self, "pos", _norm_point(self.pos))
        _require(_is_number(self.hp) and _is_number(self.max_hp) and self.max_hp > 0, "invalid hp")
        object.__setattr__(self, "hp", float(self.hp))
        object.__setattr__(self, "max_hp", float(self.max_hp))
        _require(isinstance(self.finished, bool) and isinstance(self.inside, bool)
                 and isinstance(self.is_producer, bool), "flags must be bool")
        _require(isinstance(self.order_verb, str) and bool(self.order_verb), "invalid order_verb")
        _require(_is_int(self.order_target), "order_target must be int")
        object.__setattr__(self, "order_point", _norm_point(self.order_point))
        _require(isinstance(self.order_item, str), "order_item must be str")
        q = tuple(self.queue)
        _require(all(isinstance(item, str) for item in q), "queue entries must be str")
        object.__setattr__(self, "queue", q)

    def is_available_for(self, kind: LeaseKind) -> bool:
        if self.hp <= 0.0 or self.inside or not self.finished:
            return False
        if kind == LeaseKind.QUEUE:
            return self.is_producer
        return not self.is_producer

    def observed_order_spec(self) -> UnitOrderSpec:
        return UnitOrderSpec(
            unit_id=self.unit_id,
            verb=self.order_verb,
            target_id=self.order_target,
            point=self.order_point,
            item=self.order_item,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "kind": self.kind,
            "pos": list(self.pos),
            "hp": self.hp,
            "max_hp": self.max_hp,
            "finished": self.finished,
            "inside": self.inside,
            "is_producer": self.is_producer,
            "order_verb": self.order_verb,
            "order_target": self.order_target,
            "order_point": list(self.order_point) if self.order_point is not None else None,
            "order_item": self.order_item,
            "queue": list(self.queue),
        }


@dataclass(frozen=True, slots=True)
class ObservedContact:
    """Seat-visible or seat-memorized external contact. Contains NO hidden opponent state."""
    contact_id: int
    owner: int
    kind: str
    pos: tuple[float, float]
    finished: bool = True
    hp: float | None = None

    def __post_init__(self) -> None:
        _require(_is_int(self.contact_id) and self.contact_id >= 0, "invalid contact_id")
        _require(_is_int(self.owner) and self.owner >= 0, "invalid owner")
        _require(isinstance(self.kind, str) and bool(self.kind.strip()), "invalid contact kind")
        object.__setattr__(self, "pos", _norm_point(self.pos))
        _require(isinstance(self.finished, bool), "finished must be bool")
        if self.hp is not None:
            _require(_is_number(self.hp), "hp must be finite")
            object.__setattr__(self, "hp", float(self.hp))

    def to_dict(self) -> dict[str, Any]:
        return {
            "contact_id": self.contact_id,
            "owner": self.owner,
            "kind": self.kind,
            "pos": list(self.pos),
            "finished": self.finished,
            "hp": self.hp,
        }


@dataclass(frozen=True, slots=True)
class SeatObservation:
    """Seat-isolated visible-only observation snapshot."""
    match_id: str
    seat: int
    tick: int
    hz: int = 4
    own_units: tuple[ObservedOwnUnit, ...] = ()
    visible_contacts: tuple[ObservedContact, ...] = ()
    memory_contacts: tuple[ObservedContact, ...] = ()
    allies: tuple[int, ...] = ()
    stock: tuple[int, int, int, int] = (0, 0, 0, 0)
    pop: int = 0
    pop_limit: int = 0
    active_hazards: tuple[str, ...] = ()
    cleared_causes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(_is_int(self.tick) and self.tick >= 0, "invalid tick")
        _require(_is_int(self.hz) and self.hz > 0, "invalid hz")
        own = tuple(sorted(self.own_units, key=lambda u: u.unit_id))
        _require(len({u.unit_id for u in own}) == len(own), "duplicate unit_id in observation")
        object.__setattr__(self, "own_units", own)
        vis = tuple(sorted(self.visible_contacts, key=lambda c: c.contact_id))
        mem = tuple(sorted(self.memory_contacts, key=lambda c: c.contact_id))
        object.__setattr__(self, "visible_contacts", vis)
        object.__setattr__(self, "memory_contacts", mem)
        allies = tuple(sorted(set(self.allies)))
        _require(all(_is_int(a) and a >= 0 for a in allies), "invalid allies")
        object.__setattr__(self, "allies", allies)
        stock = tuple(self.stock)
        _require(len(stock) == 4 and all(_is_int(x) for x in stock), "stock must be 4 ints")
        object.__setattr__(self, "stock", stock)
        _require(_is_int(self.pop) and _is_int(self.pop_limit), "invalid pop counts")
        haz = tuple(sorted(set(self.active_hazards)))
        clr = tuple(sorted(set(self.cleared_causes)))
        _require(all(isinstance(x, str) and bool(x.strip()) for x in (*haz, *clr)),
                 "hazard/cause keys must be non-empty strings")
        object.__setattr__(self, "active_hazards", haz)
        object.__setattr__(self, "cleared_causes", clr)

    def own_unit(self, unit_id: int) -> ObservedOwnUnit | None:
        for u in self.own_units:
            if u.unit_id == unit_id:
                return u
        return None

    def visible_contact(self, contact_id: int) -> ObservedContact | None:
        for c in self.visible_contacts:
            if c.contact_id == contact_id:
                return c
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "seat": self.seat,
            "tick": self.tick,
            "hz": self.hz,
            "own_units": [u.to_dict() for u in self.own_units],
            "visible_contacts": [c.to_dict() for c in self.visible_contacts],
            "memory_contacts": [c.to_dict() for c in self.memory_contacts],
            "allies": list(self.allies),
            "stock": list(self.stock),
            "pop": self.pop,
            "pop_limit": self.pop_limit,
            "active_hazards": list(self.active_hazards),
            "cleared_causes": list(self.cleared_causes),
        }

    def digest(self) -> str:
        return canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class UnitOrderSpec:
    """Reference unit-level order intent (stdlib-only, mirrors sim.Order fields)."""
    unit_id: int
    verb: str
    target_id: int = 0
    point: tuple[float, float] | None = None
    item: str = ""

    def __post_init__(self) -> None:
        _require(_is_int(self.unit_id) and self.unit_id >= 0, "invalid order unit_id")
        _require(isinstance(self.verb, str) and bool(self.verb.strip()), "invalid order verb")
        _require(_is_int(self.target_id), "invalid order target_id")
        object.__setattr__(self, "point", _norm_point(self.point))
        _require(isinstance(self.item, str), "invalid order item")

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "verb": self.verb,
            "target_id": self.target_id,
            "point": list(self.point) if self.point is not None else None,
            "item": self.item,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UnitOrderSpec:
        _require(isinstance(data, dict), "UnitOrderSpec must be a dict")
        return cls(
            unit_id=data["unit_id"],
            verb=data["verb"],
            target_id=data.get("target_id", 0),
            point=_norm_point_from_json(data.get("point")),
            item=data.get("item", ""),
        )

    def signature(self) -> str:
        return canonical_digest(self.to_dict())


def _validate_orders_for_lease(
    orders: Sequence[UnitOrderSpec],
    lease_kind: LeaseKind,
    unit_ids: tuple[int, ...],
) -> tuple[UnitOrderSpec, ...]:
    items = tuple(sorted(orders, key=lambda o: o.unit_id))
    _require(bool(items), "orders must be non-empty")
    allowed = QUEUE_VERBS if lease_kind == LeaseKind.QUEUE else SQUAD_VERBS
    _require(all(isinstance(o, UnitOrderSpec) and o.verb in allowed for o in items),
             f"unsupported order verb for {lease_kind.value}")
    _require(tuple(o.unit_id for o in items) == unit_ids,
             "orders must cover exact lease unit_ids")
    return items


@dataclass(frozen=True, slots=True)
class ActionIntent:
    """Current action intent separated from Goal, TaskInstance, and UnitLease."""
    action_id: str
    plan_id: str
    plan_signature: str
    orders: tuple[UnitOrderSpec, ...]
    route_tag: str = ""
    route_safe: bool = True
    status: ActionStatus = ActionStatus.PROPOSED
    proposed_tick: int = 0
    confirmed_tick: int | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.action_id, str) and bool(self.action_id.strip()), "invalid action_id")
        _require(isinstance(self.plan_id, str) and bool(self.plan_id.strip()), "invalid plan_id")
        _require(isinstance(self.plan_signature, str) and bool(self.plan_signature.strip()),
                 "invalid plan_signature")
        orders = tuple(sorted(self.orders, key=lambda o: o.unit_id))
        _require(bool(orders), "action orders cannot be empty")
        object.__setattr__(self, "orders", orders)
        _require(isinstance(self.route_tag, str), "invalid route_tag")
        _require(isinstance(self.route_safe, bool), "route_safe must be bool")
        _require(isinstance(self.status, ActionStatus), "invalid action status")
        _require(_is_int(self.proposed_tick) and self.proposed_tick >= 0, "invalid proposed_tick")
        if self.confirmed_tick is not None:
            _require(_is_int(self.confirmed_tick) and self.confirmed_tick >= self.proposed_tick,
                     "invalid confirmed_tick")
            _require(self.status != ActionStatus.PROPOSED,
                     "proposed action cannot have confirmed_tick")

    def signature(self) -> str:
        return canonical_digest([o.to_dict() for o in self.orders])

    def with_status(self, status: ActionStatus, *, confirmed_tick: int | None = None) -> ActionIntent:
        return ActionIntent(
            action_id=self.action_id,
            plan_id=self.plan_id,
            plan_signature=self.plan_signature,
            orders=self.orders,
            route_tag=self.route_tag,
            route_safe=self.route_safe,
            status=status,
            proposed_tick=self.proposed_tick,
            confirmed_tick=self.confirmed_tick if confirmed_tick is None else confirmed_tick,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "plan_id": self.plan_id,
            "plan_signature": self.plan_signature,
            "orders": [o.to_dict() for o in self.orders],
            "route_tag": self.route_tag,
            "route_safe": self.route_safe,
            "status": self.status.value,
            "proposed_tick": self.proposed_tick,
            "confirmed_tick": self.confirmed_tick,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionIntent:
        _require(isinstance(data, dict), "ActionIntent must be a dict")
        return cls(
            action_id=data["action_id"],
            plan_id=data["plan_id"],
            plan_signature=data["plan_signature"],
            orders=tuple(UnitOrderSpec.from_dict(o) for o in data["orders"]),
            route_tag=data.get("route_tag", ""),
            route_safe=data.get("route_safe", True),
            status=ActionStatus(data["status"]),
            proposed_tick=data["proposed_tick"],
            confirmed_tick=data.get("confirmed_tick"),
        )


@dataclass(frozen=True, slots=True)
class PlanCandidate:
    """Candidate action plan returned by an external planner/evaluator (or future V/Q/pi)."""
    plan_id: str
    orders: tuple[UnitOrderSpec, ...]
    plan_signature: str = ""
    route_tag: str = ""
    route_safe: bool = True
    commitment_ticks: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(isinstance(self.plan_id, str) and bool(self.plan_id.strip()), "invalid plan_id")
        orders = tuple(sorted(self.orders, key=lambda o: o.unit_id))
        _require(bool(orders), "candidate orders must be non-empty")
        object.__setattr__(self, "orders", orders)
        _require(isinstance(self.route_tag, str), "invalid route_tag")
        _require(isinstance(self.route_safe, bool), "route_safe must be bool")
        if self.commitment_ticks is not None:
            _require(_is_int(self.commitment_ticks) and self.commitment_ticks > 0,
                     "commitment_ticks must be positive int")
        meta = _canonical_json(dict(self.metadata))
        object.__setattr__(self, "metadata", meta)
        sig = self.plan_signature
        if not sig:
            sig = canonical_digest({
                "plan_id": self.plan_id,
                "route_tag": self.route_tag,
                "orders": [o.to_dict() for o in orders],
            })
        _require(isinstance(sig, str) and bool(sig.strip()), "invalid plan_signature")
        object.__setattr__(self, "plan_signature", sig)

    def orders_signature(self) -> str:
        return canonical_digest([o.to_dict() for o in self.orders])


@dataclass(frozen=True, slots=True)
class InterruptCause:
    """Structured cause of a task interruption/pause, checked before resuming."""
    cause_key: str
    event_kind: EventKind
    event_id: str
    detected_tick: int
    summary: str = ""
    hazardous_route_tag: str = ""
    cleared: bool = False
    cleared_tick: int | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.cause_key, str) and bool(self.cause_key.strip()), "invalid cause_key")
        _require(isinstance(self.event_kind, EventKind), "invalid event_kind")
        _require(isinstance(self.event_id, str) and bool(self.event_id.strip()), "invalid event_id")
        _require(_is_int(self.detected_tick) and self.detected_tick >= 0, "invalid detected_tick")
        _require(isinstance(self.summary, str) and isinstance(self.hazardous_route_tag, str),
                 "invalid summary/route_tag")
        _require(isinstance(self.cleared, bool), "cleared must be bool")
        if self.cleared:
            _require(_is_int(self.cleared_tick) and self.cleared_tick >= self.detected_tick,
                     "cleared interrupt cause requires valid cleared_tick >= detected_tick")
        else:
            _require(self.cleared_tick is None, "uncleared interrupt cause cannot have cleared_tick")

    def mark_cleared(self, tick: int) -> InterruptCause:
        return InterruptCause(
            cause_key=self.cause_key,
            event_kind=self.event_kind,
            event_id=self.event_id,
            detected_tick=self.detected_tick,
            summary=self.summary,
            hazardous_route_tag=self.hazardous_route_tag,
            cleared=True,
            cleared_tick=tick,
        )

    def mark_active(self) -> InterruptCause:
        return InterruptCause(
            cause_key=self.cause_key,
            event_kind=self.event_kind,
            event_id=self.event_id,
            detected_tick=self.detected_tick,
            summary=self.summary,
            hazardous_route_tag=self.hazardous_route_tag,
            cleared=False,
            cleared_tick=None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cause_key": self.cause_key,
            "event_kind": self.event_kind.value,
            "event_id": self.event_id,
            "detected_tick": self.detected_tick,
            "summary": self.summary,
            "hazardous_route_tag": self.hazardous_route_tag,
            "cleared": self.cleared,
            "cleared_tick": self.cleared_tick,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InterruptCause:
        _require(isinstance(data, dict), "InterruptCause must be a dict")
        return cls(
            cause_key=data["cause_key"],
            event_kind=EventKind(data["event_kind"]),
            event_id=data["event_id"],
            detected_tick=data["detected_tick"],
            summary=data.get("summary", ""),
            hazardous_route_tag=data.get("hazardous_route_tag", ""),
            cleared=data.get("cleared", False),
            cleared_tick=data.get("cleared_tick"),
        )


@dataclass(slots=True)
class ProgressState:
    """Explicit task progress tracking and stall timer."""
    metric: float = 0.0
    last_progress_tick: int = 0
    stall_limit_ticks: int = 24
    updates: int = 0
    stalled: bool = False

    def __post_init__(self) -> None:
        _require(_is_number(self.metric), "invalid progress metric")
        self.metric = float(self.metric)
        _require(_is_int(self.last_progress_tick) and self.last_progress_tick >= 0,
                 "invalid last_progress_tick")
        _require(_is_int(self.stall_limit_ticks) and self.stall_limit_ticks > 0,
                 "invalid stall_limit_ticks")
        _require(_is_int(self.updates) and self.updates >= 0, "invalid updates")
        _require(isinstance(self.stalled, bool), "stalled must be bool")

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "last_progress_tick": self.last_progress_tick,
            "stall_limit_ticks": self.stall_limit_ticks,
            "updates": self.updates,
            "stalled": self.stalled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProgressState:
        _require(isinstance(data, dict), "ProgressState must be a dict")
        return cls(
            metric=data["metric"],
            last_progress_tick=data["last_progress_tick"],
            stall_limit_ticks=data["stall_limit_ticks"],
            updates=data["updates"],
            stalled=data["stalled"],
        )


@dataclass(slots=True)
class Goal:
    """Seat-scoped objective, separate from task instances, leases, and actions."""
    goal_id: str
    match_id: str
    seat: int
    kind: str
    target_contact_id: int | None = None
    target_point: tuple[float, float] | None = None
    target_item: str = ""
    preferred_units: tuple[int, ...] = ()
    lease_kind: LeaseKind = LeaseKind.SQUAD
    deadline_tick: int | None = None
    created_tick: int = 0
    state: GoalState = GoalState.ACTIVE
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(isinstance(self.goal_id, str) and bool(self.goal_id.strip()), "invalid goal_id")
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(isinstance(self.kind, str) and bool(self.kind.strip()), "invalid goal kind")
        if self.target_contact_id is not None:
            _require(_is_int(self.target_contact_id) and self.target_contact_id >= 0,
                     "invalid target_contact_id")
        self.target_point = _norm_point(self.target_point)
        _require(isinstance(self.target_item, str), "invalid target_item")
        self.preferred_units = _norm_unit_ids(self.preferred_units, allow_empty=True)
        _require(isinstance(self.lease_kind, LeaseKind), "invalid lease_kind")
        if self.deadline_tick is not None:
            _require(_is_int(self.deadline_tick) and self.deadline_tick > 0, "invalid deadline_tick")
        _require(_is_int(self.created_tick) and self.created_tick >= 0, "invalid created_tick")
        _require(isinstance(self.state, GoalState), "invalid goal state")
        self.metadata = _canonical_json(dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "match_id": self.match_id,
            "seat": self.seat,
            "kind": self.kind,
            "target_contact_id": self.target_contact_id,
            "target_point": list(self.target_point) if self.target_point is not None else None,
            "target_item": self.target_item,
            "preferred_units": list(self.preferred_units),
            "lease_kind": self.lease_kind.value,
            "deadline_tick": self.deadline_tick,
            "created_tick": self.created_tick,
            "state": self.state.value,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Goal:
        _require(isinstance(data, dict), "Goal must be a dict")
        return cls(
            goal_id=data["goal_id"],
            match_id=data["match_id"],
            seat=data["seat"],
            kind=data["kind"],
            target_contact_id=data.get("target_contact_id"),
            target_point=_norm_point_from_json(data.get("target_point")),
            target_item=data.get("target_item", ""),
            preferred_units=tuple(data.get("preferred_units", ())),
            lease_kind=LeaseKind(data["lease_kind"]),
            deadline_tick=data.get("deadline_tick"),
            created_tick=data["created_tick"],
            state=GoalState(data["state"]),
            metadata=data.get("metadata", {}),
        )


@dataclass(slots=True)
class UnitLease:
    """Exclusive single-owner unit authority with verifiable grant/revoke sequence numbers."""
    lease_id: int
    match_id: str
    seat: int
    task_id: str
    controller: str
    kind: LeaseKind
    unit_ids: tuple[int, ...]
    grant_seq: int
    granted_tick: int
    expires_tick: int
    state: LeaseState = LeaseState.ACTIVE
    revoke_seq: int | None = None
    last_command_seq: int = 0
    in_flight_seq: int | None = None
    in_flight_action_id: str | None = None
    in_flight_sent_tick: int | None = None
    pending_ack_units: tuple[int, ...] = ()
    in_flight_orders: dict[int, UnitOrderSpec] = field(default_factory=dict)
    expected_orders: dict[int, UnitOrderSpec] = field(default_factory=dict)
    expected_queues: dict[int, tuple[str, ...]] = field(default_factory=dict)
    cancel_snapshot_queue: tuple[str, ...] = ()
    revoke_reason: str = ""
    host_lease_ref: int | None = None

    def __post_init__(self) -> None:
        _require(_is_int(self.lease_id) and self.lease_id > 0, "invalid lease_id")
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        _require(isinstance(self.controller, str) and bool(self.controller.strip()), "invalid controller")
        _require(isinstance(self.kind, LeaseKind), "invalid lease kind")
        self.unit_ids = _norm_unit_ids(self.unit_ids)
        if self.kind == LeaseKind.QUEUE:
            _require(len(self.unit_ids) == 1, "queue lease must cover exactly one producer")
        _require(_is_int(self.grant_seq) and self.grant_seq > 0, "invalid grant_seq")
        _require(_is_int(self.granted_tick) and self.granted_tick >= 0, "invalid granted_tick")
        _require(_is_int(self.expires_tick) and self.expires_tick > self.granted_tick,
                 "expires_tick must exceed granted_tick")
        _require(isinstance(self.state, LeaseState), "invalid lease state")
        if self.revoke_seq is not None:
            _require(_is_int(self.revoke_seq) and self.revoke_seq > self.grant_seq,
                     "revoke_seq must exceed grant_seq")
        _require(_is_int(self.last_command_seq) and self.last_command_seq >= 0,
                 "invalid last_command_seq")
        if self.in_flight_seq is not None:
            _require(_is_int(self.in_flight_seq) and 0 < self.in_flight_seq <= self.last_command_seq,
                     "invalid in_flight_seq")
        if self.in_flight_action_id is not None:
            _require(isinstance(self.in_flight_action_id, str) and bool(self.in_flight_action_id.strip()),
                     "invalid in_flight_action_id")
        if self.in_flight_sent_tick is not None:
            _require(_is_int(self.in_flight_sent_tick) and self.in_flight_sent_tick >= self.granted_tick,
                     "invalid in_flight_sent_tick")
        _require(isinstance(self.revoke_reason, str), "invalid revoke_reason")
        if self.host_lease_ref is not None:
            _require(_is_int(self.host_lease_ref) and self.host_lease_ref > 0, "invalid host_lease_ref")
        self.pending_ack_units = _norm_unit_ids(self.pending_ack_units, allow_empty=True)
        _require(set(self.pending_ack_units).issubset(set(self.unit_ids)),
                 "pending_ack_units must be subset of lease unit_ids")
        _require(isinstance(self.in_flight_orders, dict), "in_flight_orders must be dict")
        for u, order in self.in_flight_orders.items():
            _require(_is_int(u) and u in self.unit_ids and isinstance(order, UnitOrderSpec) and order.unit_id == u,
                     "invalid in_flight_orders entry")
        _require(isinstance(self.expected_orders, dict), "expected_orders must be dict")
        for u, order in self.expected_orders.items():
            _require(_is_int(u) and u in self.unit_ids and isinstance(order, UnitOrderSpec) and order.unit_id == u,
                     "invalid expected_orders entry")
        _require(isinstance(self.expected_queues, dict), "expected_queues must be dict")
        norm_queues: dict[int, tuple[str, ...]] = {}
        for u, q in self.expected_queues.items():
            _require(_is_int(u) and u in self.unit_ids and isinstance(q, (tuple, list)),
                     "invalid expected_queues entry")
            qt = tuple(q)
            _require(all(isinstance(item, str) for item in qt), "expected_queues items must be str")
            norm_queues[u] = qt
        self.expected_queues = norm_queues
        _require(isinstance(self.cancel_snapshot_queue, (tuple, list)), "invalid cancel_snapshot_queue")
        csq = tuple(self.cancel_snapshot_queue)
        _require(all(isinstance(item, str) for item in csq), "cancel_snapshot_queue items must be str")
        self.cancel_snapshot_queue = csq

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "match_id": self.match_id,
            "seat": self.seat,
            "task_id": self.task_id,
            "controller": self.controller,
            "kind": self.kind.value,
            "unit_ids": list(self.unit_ids),
            "grant_seq": self.grant_seq,
            "granted_tick": self.granted_tick,
            "expires_tick": self.expires_tick,
            "state": self.state.value,
            "revoke_seq": self.revoke_seq,
            "last_command_seq": self.last_command_seq,
            "in_flight_seq": self.in_flight_seq,
            "in_flight_action_id": self.in_flight_action_id,
            "in_flight_sent_tick": self.in_flight_sent_tick,
            "pending_ack_units": list(self.pending_ack_units),
            "in_flight_orders": {str(k): v.to_dict() for k, v in sorted(self.in_flight_orders.items())},
            "expected_orders": {str(k): v.to_dict() for k, v in sorted(self.expected_orders.items())},
            "expected_queues": {str(k): list(v) for k, v in sorted(self.expected_queues.items())},
            "cancel_snapshot_queue": list(self.cancel_snapshot_queue),
            "revoke_reason": self.revoke_reason,
            "host_lease_ref": self.host_lease_ref,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UnitLease:
        _require(isinstance(data, dict), "UnitLease must be a dict")
        raw_if_orders = data.get("in_flight_orders", {})
        raw_exp_orders = data.get("expected_orders", {})
        raw_exp_queues = data.get("expected_queues", {})
        _require(
            isinstance(raw_if_orders, dict)
            and isinstance(raw_exp_orders, dict)
            and isinstance(raw_exp_queues, dict),
            "lease order/queue maps must be dicts",
        )

        def _parse_unit_key(key: Any) -> int:
            _require(isinstance(key, str) and key.isdigit() and str(int(key)) == key,
                     "lease map key must be canonical non-negative int string")
            return int(key)

        in_flight_orders = {_parse_unit_key(k): UnitOrderSpec.from_dict(v)
                            for k, v in raw_if_orders.items()}
        expected_orders = {_parse_unit_key(k): UnitOrderSpec.from_dict(v)
                           for k, v in raw_exp_orders.items()}
        expected_queues = {}
        for k, v in raw_exp_queues.items():
            _require(isinstance(v, list), "expected_queues value must be list")
            expected_queues[_parse_unit_key(k)] = tuple(v)
        raw_pending = data.get("pending_ack_units", ())
        raw_cancel_q = data.get("cancel_snapshot_queue", ())
        _require(isinstance(raw_pending, (list, tuple)), "pending_ack_units must be sequence")
        _require(isinstance(raw_cancel_q, (list, tuple)), "cancel_snapshot_queue must be sequence")
        return cls(
            lease_id=data["lease_id"],
            match_id=data["match_id"],
            seat=data["seat"],
            task_id=data["task_id"],
            controller=data["controller"],
            kind=LeaseKind(data["kind"]),
            unit_ids=tuple(data["unit_ids"]),
            grant_seq=data["grant_seq"],
            granted_tick=data["granted_tick"],
            expires_tick=data["expires_tick"],
            state=LeaseState(data["state"]),
            revoke_seq=data.get("revoke_seq"),
            last_command_seq=data["last_command_seq"],
            in_flight_seq=data.get("in_flight_seq"),
            in_flight_action_id=data.get("in_flight_action_id"),
            in_flight_sent_tick=data.get("in_flight_sent_tick"),
            pending_ack_units=tuple(raw_pending),
            in_flight_orders=in_flight_orders,
            expected_orders=expected_orders,
            expected_queues=expected_queues,
            cancel_snapshot_queue=tuple(raw_cancel_q),
            revoke_reason=data.get("revoke_reason", ""),
            host_lease_ref=data.get("host_lease_ref"),
        )


@dataclass(slots=True)
class TaskInstance:
    """Interruptible task instance linked to a Goal, Lease, and Current Action."""
    task_id: str
    goal_id: str
    match_id: str
    seat: int
    controller: str
    lease_kind: LeaseKind
    unit_ids: tuple[int, ...]
    state: TaskState
    plan_id: str
    plan_signature: str
    route_tag: str
    commitment_until_tick: int
    deadline_tick: int
    progress: ProgressState
    active_lease_id: int | None = None
    active_lease_grant_seq: int | None = None
    current_action: ActionIntent | None = None
    interrupt_cause: InterruptCause | None = None
    paused_tick: int | None = None
    suspended_plan_signature: str | None = None
    suspended_action_signature: str | None = None
    suspended_route_tag: str | None = None
    resume_count: int = 0
    adjust_count: int = 0
    created_tick: int = 0
    updated_tick: int = 0
    last_reason: str = ""
    last_recomparison_candidates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        _require(isinstance(self.goal_id, str) and bool(self.goal_id.strip()), "invalid goal_id")
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(isinstance(self.controller, str) and bool(self.controller.strip()), "invalid controller")
        _require(isinstance(self.lease_kind, LeaseKind), "invalid lease_kind")
        self.unit_ids = _norm_unit_ids(self.unit_ids)
        _require(isinstance(self.state, TaskState), "invalid task state")
        _require(isinstance(self.plan_id, str) and bool(self.plan_id.strip()), "invalid plan_id")
        _require(isinstance(self.plan_signature, str) and bool(self.plan_signature.strip()),
                 "invalid plan_signature")
        _require(isinstance(self.route_tag, str), "invalid route_tag")
        _require(_is_int(self.commitment_until_tick) and self.commitment_until_tick >= 0,
                 "invalid commitment_until_tick")
        _require(_is_int(self.deadline_tick) and self.deadline_tick > 0, "invalid deadline_tick")
        _require(isinstance(self.progress, ProgressState), "invalid progress")
        if self.active_lease_id is not None:
            _require(_is_int(self.active_lease_id) and self.active_lease_id > 0, "invalid active_lease_id")
        if self.active_lease_grant_seq is not None:
            _require(_is_int(self.active_lease_grant_seq) and self.active_lease_grant_seq > 0,
                     "invalid active_lease_grant_seq")
        _require((self.active_lease_id is None) == (self.active_lease_grant_seq is None),
                 "active_lease_id and active_lease_grant_seq must both be set or both None")
        if self.current_action is not None:
            _require(isinstance(self.current_action, ActionIntent), "invalid current_action")
        if self.interrupt_cause is not None:
            _require(isinstance(self.interrupt_cause, InterruptCause), "invalid interrupt_cause")
        if self.paused_tick is not None:
            _require(_is_int(self.paused_tick) and self.paused_tick >= 0, "invalid paused_tick")
        for opt_str in (self.suspended_plan_signature, self.suspended_action_signature, self.suspended_route_tag):
            if opt_str is not None:
                _require(isinstance(opt_str, str), "invalid suspended metadata string")
        _require(_is_int(self.resume_count) and self.resume_count >= 0, "invalid resume_count")
        _require(_is_int(self.adjust_count) and self.adjust_count >= 0, "invalid adjust_count")
        _require(_is_int(self.created_tick) and self.created_tick >= 0, "invalid created_tick")
        _require(_is_int(self.updated_tick) and self.updated_tick >= self.created_tick, "invalid updated_tick")
        _require(isinstance(self.last_reason, str), "invalid last_reason")
        cands = tuple(self.last_recomparison_candidates)
        _require(all(isinstance(c, str) and bool(c.strip()) for c in cands),
                 "invalid last_recomparison_candidates")
        self.last_recomparison_candidates = cands

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "goal_id": self.goal_id,
            "match_id": self.match_id,
            "seat": self.seat,
            "controller": self.controller,
            "lease_kind": self.lease_kind.value,
            "unit_ids": list(self.unit_ids),
            "state": self.state.value,
            "plan_id": self.plan_id,
            "plan_signature": self.plan_signature,
            "route_tag": self.route_tag,
            "commitment_until_tick": self.commitment_until_tick,
            "deadline_tick": self.deadline_tick,
            "progress": self.progress.to_dict(),
            "active_lease_id": self.active_lease_id,
            "active_lease_grant_seq": self.active_lease_grant_seq,
            "current_action": self.current_action.to_dict() if self.current_action else None,
            "interrupt_cause": self.interrupt_cause.to_dict() if self.interrupt_cause else None,
            "paused_tick": self.paused_tick,
            "suspended_plan_signature": self.suspended_plan_signature,
            "suspended_action_signature": self.suspended_action_signature,
            "suspended_route_tag": self.suspended_route_tag,
            "resume_count": self.resume_count,
            "adjust_count": self.adjust_count,
            "created_tick": self.created_tick,
            "updated_tick": self.updated_tick,
            "last_reason": self.last_reason,
            "last_recomparison_candidates": list(self.last_recomparison_candidates),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskInstance:
        _require(isinstance(data, dict), "TaskInstance must be a dict")
        return cls(
            task_id=data["task_id"],
            goal_id=data["goal_id"],
            match_id=data["match_id"],
            seat=data["seat"],
            controller=data["controller"],
            lease_kind=LeaseKind(data["lease_kind"]),
            unit_ids=tuple(data["unit_ids"]),
            state=TaskState(data["state"]),
            plan_id=data["plan_id"],
            plan_signature=data["plan_signature"],
            route_tag=data.get("route_tag", ""),
            commitment_until_tick=data["commitment_until_tick"],
            deadline_tick=data["deadline_tick"],
            progress=ProgressState.from_dict(data["progress"]),
            active_lease_id=data.get("active_lease_id"),
            active_lease_grant_seq=data.get("active_lease_grant_seq"),
            current_action=(ActionIntent.from_dict(data["current_action"])
                            if data.get("current_action") is not None else None),
            interrupt_cause=(InterruptCause.from_dict(data["interrupt_cause"])
                             if data.get("interrupt_cause") is not None else None),
            paused_tick=data.get("paused_tick"),
            suspended_plan_signature=data.get("suspended_plan_signature"),
            suspended_action_signature=data.get("suspended_action_signature"),
            suspended_route_tag=data.get("suspended_route_tag"),
            resume_count=data.get("resume_count", 0),
            adjust_count=data.get("adjust_count", 0),
            created_tick=data.get("created_tick", 0),
            updated_tick=data.get("updated_tick", 0),
            last_reason=data.get("last_reason", ""),
            last_recomparison_candidates=tuple(data.get("last_recomparison_candidates", ())),
        )


@dataclass(frozen=True, slots=True)
class TaskEvent:
    """Seat-scoped event that triggers re-evaluation without hardcoding reactions."""
    event_id: str
    match_id: str
    seat: int
    tick: int
    kind: EventKind
    cause_key: str
    subject_units: tuple[int, ...] = ()
    task_id: str | None = None
    goal_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(isinstance(self.event_id, str) and bool(self.event_id.strip()), "invalid event_id")
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(_is_int(self.tick) and self.tick >= 0, "invalid event tick")
        _require(isinstance(self.kind, EventKind), "invalid event kind")
        _require(isinstance(self.cause_key, str) and bool(self.cause_key.strip()), "invalid cause_key")
        object.__setattr__(self, "subject_units", _norm_unit_ids(self.subject_units, allow_empty=True))
        if self.task_id is not None:
            _require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        if self.goal_id is not None:
            _require(isinstance(self.goal_id, str) and bool(self.goal_id.strip()), "invalid goal_id")
        object.__setattr__(self, "payload", _canonical_json(dict(self.payload)))


@dataclass(frozen=True, slots=True)
class HostReceipt:
    """Authentic execution receipt reported back by an external host adapter."""
    receipt_id: str
    match_id: str
    seat: int
    tick: int
    lease_id: int
    lease_grant_seq: int
    command_seq: int
    status: ReceiptStatus
    unit_id: int | None = None
    order_verb: str = ""
    reason: str = ""
    action_id: str | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.receipt_id, str) and bool(self.receipt_id.strip()),
                 "invalid receipt_id")
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(_is_int(self.tick) and self.tick >= 0, "invalid receipt tick")
        _require(_is_int(self.lease_id) and self.lease_id > 0, "invalid lease_id")
        _require(_is_int(self.lease_grant_seq) and self.lease_grant_seq > 0,
                 "invalid lease_grant_seq")
        _require(_is_int(self.command_seq) and self.command_seq >= 0, "invalid command_seq")
        _require(isinstance(self.status, ReceiptStatus), "invalid receipt status")
        if self.unit_id is not None:
            _require(_is_int(self.unit_id) and self.unit_id >= 0, "invalid receipt unit_id")
        _require(isinstance(self.order_verb, str) and isinstance(self.reason, str),
                 "invalid receipt strings")
        if self.action_id is not None:
            _require(isinstance(self.action_id, str) and bool(self.action_id.strip()),
                     "invalid receipt action_id")


@dataclass(frozen=True, slots=True)
class OrderProposal:
    """Reference-only order intent proposed by the state machine (NOT host execution)."""
    proposal_id: str
    match_id: str
    seat: int
    task_id: str
    lease_id: int
    lease_grant_seq: int
    command_seq: int
    observed_tick: int
    orders: tuple[UnitOrderSpec, ...]
    action_id: str
    plan_id: str
    execution_stage: str = "reference_proposal_only"
    requires_host_receipt: bool = True


@dataclass(frozen=True, slots=True)
class LeaseDirective:
    """Reference-only authorization directive for a host adapter to mirror."""
    directive_kind: str  # "grant" | "revoke"
    match_id: str
    seat: int
    task_id: str
    lease_id: int
    grant_seq: int
    revoke_seq: int | None
    controller: str
    lease_kind: LeaseKind
    unit_ids: tuple[int, ...]
    ttl_ticks: int
    reason: str
    execution_stage: str = "reference_directive_only"


@dataclass(frozen=True, slots=True)
class BaseYield:
    """Explicit signal returning control to the base controller rather than forcing an action.

    ``unit_ids`` ONLY contains units that are actually released (unowned) and valid/returnable
    to the base controller. Units still awaiting host handover appear in
    ``pending_handover_unit_ids``, units owned by a competing lease in ``contended_unit_ids``,
    and missing/dead/unavailable units in ``invalid_unit_ids``.
    """
    match_id: str
    seat: int
    tick: int
    task_id: str | None
    goal_id: str | None
    lease_id: int | None
    unit_ids: tuple[int, ...]
    reason: str
    ownership_settled: bool
    pending_handover_unit_ids: tuple[int, ...] = ()
    contended_unit_ids: tuple[int, ...] = ()
    invalid_unit_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(_is_int(self.tick) and self.tick >= 0, "invalid tick")
        if self.task_id is not None:
            _require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        if self.goal_id is not None:
            _require(isinstance(self.goal_id, str) and bool(self.goal_id.strip()), "invalid goal_id")
        if self.lease_id is not None:
            _require(_is_int(self.lease_id) and self.lease_id > 0, "invalid lease_id")
        _require(isinstance(self.reason, str), "invalid reason")
        _require(isinstance(self.ownership_settled, bool), "ownership_settled must be bool")
        ret = _norm_unit_ids(self.unit_ids, allow_empty=True)
        pend = _norm_unit_ids(self.pending_handover_unit_ids, allow_empty=True)
        cont = _norm_unit_ids(self.contended_unit_ids, allow_empty=True)
        inv = _norm_unit_ids(self.invalid_unit_ids, allow_empty=True)
        all_u = (*ret, *pend, *cont, *inv)
        _require(len(set(all_u)) == len(all_u), "BaseYield unit categories must be disjoint")
        if pend or cont:
            _require(not self.ownership_settled,
                     "ownership_settled cannot be True while handover is pending or units are contended")
        object.__setattr__(self, "unit_ids", ret)
        object.__setattr__(self, "pending_handover_unit_ids", pend)
        object.__setattr__(self, "contended_unit_ids", cont)
        object.__setattr__(self, "invalid_unit_ids", inv)


@dataclass(frozen=True, slots=True)
class AuthorityRecord:
    """Verifiable monotonic authority journal entry for grants, revokes, denials, and releases."""
    seq: int
    tick: int
    match_id: str
    seat: int
    lease_id: int | None
    task_id: str | None
    action: str
    unit_ids: tuple[int, ...]
    reason: str

    def __post_init__(self) -> None:
        _require(_is_int(self.seq) and self.seq > 0, "invalid authority seq")
        _require(_is_int(self.tick) and self.tick >= 0, "invalid authority tick")
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        if self.lease_id is not None:
            _require(_is_int(self.lease_id) and self.lease_id > 0, "invalid lease_id")
        if self.task_id is not None:
            _require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        _require(isinstance(self.action, str) and self.action in AUTHORITY_ACTIONS,
                 f"invalid authority action: {self.action!r}")
        object.__setattr__(self, "unit_ids", _norm_unit_ids(self.unit_ids, allow_empty=True))
        _require(isinstance(self.reason, str), "invalid reason")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "tick": self.tick,
            "match_id": self.match_id,
            "seat": self.seat,
            "lease_id": self.lease_id,
            "task_id": self.task_id,
            "action": self.action,
            "unit_ids": list(self.unit_ids),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AuthorityRecord:
        _require(isinstance(data, dict), "AuthorityRecord must be a dict")
        _require(isinstance(data.get("unit_ids"), list), "AuthorityRecord unit_ids must be a list")
        return cls(
            seq=data["seq"],
            tick=data["tick"],
            match_id=data["match_id"],
            seat=data["seat"],
            lease_id=data.get("lease_id"),
            task_id=data.get("task_id"),
            action=data["action"],
            unit_ids=tuple(data["unit_ids"]),
            reason=data["reason"],
        )


@dataclass(frozen=True, slots=True)
class TransitionRecord:
    """Audit record for every state machine transition."""
    seq: int
    tick: int
    match_id: str
    seat: int
    kind: TransitionKind
    task_id: str | None
    lease_id: int | None
    from_state: str | None
    to_state: str | None
    reason: str
    event_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(_is_int(self.seq) and self.seq > 0, "invalid transition seq")
        _require(_is_int(self.tick) and self.tick >= 0, "invalid transition tick")
        _require(isinstance(self.match_id, str) and bool(self.match_id.strip()), "invalid match_id")
        _require(_is_int(self.seat) and self.seat >= 0, "invalid seat")
        _require(isinstance(self.kind, TransitionKind), "invalid transition kind")
        if self.task_id is not None:
            _require(isinstance(self.task_id, str) and bool(self.task_id.strip()), "invalid task_id")
        if self.lease_id is not None:
            _require(_is_int(self.lease_id) and self.lease_id > 0, "invalid lease_id")
        if self.from_state is not None:
            _require(isinstance(self.from_state, str), "invalid from_state")
        if self.to_state is not None:
            _require(isinstance(self.to_state, str), "invalid to_state")
        _require(isinstance(self.reason, str), "invalid reason")
        ev_ids = tuple(self.event_ids)
        _require(all(isinstance(e, str) and bool(e.strip()) for e in ev_ids), "invalid event_ids")
        object.__setattr__(self, "event_ids", ev_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "tick": self.tick,
            "match_id": self.match_id,
            "seat": self.seat,
            "kind": self.kind.value,
            "task_id": self.task_id,
            "lease_id": self.lease_id,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "reason": self.reason,
            "event_ids": list(self.event_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TransitionRecord:
        _require(isinstance(data, dict), "TransitionRecord must be a dict")
        raw_evs = data.get("event_ids", ())
        _require(isinstance(raw_evs, (list, tuple)), "TransitionRecord event_ids must be sequence")
        return cls(
            seq=data["seq"],
            tick=data["tick"],
            match_id=data["match_id"],
            seat=data["seat"],
            kind=TransitionKind(data["kind"]),
            task_id=data.get("task_id"),
            lease_id=data.get("lease_id"),
            from_state=data.get("from_state"),
            to_state=data.get("to_state"),
            reason=data["reason"],
            event_ids=tuple(raw_evs),
        )


@dataclass(frozen=True, slots=True)
class EvaluationContext:
    """Seat-visible-only context passed into an injectable TaskEvaluator (future V/Q/pi hook)."""
    observation: SeatObservation
    goal: Goal
    task: TaskInstance
    lease: UnitLease | None
    trigger_reason: str
    trigger_events: tuple[TaskEvent, ...]
    own_history: tuple[TransitionRecord, ...]
    interrupt_cause: InterruptCause | None
    cause_cleared: bool
    is_resume_attempt: bool
    within_commitment: bool


@dataclass(frozen=True, slots=True)
class EvaluationDecision:
    """Outcome returned by an injectable TaskEvaluator."""
    kind: DecisionKind
    candidate: PlanCandidate | None = None
    compared_plan_ids: tuple[str, ...] = ()
    interrupt_cause: InterruptCause | None = None
    commitment_ticks: int | None = None
    progress_metric: float | None = None
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(isinstance(self.kind, DecisionKind), "invalid decision kind")
        object.__setattr__(self, "compared_plan_ids", tuple(self.compared_plan_ids))
        if self.commitment_ticks is not None:
            _require(_is_int(self.commitment_ticks) and self.commitment_ticks > 0,
                     "commitment_ticks must be positive int")
        if self.progress_metric is not None:
            _require(_is_number(self.progress_metric), "progress_metric must be finite")
            object.__setattr__(self, "progress_metric", float(self.progress_metric))
        _require(isinstance(self.reason, str), "reason must be str")
        object.__setattr__(self, "metadata", _canonical_json(dict(self.metadata)))


class TaskEvaluator(Protocol):
    """Pluggable evaluation interface for future tactical weights / V / Q / pi scorers."""

    def evaluate(self, ctx: EvaluationContext) -> EvaluationDecision:
        ...


@dataclass(frozen=True, slots=True)
class TaskProposalRequest:
    """Input specification for proposing a new task instance."""
    goal_id: str
    controller: str
    unit_ids: tuple[int, ...]
    lease_kind: LeaseKind
    candidate: PlanCandidate | None
    lease_ttl_ticks: int | None = None
    commitment_ticks: int | None = None
    deadline_ticks: int | None = None
    stall_limit_ticks: int | None = None


@dataclass(frozen=True, slots=True)
class ProposalOutcome:
    """Result of proposing a task instance."""
    accepted: bool
    reason: str
    task: TaskInstance | None = None
    lease: UnitLease | None = None
    lease_directive: LeaseDirective | None = None
    order_proposal: OrderProposal | None = None
    base_yield: BaseYield | None = None


@dataclass(frozen=True, slots=True)
class StepResult:
    """Deterministic output of one TaskStateMachine.step() call."""
    match_id: str
    seat: int
    tick: int
    clock_rollback: bool
    new_match_reset: bool
    order_proposals: tuple[OrderProposal, ...]
    lease_directives: tuple[LeaseDirective, ...]
    base_yields: tuple[BaseYield, ...]
    transitions: tuple[TransitionRecord, ...]
    authority_records: tuple[AuthorityRecord, ...]
    ignored_duplicate_event_ids: tuple[str, ...]
    debounced_event_ids: tuple[str, ...]
    dropped_events: tuple[tuple[str, str], ...]
    ignored_duplicate_receipt_ids: tuple[str, ...]
    rejected_receipts: tuple[tuple[str, str], ...]
    evaluated_task_ids: tuple[str, ...]


def _expected_queue_after(before: tuple[str, ...], order: UnitOrderSpec) -> tuple[str, ...]:
    return before[1:] if order.verb == "cancel" else before + (order.item,)


def _observed_consistent(
    kind: LeaseKind,
    expected_order: UnitOrderSpec | None,
    expected_queue: tuple[str, ...] | None,
    unit: ObservedOwnUnit,
) -> bool:
    if kind == LeaseKind.QUEUE:
        if expected_queue is None:
            return True
        return (
            len(unit.queue) <= len(expected_queue)
            and expected_queue[len(expected_queue) - len(unit.queue):] == unit.queue
        )
    if expected_order is None:
        return True
    obs = unit.observed_order_spec()
    return (
        obs == expected_order
        or (expected_order.verb in ("move", "attack") and obs.verb == "idle")
        or (expected_order.verb == "assault" and obs.verb == "guard")
    )


class TaskStateMachine:
    """Seat-isolated pure reference state machine for interruptible tasks.

    Strict invariants:
    - Belongs to a single ``(match_id, seat)``; rejects cross-seat inputs.
    - Consumes only seat-visible ``SeatObservation``, own history, and real ``HostReceipt``s.
    - Events trigger re-evaluation only; never hardcodes "under attack => retreat".
    - Continuing an already-confirmed unchanged action emits zero duplicate orders.
    - Resuming a paused task requires fresh re-comparison and forbids replaying
      the suspended plan/action/route when the interrupt cause is uncleared or
      the route remains unsafe.
    - Each unit has at most one owning lease at any time, with verifiable
      monotonic grant/revoke sequence numbers; competing authorization and
      ``unknown`` receipt outcomes never preempt existing ownership.
    - Time rollback, new match, unit loss, lease expiry, control loss, and
      unknown receipts fail closed and yield cleanly to the base controller.
    """

    def __init__(
        self,
        match_id: str,
        seat: int,
        *,
        config: TaskConfig | None = None,
        evaluator: TaskEvaluator | None = None,
    ) -> None:
        _require(isinstance(match_id, str) and bool(match_id.strip()), "invalid match_id")
        _require(_is_int(seat) and seat >= 0, "invalid seat")
        self._match_id: str = match_id
        self._seat: int = seat
        self._config: TaskConfig = config or TaskConfig()
        self._evaluator: TaskEvaluator | None = evaluator

        self._match_generation: int = 1
        self._last_tick: int | None = None
        self._clock_fault: bool = False

        self._authority_seq: int = 0
        self._transition_seq: int = 0
        self._next_lease_id: int = 1
        self._next_task_id: int = 1
        self._next_proposal_id: int = 1
        self._next_action_id: int = 1

        self._goals: dict[str, Goal] = {}
        self._tasks: dict[str, TaskInstance] = {}
        self._leases: dict[int, UnitLease] = {}
        self._unit_owners: dict[int, int] = {}

        self._seen_event_ids: list[str] = []
        self._seen_event_set: set[str] = set()
        self._seen_receipt_ids: list[str] = []
        self._seen_receipt_set: set[str] = set()
        self._debounce_ticks: dict[str, int] = {}
        self._authority_journal: list[AuthorityRecord] = []
        self._transitions: list[TransitionRecord] = []

    @property
    def match_id(self) -> str:
        return self._match_id

    @property
    def seat(self) -> int:
        return self._seat

    @property
    def config(self) -> TaskConfig:
        return self._config

    @property
    def match_generation(self) -> int:
        return self._match_generation

    @property
    def last_tick(self) -> int | None:
        return self._last_tick

    @property
    def clock_fault(self) -> bool:
        return self._clock_fault

    @property
    def authority_seq(self) -> int:
        return self._authority_seq

    def goals(self) -> dict[str, Goal]:
        return dict(self._goals)

    def tasks(self) -> dict[str, TaskInstance]:
        return dict(self._tasks)

    def leases(self) -> dict[int, UnitLease]:
        return dict(self._leases)

    def get_goal(self, goal_id: str) -> Goal | None:
        return self._goals.get(goal_id)

    def get_task(self, task_id: str) -> TaskInstance | None:
        return self._tasks.get(task_id)

    def get_lease(self, lease_id: int) -> UnitLease | None:
        return self._leases.get(lease_id)

    def owner_of(self, unit_id: int) -> UnitLease | None:
        _require(_is_int(unit_id) and unit_id >= 0, "invalid unit_id")
        lease_id = self._unit_owners.get(unit_id)
        return self._leases.get(lease_id) if lease_id is not None else None

    def authority_journal(self) -> tuple[AuthorityRecord, ...]:
        return tuple(self._authority_journal)

    def transitions(self) -> tuple[TransitionRecord, ...]:
        return tuple(self._transitions)

    def _record_authority(
        self,
        *,
        tick: int,
        lease_id: int | None,
        task_id: str | None,
        action: str,
        unit_ids: tuple[int, ...],
        reason: str,
        step_sink: list[AuthorityRecord] | None = None,
    ) -> AuthorityRecord:
        self._authority_seq += 1
        rec = AuthorityRecord(
            seq=self._authority_seq,
            tick=tick,
            match_id=self._match_id,
            seat=self._seat,
            lease_id=lease_id,
            task_id=task_id,
            action=action,
            unit_ids=unit_ids,
            reason=reason,
        )
        self._authority_journal.append(rec)
        if len(self._authority_journal) > self._config.max_history_entries:
            del self._authority_journal[:-self._config.max_history_entries]
        if step_sink is not None:
            step_sink.append(rec)
        return rec

    def _record_transition(
        self,
        *,
        tick: int,
        kind: TransitionKind,
        task_id: str | None,
        lease_id: int | None,
        from_state: str | None,
        to_state: str | None,
        reason: str,
        event_ids: tuple[str, ...] = (),
        step_sink: list[TransitionRecord] | None = None,
    ) -> TransitionRecord:
        self._transition_seq += 1
        rec = TransitionRecord(
            seq=self._transition_seq,
            tick=tick,
            match_id=self._match_id,
            seat=self._seat,
            kind=kind,
            task_id=task_id,
            lease_id=lease_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason,
            event_ids=event_ids,
        )
        self._transitions.append(rec)
        if len(self._transitions) > self._config.max_history_entries:
            del self._transitions[:-self._config.max_history_entries]
        if step_sink is not None:
            step_sink.append(rec)
        return rec

    def _remember_event_id(self, event_id: str) -> None:
        self._seen_event_ids.append(event_id)
        self._seen_event_set.add(event_id)
        while len(self._seen_event_ids) > self._config.max_seen_event_ids:
            oldest = self._seen_event_ids.pop(0)
            self._seen_event_set.discard(oldest)

    def _remember_receipt_id(self, receipt_id: str) -> None:
        self._seen_receipt_ids.append(receipt_id)
        self._seen_receipt_set.add(receipt_id)
        while len(self._seen_receipt_ids) > self._config.max_seen_receipt_ids:
            oldest = self._seen_receipt_ids.pop(0)
            self._seen_receipt_set.discard(oldest)

    def _active_task_count(self) -> int:
        return sum(
            1 for t in self._tasks.values()
            if t.state in (TaskState.PROPOSED, TaskState.EXECUTING,
                           TaskState.ADJUSTING, TaskState.INTERRUPTED, TaskState.RESUMING)
        )

    def _paused_task_count(self) -> int:
        return sum(1 for t in self._tasks.values() if t.state == TaskState.PAUSED)

    def _release_lease_units(self, lease: UnitLease) -> None:
        for u in lease.unit_ids:
            if self._unit_owners.get(u) == lease.lease_id:
                del self._unit_owners[u]

    def _task_bound_to_lease(self, lease: UnitLease) -> TaskInstance | None:
        """Return the task ONLY if this exact lease and grant_seq are its active authorization."""
        task = self._tasks.get(lease.task_id)
        if (
            task is not None
            and task.active_lease_id == lease.lease_id
            and task.active_lease_grant_seq == lease.grant_seq
        ):
            return task
        return None

    def _clear_task_lease_binding(self, task: TaskInstance | None, lease: UnitLease) -> None:
        if (
            task is not None
            and task.active_lease_id == lease.lease_id
            and task.active_lease_grant_seq == lease.grant_seq
        ):
            task.active_lease_id = None
            task.active_lease_grant_seq = None

    def _advance_tick(self, tick: int) -> None:
        """Monotonically advance internal clock watermark for validated public operations."""
        self._last_tick = tick if self._last_tick is None else max(self._last_tick, tick)

    def _build_base_yield(
        self,
        *,
        tick: int,
        task_id: str | None,
        goal_id: str | None,
        lease_id: int | None,
        candidate_unit_ids: Sequence[int],
        lease_kind: LeaseKind | None,
        reason: str,
        observation: SeatObservation | None = None,
        force_unsettled: bool = False,
    ) -> BaseYield:
        """Build a BaseYield that returns ONLY actually released and valid units.

        Distinguishes:
        - ``unit_ids``: released (unowned) and currently valid/returnable to base;
        - ``pending_handover_unit_ids``: still owned by this closing lease (or unsettled fault);
        - ``contended_unit_ids``: currently owned by another lease (forbidden to yield!);
        - ``invalid_unit_ids``: missing, dead, inside, unfinished, or wrong-kind units.
        """
        own_map = {u.unit_id: u for u in observation.own_units} if observation is not None else None
        returnable: list[int] = []
        pending: list[int] = []
        contended: list[int] = []
        invalid: list[int] = []

        lease_obj = self._leases.get(lease_id) if lease_id is not None else None
        lease_still_owning = lease_obj is not None and lease_obj.state in OWNING_LEASE_STATES

        for u in _norm_unit_ids(candidate_unit_ids, allow_empty=True):
            owner_id = self._unit_owners.get(u)
            if owner_id is not None and (lease_id is None or owner_id != lease_id):
                contended.append(u)
                continue

            is_valid = True
            if own_map is not None:
                unit = own_map.get(u)
                if unit is None:
                    is_valid = False
                elif lease_kind is not None:
                    is_valid = unit.is_available_for(lease_kind)
                else:
                    is_valid = unit.hp > 0.0 and not unit.inside and unit.finished

            if not is_valid:
                invalid.append(u)
                continue

            if (owner_id is not None and owner_id == lease_id) or force_unsettled:
                pending.append(u)
            else:
                returnable.append(u)

        ownership_settled = (
            not force_unsettled
            and not lease_still_owning
            and not pending
            and not contended
        )
        return BaseYield(
            match_id=self._match_id,
            seat=self._seat,
            tick=tick,
            task_id=task_id,
            goal_id=goal_id,
            lease_id=lease_id,
            unit_ids=tuple(returnable),
            reason=reason,
            ownership_settled=ownership_settled,
            pending_handover_unit_ids=tuple(pending),
            contended_unit_ids=tuple(contended),
            invalid_unit_ids=tuple(invalid),
        )

    def _finalize_step_base_yields(
        self,
        raw_yields: Sequence[BaseYield],
        *,
        observation: SeatObservation,
    ) -> tuple[BaseYield, ...]:
        """Re-normalize same-tick BaseYield signals after all authorization changes settle.

        Ensures no returned BaseYield claims a unit is settled/yielded to base while an
        active lease owns that unit at the end of ``step()``, preserves exact disjoint
        partitions across returnable/pending/contended/invalid units, and removes
        cancelled old release-to-base signals fully superseded by a same-tick re-grant
        for the same task.
        """
        if not raw_yields:
            return ()
        finalized: list[BaseYield] = []
        for raw in raw_yields:
            candidate_units = _norm_unit_ids(
                (
                    *raw.unit_ids,
                    *raw.pending_handover_unit_ids,
                    *raw.contended_unit_ids,
                    *raw.invalid_unit_ids,
                ),
                allow_empty=True,
            )
            lease_kind: LeaseKind | None = None
            if raw.lease_id is not None and raw.lease_id in self._leases:
                lease_kind = self._leases[raw.lease_id].kind
            elif raw.task_id is not None and raw.task_id in self._tasks:
                lease_kind = self._tasks[raw.task_id].lease_kind
            elif raw.goal_id is not None and raw.goal_id in self._goals:
                lease_kind = self._goals[raw.goal_id].lease_kind

            normalized = self._build_base_yield(
                tick=raw.tick,
                task_id=raw.task_id,
                goal_id=raw.goal_id,
                lease_id=raw.lease_id,
                candidate_unit_ids=candidate_units,
                lease_kind=lease_kind,
                reason=raw.reason,
                observation=observation,
            )

            # Drop an obsolete closed-lease release signal when the exact same task
            # legally re-acquired all of its units on a fresh same-tick lease.
            if (
                raw.lease_id is not None
                and raw.lease_id in self._leases
                and self._leases[raw.lease_id].state == LeaseState.RELEASED
                and raw.reason.startswith("lease_released:")
                and raw.task_id is not None
                and not normalized.unit_ids
                and not normalized.pending_handover_unit_ids
                and not normalized.invalid_unit_ids
                and bool(normalized.contended_unit_ids)
                and all(
                    (owner := self.owner_of(u)) is not None
                    and owner.lease_id != raw.lease_id
                    and owner.task_id == raw.task_id
                    and owner.granted_tick == observation.tick
                    for u in normalized.contended_unit_ids
                )
            ):
                continue

            finalized.append(normalized)
        return tuple(finalized)

    def _begin_lease_revoke(
        self,
        lease: UnitLease,
        *,
        tick: int,
        reason: str,
        target_terminal_state: LeaseState = LeaseState.RELEASED,
        force_unknown_hold: bool = False,
        directives: list[LeaseDirective],
        yields: list[BaseYield],
        auth_sink: list[AuthorityRecord],
        trans_sink: list[TransitionRecord],
        emit_yield: bool = True,
        goal_id: str | None = None,
        observation: SeatObservation | None = None,
    ) -> bool:
        """Initiate or settle lease revocation. Returns True iff ownership is already settled."""
        if lease.state in CLOSED_LEASE_STATES:
            return True
        prev = lease.state
        lease.revoke_reason = reason
        if force_unknown_hold or lease.state == LeaseState.UNKNOWN_HOLD:
            rec = self._record_authority(
                tick=tick,
                lease_id=lease.lease_id,
                task_id=lease.task_id,
                action="unknown_hold",
                unit_ids=lease.unit_ids,
                reason=reason,
                step_sink=auth_sink,
            )
            if lease.revoke_seq is None:
                lease.revoke_seq = rec.seq
            lease.state = LeaseState.UNKNOWN_HOLD
            if prev != LeaseState.UNKNOWN_HOLD:
                self._record_transition(
                    tick=tick,
                    kind=TransitionKind.LEASE_HOLD_UNKNOWN,
                    task_id=lease.task_id,
                    lease_id=lease.lease_id,
                    from_state=prev.value,
                    to_state=LeaseState.UNKNOWN_HOLD.value,
                    reason=reason,
                    step_sink=trans_sink,
                )
                directives.append(LeaseDirective(
                    directive_kind="revoke",
                    match_id=self._match_id,
                    seat=self._seat,
                    task_id=lease.task_id,
                    lease_id=lease.lease_id,
                    grant_seq=lease.grant_seq,
                    revoke_seq=lease.revoke_seq,
                    controller=lease.controller,
                    lease_kind=lease.kind,
                    unit_ids=lease.unit_ids,
                    ttl_ticks=max(1, lease.expires_tick - lease.granted_tick),
                    reason=reason,
                ))
            if emit_yield:
                yields.append(self._build_base_yield(
                    tick=tick,
                    task_id=lease.task_id,
                    goal_id=goal_id,
                    lease_id=lease.lease_id,
                    candidate_unit_ids=lease.unit_ids,
                    lease_kind=lease.kind,
                    reason=reason,
                    observation=observation,
                ))
            return False

        needs_host_ack = self._config.require_host_release_ack or lease.in_flight_seq is not None
        if needs_host_ack:
            if lease.state != LeaseState.REVOKING:
                rec = self._record_authority(
                    tick=tick,
                    lease_id=lease.lease_id,
                    task_id=lease.task_id,
                    action="revoke",
                    unit_ids=lease.unit_ids,
                    reason=reason,
                    step_sink=auth_sink,
                )
                if lease.revoke_seq is None:
                    lease.revoke_seq = rec.seq
                lease.state = LeaseState.REVOKING
                self._record_transition(
                    tick=tick,
                    kind=TransitionKind.LEASE_REVOKE,
                    task_id=lease.task_id,
                    lease_id=lease.lease_id,
                    from_state=prev.value,
                    to_state=LeaseState.REVOKING.value,
                    reason=reason,
                    step_sink=trans_sink,
                )
                directives.append(LeaseDirective(
                    directive_kind="revoke",
                    match_id=self._match_id,
                    seat=self._seat,
                    task_id=lease.task_id,
                    lease_id=lease.lease_id,
                    grant_seq=lease.grant_seq,
                    revoke_seq=lease.revoke_seq,
                    controller=lease.controller,
                    lease_kind=lease.kind,
                    unit_ids=lease.unit_ids,
                    ttl_ticks=max(1, lease.expires_tick - lease.granted_tick),
                    reason=reason,
                ))
            if emit_yield:
                yields.append(self._build_base_yield(
                    tick=tick,
                    task_id=lease.task_id,
                    goal_id=goal_id,
                    lease_id=lease.lease_id,
                    candidate_unit_ids=lease.unit_ids,
                    lease_kind=lease.kind,
                    reason=reason,
                    observation=observation,
                ))
            return False

        action_name = {
            LeaseState.EXPIRED: "expire",
            LeaseState.INVALIDATED: "invalidate",
        }.get(target_terminal_state, "release")
        rec = self._record_authority(
            tick=tick,
            lease_id=lease.lease_id,
            task_id=lease.task_id,
            action=action_name,
            unit_ids=lease.unit_ids,
            reason=reason,
            step_sink=auth_sink,
        )
        if lease.revoke_seq is None:
            lease.revoke_seq = rec.seq
        lease.state = target_terminal_state
        self._release_lease_units(lease)
        tk = {
            LeaseState.EXPIRED: TransitionKind.LEASE_EXPIRE,
            LeaseState.INVALIDATED: TransitionKind.INVALIDATE,
        }.get(target_terminal_state, TransitionKind.LEASE_RELEASE)
        self._record_transition(
            tick=tick,
            kind=tk,
            task_id=lease.task_id,
            lease_id=lease.lease_id,
            from_state=prev.value,
            to_state=target_terminal_state.value,
            reason=reason,
            step_sink=trans_sink,
        )
        directives.append(LeaseDirective(
            directive_kind="revoke",
            match_id=self._match_id,
            seat=self._seat,
            task_id=lease.task_id,
            lease_id=lease.lease_id,
            grant_seq=lease.grant_seq,
            revoke_seq=lease.revoke_seq,
            controller=lease.controller,
            lease_kind=lease.kind,
            unit_ids=lease.unit_ids,
            ttl_ticks=max(1, lease.expires_tick - lease.granted_tick),
            reason=reason,
        ))
        if emit_yield:
            yields.append(self._build_base_yield(
                tick=tick,
                task_id=lease.task_id,
                goal_id=goal_id,
                lease_id=lease.lease_id,
                candidate_unit_ids=lease.unit_ids,
                lease_kind=lease.kind,
                reason=reason,
                observation=observation,
            ))
        return True

    def _allocate_lease(
        self,
        *,
        task_id: str,
        controller: str,
        lease_kind: LeaseKind,
        unit_ids: tuple[int, ...],
        observation: SeatObservation,
        ttl_ticks: int,
        auth_sink: list[AuthorityRecord] | None = None,
        trans_sink: list[TransitionRecord] | None = None,
    ) -> tuple[UnitLease | None, str]:
        _require(_is_int(ttl_ticks) and 0 < ttl_ticks <= self._config.max_lease_ttl_ticks,
                 "invalid lease ttl_ticks")
        if lease_kind == LeaseKind.QUEUE and len(unit_ids) != 1:
            return None, "invalid_queue_unit_count"
        if len(unit_ids) > self._config.max_units_per_task:
            return None, "capacity_exceeded:max_units_per_task"

        own_map = {u.unit_id: u for u in observation.own_units}
        for u in unit_ids:
            unit = own_map.get(u)
            if unit is None or not unit.is_available_for(lease_kind):
                self._advance_tick(observation.tick)
                self._record_authority(
                    tick=observation.tick,
                    lease_id=None,
                    task_id=task_id,
                    action="deny",
                    unit_ids=unit_ids,
                    reason=f"unit_invalid:{u}",
                    step_sink=auth_sink,
                )
                return None, f"unit_invalid:{u}"

        blocking_owner: UnitLease | None = None
        for u in unit_ids:
            owner_id = self._unit_owners.get(u)
            if owner_id is not None:
                owner = self._leases[owner_id]
                if owner.state == LeaseState.UNKNOWN_HOLD:
                    blocking_owner = owner
                    break
                if blocking_owner is None:
                    blocking_owner = owner
        if blocking_owner is not None:
            reason = ("lease_denied:unknown_hold"
                      if blocking_owner.state == LeaseState.UNKNOWN_HOLD
                      else "lease_denied:unit_already_owned")
            self._advance_tick(observation.tick)
            self._record_authority(
                tick=observation.tick,
                lease_id=blocking_owner.lease_id,
                task_id=task_id,
                action="deny",
                unit_ids=unit_ids,
                reason=reason,
                step_sink=auth_sink,
            )
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.LEASE_DENIED,
                task_id=task_id,
                lease_id=blocking_owner.lease_id,
                from_state=None,
                to_state=None,
                reason=reason,
                step_sink=trans_sink,
            )
            return None, reason

        self._advance_tick(observation.tick)
        lease_id = self._next_lease_id
        self._next_lease_id += 1
        rec = self._record_authority(
            tick=observation.tick,
            lease_id=lease_id,
            task_id=task_id,
            action="grant",
            unit_ids=unit_ids,
            reason="granted",
            step_sink=auth_sink,
        )
        expected_orders = {}
        expected_queues = {}
        for u in unit_ids:
            unit = own_map[u]
            if lease_kind == LeaseKind.QUEUE:
                expected_queues[u] = unit.queue
            else:
                expected_orders[u] = unit.observed_order_spec()
        lease = UnitLease(
            lease_id=lease_id,
            match_id=self._match_id,
            seat=self._seat,
            task_id=task_id,
            controller=controller,
            kind=lease_kind,
            unit_ids=unit_ids,
            grant_seq=rec.seq,
            granted_tick=observation.tick,
            expires_tick=observation.tick + ttl_ticks,
            state=LeaseState.ACTIVE,
            expected_orders=expected_orders,
            expected_queues=expected_queues,
        )
        self._leases[lease_id] = lease
        for u in unit_ids:
            self._unit_owners[u] = lease_id
        self._record_transition(
            tick=observation.tick,
            kind=TransitionKind.LEASE_GRANT,
            task_id=task_id,
            lease_id=lease_id,
            from_state=None,
            to_state=LeaseState.ACTIVE.value,
            reason=f"grant_seq={rec.seq}",
            step_sink=trans_sink,
        )
        return lease, ""

    def _build_proposal(
        self,
        *,
        task: TaskInstance,
        lease: UnitLease,
        candidate: PlanCandidate,
        observation: SeatObservation,
    ) -> tuple[ActionIntent, OrderProposal]:
        orders = _validate_orders_for_lease(candidate.orders, lease.kind, lease.unit_ids)
        action_id = f"act-{self._next_action_id}"
        self._next_action_id += 1
        proposal_id = f"prop-{self._next_proposal_id}"
        self._next_proposal_id += 1
        lease.last_command_seq += 1
        seq = lease.last_command_seq
        lease.in_flight_seq = seq
        lease.in_flight_action_id = action_id
        lease.in_flight_sent_tick = observation.tick
        lease.pending_ack_units = lease.unit_ids
        lease.in_flight_orders = {o.unit_id: o for o in orders}
        if lease.kind == LeaseKind.QUEUE and orders[0].verb == "cancel":
            unit = observation.own_unit(orders[0].unit_id)
            lease.cancel_snapshot_queue = unit.queue if unit is not None else ()
        else:
            lease.cancel_snapshot_queue = ()

        action = ActionIntent(
            action_id=action_id,
            plan_id=candidate.plan_id,
            plan_signature=candidate.plan_signature,
            orders=orders,
            route_tag=candidate.route_tag,
            route_safe=candidate.route_safe,
            status=ActionStatus.PROPOSED,
            proposed_tick=observation.tick,
        )
        proposal = OrderProposal(
            proposal_id=proposal_id,
            match_id=self._match_id,
            seat=self._seat,
            task_id=task.task_id,
            lease_id=lease.lease_id,
            lease_grant_seq=lease.grant_seq,
            command_seq=seq,
            observed_tick=observation.tick,
            orders=orders,
            action_id=action_id,
            plan_id=candidate.plan_id,
        )
        return action, proposal

    def reset_for_new_match(
        self,
        new_match_id: str,
        *,
        reason: str = "new_match",
    ) -> tuple[TransitionRecord, ...]:
        """Invalidate all prior match state cleanly and start a fresh match epoch."""
        _require(isinstance(new_match_id, str) and bool(new_match_id.strip()), "invalid new_match_id")
        tick = self._last_tick or 0
        out: list[TransitionRecord] = []
        for task in sorted(self._tasks.values(), key=lambda t: t.task_id):
            if task.state not in TERMINAL_TASK_STATES:
                prev = task.state
                task.state = TaskState.INVALIDATED
                task.last_reason = reason
                out.append(self._record_transition(
                    tick=tick,
                    kind=TransitionKind.INVALIDATE,
                    task_id=task.task_id,
                    lease_id=task.active_lease_id,
                    from_state=prev.value,
                    to_state=TaskState.INVALIDATED.value,
                    reason=reason,
                ))
        for lease in sorted(self._leases.values(), key=lambda l: l.lease_id):
            if lease.state in OWNING_LEASE_STATES:
                rec = self._record_authority(
                    tick=tick,
                    lease_id=lease.lease_id,
                    task_id=lease.task_id,
                    action="invalidate",
                    unit_ids=lease.unit_ids,
                    reason=reason,
                )
                if lease.revoke_seq is None:
                    lease.revoke_seq = rec.seq
                lease.state = LeaseState.INVALIDATED
                lease.revoke_reason = reason

        old_match = self._match_id
        self._match_id = new_match_id
        self._match_generation += 1
        self._last_tick = None
        self._clock_fault = False
        self._goals.clear()
        self._tasks.clear()
        self._leases.clear()
        self._unit_owners.clear()
        self._seen_event_ids.clear()
        self._seen_event_set.clear()
        self._seen_receipt_ids.clear()
        self._seen_receipt_set.clear()
        self._debounce_ticks.clear()
        self._authority_journal.clear()
        self._transitions.clear()
        self._authority_seq = 0
        self._transition_seq = 0
        self._next_lease_id = 1
        self._next_task_id = 1
        self._next_proposal_id = 1
        self._next_action_id = 1
        out.append(self._record_transition(
            tick=0,
            kind=TransitionKind.NEW_MATCH,
            task_id=None,
            lease_id=None,
            from_state=old_match,
            to_state=new_match_id,
            reason=reason,
        ))
        return tuple(out)

    def recover_clock(self, tick: int) -> None:
        """Explicitly clear a clock rollback fault once caller has verified clock integrity."""
        _require(_is_int(tick) and tick >= 0, "invalid recovery tick")
        _require(self._last_tick is None or tick >= self._last_tick,
                 "recovery tick cannot move backwards")
        self._last_tick = tick
        self._clock_fault = False

    def register_goal(self, goal: Goal) -> Goal:
        """Register a seat-scoped goal subject to seat isolation, clock, and capacity bounds."""
        _require(isinstance(goal, Goal), "expected Goal")
        _require(goal.seat == self._seat, "cross-seat goal rejected")
        _require(goal.match_id == self._match_id, "cross-match goal rejected")
        if self._clock_fault:
            _require(
                self._last_tick is not None and goal.created_tick <= self._last_tick,
                "goal created_tick cannot advance during clock_fault",
            )
        existing = self._goals.get(goal.goal_id)
        if existing is not None and existing.lease_kind != goal.lease_kind:
            _require(
                not any(t.goal_id == goal.goal_id for t in self._tasks.values()),
                "cannot change goal lease_kind while referenced by existing tasks",
            )
        active_goals = sum(1 for g in self._goals.values() if g.state == GoalState.ACTIVE)
        adds_active = goal.state == GoalState.ACTIVE and (existing is None or existing.state != GoalState.ACTIVE)
        if adds_active:
            _require(active_goals < self._config.max_goals_per_seat,
                     "capacity_exceeded:max_goals_per_seat")
        self._goals[goal.goal_id] = goal
        if goal.created_tick > 0:
            self._advance_tick(goal.created_tick)
        return goal

    def propose_task(
        self,
        request: TaskProposalRequest,
        observation: SeatObservation,
    ) -> ProposalOutcome:
        """Propose a new task instance and exclusive unit lease for a registered goal.

        Returns a reference ``OrderProposal`` and ``LeaseDirective`` when accepted,
        or a fail-closed denial / ``BaseYield`` without preempting any existing owner.
        """
        _require(isinstance(request, TaskProposalRequest), "expected TaskProposalRequest")
        _require(isinstance(observation, SeatObservation), "expected SeatObservation")
        _require(observation.seat == self._seat, "cross-seat observation rejected")
        if observation.match_id != self._match_id:
            return ProposalOutcome(accepted=False, reason="match_id_mismatch")
        if self._clock_fault or (self._last_tick is not None and observation.tick < self._last_tick):
            return ProposalOutcome(
                accepted=False,
                reason="clock_rollback_fault",
                base_yield=self._build_base_yield(
                    tick=observation.tick,
                    task_id=None,
                    goal_id=request.goal_id,
                    lease_id=None,
                    candidate_unit_ids=request.unit_ids,
                    lease_kind=request.lease_kind,
                    reason="clock_rollback_fault",
                    observation=observation,
                    force_unsettled=True,
                ),
            )
        goal = self._goals.get(request.goal_id)
        if goal is None or goal.state != GoalState.ACTIVE:
            return ProposalOutcome(accepted=False, reason="goal_not_active")
        if goal.deadline_tick is not None and observation.tick >= goal.deadline_tick:
            goal.state = GoalState.EXPIRED
            self._advance_tick(observation.tick)
            return ProposalOutcome(accepted=False, reason="goal_deadline_expired")
        if self._active_task_count() >= self._config.max_active_tasks_per_seat:
            return ProposalOutcome(accepted=False, reason="capacity_exceeded:max_active_tasks_per_seat")

        unit_ids = _norm_unit_ids(request.unit_ids)
        if request.candidate is None:
            self._advance_tick(observation.tick)
            by = self._build_base_yield(
                tick=observation.tick,
                task_id=None,
                goal_id=goal.goal_id,
                lease_id=None,
                candidate_unit_ids=unit_ids,
                lease_kind=request.lease_kind,
                reason="no_suitable_candidate",
                observation=observation,
            )
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.YIELD_TO_BASE,
                task_id=None,
                lease_id=None,
                from_state=None,
                to_state=None,
                reason="no_suitable_candidate",
            )
            return ProposalOutcome(accepted=False, reason="no_suitable_candidate", base_yield=by)

        if not request.candidate.route_safe:
            return ProposalOutcome(accepted=False, reason="candidate_route_unsafe")

        try:
            _validate_orders_for_lease(request.candidate.orders, request.lease_kind, unit_ids)
        except ValueError as exc:
            return ProposalOutcome(accepted=False, reason=f"invalid_orders:{exc}")

        ttl = (self._config.default_lease_ttl_ticks
               if request.lease_ttl_ticks is None else request.lease_ttl_ticks)
        commit = (
            request.commitment_ticks
            if request.commitment_ticks is not None
            else (request.candidate.commitment_ticks
                  if request.candidate.commitment_ticks is not None
                  else self._config.default_commitment_ticks)
        )
        deadline_delta = (self._config.default_task_deadline_ticks
                          if request.deadline_ticks is None else request.deadline_ticks)
        stall_limit = (self._config.default_stall_limit_ticks
                       if request.stall_limit_ticks is None else request.stall_limit_ticks)
        _require(_is_int(commit) and 0 < commit <= self._config.max_commitment_ticks,
                 "invalid commitment_ticks")
        _require(_is_int(deadline_delta) and 0 < deadline_delta <= self._config.max_task_duration_ticks,
                 "invalid deadline_ticks")
        _require(_is_int(stall_limit) and stall_limit > 0, "invalid stall_limit_ticks")

        task_id = f"task-{self._next_task_id}"
        lease, err = self._allocate_lease(
            task_id=task_id,
            controller=request.controller,
            lease_kind=request.lease_kind,
            unit_ids=unit_ids,
            observation=observation,
            ttl_ticks=ttl,
        )
        if lease is None:
            return ProposalOutcome(accepted=False, reason=err)

        self._next_task_id += 1
        deadline_tick = observation.tick + deadline_delta
        if goal.deadline_tick is not None:
            deadline_tick = min(deadline_tick, goal.deadline_tick)

        task = TaskInstance(
            task_id=task_id,
            goal_id=goal.goal_id,
            match_id=self._match_id,
            seat=self._seat,
            controller=request.controller,
            lease_kind=request.lease_kind,
            unit_ids=unit_ids,
            state=TaskState.PROPOSED,
            plan_id=request.candidate.plan_id,
            plan_signature=request.candidate.plan_signature,
            route_tag=request.candidate.route_tag,
            commitment_until_tick=observation.tick + commit,
            deadline_tick=deadline_tick,
            progress=ProgressState(
                metric=0.0,
                last_progress_tick=observation.tick,
                stall_limit_ticks=stall_limit,
            ),
            active_lease_id=lease.lease_id,
            active_lease_grant_seq=lease.grant_seq,
            created_tick=observation.tick,
            updated_tick=observation.tick,
            last_reason="proposed",
        )
        action, order_prop = self._build_proposal(
            task=task,
            lease=lease,
            candidate=request.candidate,
            observation=observation,
        )
        task.current_action = action
        self._tasks[task_id] = task
        self._advance_tick(observation.tick)
        self._record_transition(
            tick=observation.tick,
            kind=TransitionKind.PROPOSE,
            task_id=task_id,
            lease_id=lease.lease_id,
            from_state=None,
            to_state=TaskState.PROPOSED.value,
            reason=f"plan={request.candidate.plan_id}",
        )
        directive = LeaseDirective(
            directive_kind="grant",
            match_id=self._match_id,
            seat=self._seat,
            task_id=task_id,
            lease_id=lease.lease_id,
            grant_seq=lease.grant_seq,
            revoke_seq=None,
            controller=lease.controller,
            lease_kind=lease.kind,
            unit_ids=lease.unit_ids,
            ttl_ticks=ttl,
            reason="proposed",
        )
        return ProposalOutcome(
            accepted=True,
            reason="proposed",
            task=task,
            lease=lease,
            lease_directive=directive,
            order_proposal=order_prop,
        )

    def propose_batch(
        self,
        requests: Sequence[TaskProposalRequest],
        observation: SeatObservation,
    ) -> tuple[ProposalOutcome, ...]:
        """Resolve a batch of competing proposals deterministically without double-ownership."""
        return tuple(self.propose_task(req, observation) for req in requests)

    def request_revoke(
        self,
        lease_id: int,
        *,
        tick: int,
        reason: str = "explicit_revoke",
        grant_seq: int | None = None,
    ) -> tuple[tuple[LeaseDirective, ...], tuple[BaseYield, ...]]:
        """Explicitly initiate orderly revocation of an active lease.

        Stale, already-revoking, already-closed, wrong-generation, or outdated-tick
        revoke requests are ignored without disturbing any newer lease or resumed task.
        """
        _require(_is_int(lease_id) and lease_id in self._leases, "unknown lease_id")
        _require(_is_int(tick) and tick >= 0, "invalid tick")
        if grant_seq is not None:
            _require(_is_int(grant_seq) and grant_seq > 0, "invalid grant_seq")
        lease = self._leases[lease_id]
        if grant_seq is not None and lease.grant_seq != grant_seq:
            return (), ()
        if lease.state != LeaseState.ACTIVE:
            return (), ()
        if self._clock_fault:
            return (), ()
        if tick < lease.granted_tick:
            return (), ()
        if self._last_tick is not None and tick < self._last_tick:
            return (), ()
        self._advance_tick(tick)
        task = self._task_bound_to_lease(lease)
        directives: list[LeaseDirective] = []
        yields: list[BaseYield] = []
        auth_sink: list[AuthorityRecord] = []
        trans_sink: list[TransitionRecord] = []
        settled = self._begin_lease_revoke(
            lease,
            tick=tick,
            reason=reason,
            directives=directives,
            yields=yields,
            auth_sink=auth_sink,
            trans_sink=trans_sink,
            goal_id=task.goal_id if task else None,
        )
        if settled:
            self._clear_task_lease_binding(task, lease)
        if task is not None and task.state not in TERMINAL_TASK_STATES and task.state != TaskState.PAUSED:
            prev = task.state
            task.state = TaskState.ABANDONED
            task.updated_tick = max(task.updated_tick, tick)
            task.last_reason = reason
            self._record_transition(
                tick=tick,
                kind=TransitionKind.ABANDON,
                task_id=task.task_id,
                lease_id=lease.lease_id,
                from_state=prev.value,
                to_state=TaskState.ABANDONED.value,
                reason=reason,
                step_sink=trans_sink,
            )
        return tuple(directives), tuple(yields)

    def step(
        self,
        observation: SeatObservation,
        *,
        events: Sequence[TaskEvent] = (),
        receipts: Sequence[HostReceipt] = (),
        evaluator: TaskEvaluator | None = None,
    ) -> StepResult:
        """Advance the pure reference state machine by one seat-visible observation tick."""
        _require(isinstance(observation, SeatObservation), "expected SeatObservation")
        _require(observation.seat == self._seat, "cross-seat observation rejected")
        for ev in events:
            _require(isinstance(ev, TaskEvent), "expected TaskEvent")
            _require(ev.seat == self._seat, "cross-seat event rejected")
        for rc in receipts:
            _require(isinstance(rc, HostReceipt), "expected HostReceipt")
            _require(rc.seat == self._seat, "cross-seat receipt rejected")

        active_evaluator = evaluator if evaluator is not None else self._evaluator
        order_proposals: list[OrderProposal] = []
        lease_directives: list[LeaseDirective] = []
        base_yields: list[BaseYield] = []
        step_transitions: list[TransitionRecord] = []
        step_auth: list[AuthorityRecord] = []
        ignored_dup_events: list[str] = []
        debounced_events: list[str] = []
        dropped_events: list[tuple[str, str]] = []
        ignored_dup_receipts: list[str] = []
        rejected_receipts: list[tuple[str, str]] = []
        evaluated_task_ids: list[str] = []

        # Step 0A: New match detection
        new_match_reset = False
        if observation.match_id != self._match_id:
            reset_trans = self.reset_for_new_match(observation.match_id, reason="new_match_observed")
            step_transitions.extend(reset_trans)
            new_match_reset = True

        # Step 0B: Time rollback detection (fail-closed)
        if self._clock_fault or (self._last_tick is not None and observation.tick < self._last_tick):
            was_clock_fault = self._clock_fault
            is_backward = self._last_tick is not None and observation.tick < self._last_tick
            self._clock_fault = True
            record_tick = (
                min(observation.tick, self._last_tick)
                if self._last_tick is not None
                else observation.tick
            )
            rollback_auth_recorded = False
            for task in sorted(self._tasks.values(), key=lambda t: t.task_id):
                if task.state not in TERMINAL_TASK_STATES:
                    prev = task.state
                    task.state = TaskState.INVALIDATED
                    task.last_reason = "time_rollback"
                    self._record_transition(
                        tick=record_tick,
                        kind=TransitionKind.INVALIDATE,
                        task_id=task.task_id,
                        lease_id=task.active_lease_id,
                        from_state=prev.value,
                        to_state=TaskState.INVALIDATED.value,
                        reason="time_rollback",
                        step_sink=step_transitions,
                    )
                    if task.active_lease_id is not None:
                        lease = self._leases[task.active_lease_id]
                        will_write_auth = (
                            lease.state not in CLOSED_LEASE_STATES
                            and (
                                lease.in_flight_seq is not None
                                or lease.state == LeaseState.UNKNOWN_HOLD
                                or not self._config.require_host_release_ack
                                or lease.state != LeaseState.REVOKING
                            )
                        )
                        if will_write_auth and not rollback_auth_recorded:
                            assert self._last_tick is not None
                            self._record_authority(
                                tick=record_tick,
                                lease_id=None,
                                task_id=None,
                                action="time_rollback",
                                unit_ids=(),
                                reason=f"clock_rollback:{self._last_tick}->{observation.tick}",
                                step_sink=step_auth,
                            )
                            rollback_auth_recorded = True
                        settled = self._begin_lease_revoke(
                            lease,
                            tick=record_tick,
                            reason="time_rollback",
                            target_terminal_state=LeaseState.INVALIDATED,
                            force_unknown_hold=lease.in_flight_seq is not None,
                            directives=lease_directives,
                            yields=base_yields,
                            auth_sink=step_auth,
                            trans_sink=step_transitions,
                            goal_id=task.goal_id,
                            observation=observation,
                        )
                        if settled:
                            self._clear_task_lease_binding(task, lease)
            self._record_transition(
                tick=record_tick,
                kind=TransitionKind.TIME_ROLLBACK,
                task_id=None,
                lease_id=None,
                from_state=str(self._last_tick),
                to_state=str(observation.tick),
                reason="clock_moved_backwards" if (is_backward or not was_clock_fault) else "clock_fault_active",
                step_sink=step_transitions,
            )
            return StepResult(
                match_id=self._match_id,
                seat=self._seat,
                tick=observation.tick,
                clock_rollback=True,
                new_match_reset=new_match_reset,
                order_proposals=(),
                lease_directives=tuple(lease_directives),
                base_yields=self._finalize_step_base_yields(base_yields, observation=observation),
                transitions=tuple(step_transitions),
                authority_records=tuple(step_auth),
                ignored_duplicate_event_ids=(),
                debounced_event_ids=(),
                dropped_events=tuple((e.event_id, "time_rollback") for e in events),
                ignored_duplicate_receipt_ids=(),
                rejected_receipts=tuple((r.receipt_id, "time_rollback") for r in receipts),
                evaluated_task_ids=(),
            )

        self._last_tick = observation.tick

        # Step 1: Ingest real host receipts
        self._process_receipts(
            observation=observation,
            receipts=receipts,
            lease_directives=lease_directives,
            base_yields=base_yields,
            step_auth=step_auth,
            step_transitions=step_transitions,
            ignored_dup_receipts=ignored_dup_receipts,
            rejected_receipts=rejected_receipts,
        )

        # Step 2: Check receipt timeouts, unit validity, lease expiry, and observed control consistency
        self._reconcile_leases_and_units(
            observation=observation,
            lease_directives=lease_directives,
            base_yields=base_yields,
            step_auth=step_auth,
            step_transitions=step_transitions,
        )

        # Step 3: Check goal/task deadlines, visibility, stall, and ingest/debounce events
        task_triggers = self._collect_triggers(
            observation=observation,
            events=events,
            lease_directives=lease_directives,
            base_yields=base_yields,
            step_auth=step_auth,
            step_transitions=step_transitions,
            ignored_dup_events=ignored_dup_events,
            debounced_events=debounced_events,
            dropped_events=dropped_events,
        )

        # Step 4: Evaluate active and paused tasks via injectable evaluator
        if active_evaluator is not None:
            self._evaluate_tasks(
                observation=observation,
                evaluator=active_evaluator,
                task_triggers=task_triggers,
                order_proposals=order_proposals,
                lease_directives=lease_directives,
                base_yields=base_yields,
                step_auth=step_auth,
                step_transitions=step_transitions,
                evaluated_task_ids=evaluated_task_ids,
            )

        # Step 5: Finalize/normalize BaseYield signals against final post-step ownership
        final_base_yields = self._finalize_step_base_yields(base_yields, observation=observation)

        return StepResult(
            match_id=self._match_id,
            seat=self._seat,
            tick=observation.tick,
            clock_rollback=False,
            new_match_reset=new_match_reset,
            order_proposals=tuple(order_proposals),
            lease_directives=tuple(lease_directives),
            base_yields=final_base_yields,
            transitions=tuple(step_transitions),
            authority_records=tuple(step_auth),
            ignored_duplicate_event_ids=tuple(ignored_dup_events),
            debounced_event_ids=tuple(debounced_events),
            dropped_events=tuple(dropped_events),
            ignored_duplicate_receipt_ids=tuple(ignored_dup_receipts),
            rejected_receipts=tuple(rejected_receipts),
            evaluated_task_ids=tuple(evaluated_task_ids),
        )

    def _apply_host_revoke_pending(
        self,
        *,
        lease: UnitLease,
        task: TaskInstance | None,
        observation: SeatObservation,
        reason: str,
        base_yields: list[BaseYield],
        step_auth: list[AuthorityRecord],
        step_transitions: list[TransitionRecord],
    ) -> None:
        """Transition an ACTIVE lease into explicit REVOKING handover state on host revoke/cancel."""
        if lease.state != LeaseState.ACTIVE:
            return
        rec = self._record_authority(
            tick=observation.tick,
            lease_id=lease.lease_id,
            task_id=lease.task_id,
            action="revoke",
            unit_ids=lease.unit_ids,
            reason=reason,
            step_sink=step_auth,
        )
        if lease.revoke_seq is None:
            lease.revoke_seq = rec.seq
        lease.state = LeaseState.REVOKING
        lease.revoke_reason = reason
        self._record_transition(
            tick=observation.tick,
            kind=TransitionKind.LEASE_REVOKE,
            task_id=lease.task_id,
            lease_id=lease.lease_id,
            from_state=LeaseState.ACTIVE.value,
            to_state=LeaseState.REVOKING.value,
            reason=reason,
            step_sink=step_transitions,
        )
        if task is not None and task.state not in TERMINAL_TASK_STATES and task.state != TaskState.PAUSED:
            prev = task.state
            is_invalidation = reason in ("timeout", "actor_lost", "unit_invalid", "lease_expired")
            new_state = TaskState.INVALIDATED if is_invalidation else TaskState.OUT_OF_CONTROL
            tk = TransitionKind.INVALIDATE if is_invalidation else TransitionKind.OUT_OF_CONTROL
            task.state = new_state
            task.updated_tick = observation.tick
            task.last_reason = f"host_revoked:{reason}"
            self._record_transition(
                tick=observation.tick,
                kind=tk,
                task_id=task.task_id,
                lease_id=lease.lease_id,
                from_state=prev.value,
                to_state=new_state.value,
                reason=task.last_reason,
                step_sink=step_transitions,
            )
            base_yields.append(self._build_base_yield(
                tick=observation.tick,
                task_id=task.task_id,
                goal_id=task.goal_id,
                lease_id=lease.lease_id,
                candidate_unit_ids=lease.unit_ids,
                lease_kind=lease.kind,
                reason=task.last_reason,
                observation=observation,
            ))

    def _process_receipts(
        self,
        *,
        observation: SeatObservation,
        receipts: Sequence[HostReceipt],
        lease_directives: list[LeaseDirective],
        base_yields: list[BaseYield],
        step_auth: list[AuthorityRecord],
        step_transitions: list[TransitionRecord],
        ignored_dup_receipts: list[str],
        rejected_receipts: list[tuple[str, str]],
    ) -> None:
        for rc in receipts:
            if rc.match_id != self._match_id:
                rejected_receipts.append((rc.receipt_id, "stale_match_receipt"))
                continue
            if rc.tick > observation.tick:
                rejected_receipts.append((rc.receipt_id, "future_tick_receipt"))
                continue
            if rc.receipt_id in self._seen_receipt_set:
                ignored_dup_receipts.append(rc.receipt_id)
                continue
            self._remember_receipt_id(rc.receipt_id)

            lease = self._leases.get(rc.lease_id)
            if lease is None or lease.grant_seq != rc.lease_grant_seq:
                rejected_receipts.append((rc.receipt_id, "stale_or_unknown_lease"))
                continue
            if lease.state in CLOSED_LEASE_STATES:
                rejected_receipts.append((rc.receipt_id, "stale_closed_lease"))
                continue
            if rc.tick < lease.granted_tick:
                rejected_receipts.append((rc.receipt_id, "receipt_tick_before_lease_grant"))
                continue
            if rc.unit_id is not None and rc.unit_id not in lease.unit_ids:
                rejected_receipts.append((rc.receipt_id, "receipt_unit_not_in_lease"))
                continue

            task = self._task_bound_to_lease(lease)

            if rc.status == ReceiptStatus.ACCEPTED:
                if rc.command_seq == 0 and lease.state in (LeaseState.REVOKING, LeaseState.UNKNOWN_HOLD):
                    # Fallback guard ack from host while revoking/unknown_hold; await RELEASED to free units.
                    if rc.action_id is not None:
                        rejected_receipts.append((rc.receipt_id, "receipt_action_mismatch"))
                        continue
                    if rc.order_verb and (lease.kind != LeaseKind.SQUAD or rc.order_verb != "guard"):
                        rejected_receipts.append((rc.receipt_id, "receipt_order_verb_mismatch"))
                        continue
                    continue
                if lease.state != LeaseState.ACTIVE:
                    rejected_receipts.append((rc.receipt_id, "accepted_for_non_active_lease"))
                    continue
                if lease.in_flight_seq is None or rc.command_seq != lease.in_flight_seq:
                    # Duplicate or out-of-sequence accepted reply -> fail-closed unknown_hold!
                    if task is not None and task.current_action is not None:
                        task.current_action = task.current_action.with_status(ActionStatus.UNKNOWN)
                    if task is not None and task.state not in TERMINAL_TASK_STATES:
                        prev = task.state
                        task.state = TaskState.OUT_OF_CONTROL
                        task.updated_tick = observation.tick
                        task.last_reason = "receipt_unknown:unexpected_accepted"
                        self._record_transition(
                            tick=observation.tick,
                            kind=TransitionKind.OUT_OF_CONTROL,
                            task_id=task.task_id,
                            lease_id=lease.lease_id,
                            from_state=prev.value,
                            to_state=TaskState.OUT_OF_CONTROL.value,
                            reason=task.last_reason,
                            step_sink=step_transitions,
                        )
                    self._begin_lease_revoke(
                        lease,
                        tick=observation.tick,
                        reason="receipt_unknown:unexpected_accepted",
                        force_unknown_hold=True,
                        directives=lease_directives,
                        yields=base_yields,
                        auth_sink=step_auth,
                        trans_sink=step_transitions,
                        goal_id=task.goal_id if task else None,
                        observation=observation,
                    )
                    rejected_receipts.append((rc.receipt_id, "unexpected_accepted_seq"))
                    continue

                if lease.in_flight_sent_tick is not None and rc.tick < lease.in_flight_sent_tick:
                    rejected_receipts.append((rc.receipt_id, "receipt_tick_before_command_sent"))
                    continue
                if rc.tick >= lease.expires_tick:
                    rejected_receipts.append((rc.receipt_id, "receipt_tick_after_lease_expiry"))
                    continue
                if rc.unit_id is None:
                    rejected_receipts.append((rc.receipt_id, "receipt_missing_unit_id"))
                    continue
                expected_order = lease.in_flight_orders.get(rc.unit_id)
                if expected_order is None:
                    rejected_receipts.append((rc.receipt_id, "receipt_unit_not_in_flight"))
                    continue
                if rc.action_id is not None and rc.action_id != lease.in_flight_action_id:
                    rejected_receipts.append((rc.receipt_id, "receipt_action_mismatch"))
                    continue
                if rc.order_verb:
                    if rc.order_verb != expected_order.verb:
                        rejected_receipts.append((rc.receipt_id, "receipt_order_verb_mismatch"))
                        continue
                elif rc.action_id is None:
                    # Legacy/unproven format without order_verb or action_id: conservatively reject,
                    # never claim EXECUTING/CONFIRMED and never allow preemption.
                    rejected_receipts.append((rc.receipt_id, "unproven_receipt_missing_verb"))
                    continue

                if rc.unit_id not in lease.pending_ack_units:
                    # Duplicate ack for same unit/seq -> fail-closed!
                    if task is not None and task.current_action is not None:
                        task.current_action = task.current_action.with_status(ActionStatus.UNKNOWN)
                    if task is not None and task.state not in TERMINAL_TASK_STATES:
                        prev = task.state
                        task.state = TaskState.OUT_OF_CONTROL
                        task.updated_tick = observation.tick
                        task.last_reason = "receipt_unknown:duplicate_unit_ack"
                        self._record_transition(
                            tick=observation.tick,
                            kind=TransitionKind.OUT_OF_CONTROL,
                            task_id=task.task_id,
                            lease_id=lease.lease_id,
                            from_state=prev.value,
                            to_state=TaskState.OUT_OF_CONTROL.value,
                            reason=task.last_reason,
                            step_sink=step_transitions,
                        )
                    self._begin_lease_revoke(
                        lease,
                        tick=observation.tick,
                        reason="receipt_unknown:duplicate_unit_ack",
                        force_unknown_hold=True,
                        directives=lease_directives,
                        yields=base_yields,
                        auth_sink=step_auth,
                        trans_sink=step_transitions,
                        goal_id=task.goal_id if task else None,
                        observation=observation,
                    )
                    rejected_receipts.append((rc.receipt_id, "duplicate_unit_ack"))
                    continue
                remaining = tuple(u for u in lease.pending_ack_units if u != rc.unit_id)
                lease.pending_ack_units = remaining

                if not remaining:
                    # Full batch confirmed by authentic host receipt(s)!
                    for u, order in lease.in_flight_orders.items():
                        if lease.kind == LeaseKind.QUEUE:
                            base_q = (lease.cancel_snapshot_queue
                                      if order.verb == "cancel" and lease.cancel_snapshot_queue
                                      else lease.expected_queues.get(u, ()))
                            lease.expected_queues[u] = _expected_queue_after(base_q, order)
                        else:
                            lease.expected_orders[u] = order
                    lease.in_flight_seq = None
                    lease.in_flight_action_id = None
                    lease.in_flight_sent_tick = None
                    lease.in_flight_orders.clear()
                    lease.cancel_snapshot_queue = ()
                    if task is not None:
                        if task.current_action is not None:
                            task.current_action = task.current_action.with_status(
                                ActionStatus.CONFIRMED, confirmed_tick=rc.tick
                            )
                        if task.state in (TaskState.PROPOSED, TaskState.ADJUSTING, TaskState.RESUMING):
                            prev = task.state
                            task.state = TaskState.EXECUTING
                            task.updated_tick = observation.tick
                            task.last_reason = f"confirmed_seq={rc.command_seq}"
                            self._record_transition(
                                tick=observation.tick,
                                kind=TransitionKind.EXECUTE,
                                task_id=task.task_id,
                                lease_id=lease.lease_id,
                                from_state=prev.value,
                                to_state=TaskState.EXECUTING.value,
                                reason=task.last_reason,
                                step_sink=step_transitions,
                            )

            elif rc.status == ReceiptStatus.REJECTED:
                if rc.command_seq == 0:
                    if lease.state not in (LeaseState.REVOKING, LeaseState.UNKNOWN_HOLD):
                        rejected_receipts.append((rc.receipt_id, "stale_or_unexpected_rejected_seq"))
                        continue
                    if rc.action_id is not None:
                        rejected_receipts.append((rc.receipt_id, "receipt_action_mismatch"))
                        continue
                    if rc.order_verb and (lease.kind != LeaseKind.SQUAD or rc.order_verb != "guard"):
                        rejected_receipts.append((rc.receipt_id, "receipt_order_verb_mismatch"))
                        continue
                    continue
                if lease.in_flight_seq is None or rc.command_seq != lease.in_flight_seq:
                    rejected_receipts.append((rc.receipt_id, "stale_or_unexpected_rejected_seq"))
                    continue
                if lease.in_flight_sent_tick is not None and rc.tick < lease.in_flight_sent_tick:
                    rejected_receipts.append((rc.receipt_id, "receipt_tick_before_command_sent"))
                    continue
                if rc.action_id is not None and rc.action_id != lease.in_flight_action_id:
                    rejected_receipts.append((rc.receipt_id, "receipt_action_mismatch"))
                    continue
                if rc.unit_id is not None and rc.unit_id not in lease.in_flight_orders:
                    rejected_receipts.append((rc.receipt_id, "receipt_unit_not_in_flight"))
                    continue
                if rc.order_verb:
                    if rc.unit_id is not None:
                        if rc.order_verb != lease.in_flight_orders[rc.unit_id].verb:
                            rejected_receipts.append((rc.receipt_id, "receipt_order_verb_mismatch"))
                            continue
                    elif rc.order_verb not in {o.verb for o in lease.in_flight_orders.values()}:
                        rejected_receipts.append((rc.receipt_id, "receipt_order_verb_mismatch"))
                        continue

                lease.in_flight_seq = None
                lease.in_flight_action_id = None
                lease.in_flight_sent_tick = None
                lease.pending_ack_units = ()
                lease.in_flight_orders.clear()
                lease.cancel_snapshot_queue = ()
                reason = f"host_rejected:{rc.reason or 'rejected'}"
                if task is not None:
                    if task.current_action is not None:
                        task.current_action = task.current_action.with_status(ActionStatus.REJECTED)
                    if task.state not in TERMINAL_TASK_STATES and task.state != TaskState.PAUSED:
                        prev = task.state
                        task.state = TaskState.OUT_OF_CONTROL
                        task.updated_tick = observation.tick
                        task.last_reason = reason
                        self._record_transition(
                            tick=observation.tick,
                            kind=TransitionKind.OUT_OF_CONTROL,
                            task_id=task.task_id,
                            lease_id=lease.lease_id,
                            from_state=prev.value,
                            to_state=TaskState.OUT_OF_CONTROL.value,
                            reason=reason,
                            step_sink=step_transitions,
                        )
                settled = self._begin_lease_revoke(
                    lease,
                    tick=observation.tick,
                    reason=reason,
                    directives=lease_directives,
                    yields=base_yields,
                    auth_sink=step_auth,
                    trans_sink=step_transitions,
                    goal_id=task.goal_id if task else None,
                    observation=observation,
                )
                if settled:
                    self._clear_task_lease_binding(task, lease)

            elif rc.status == ReceiptStatus.CANCELLED:
                if rc.command_seq <= 0 or lease.in_flight_seq is None or rc.command_seq != lease.in_flight_seq:
                    rejected_receipts.append((rc.receipt_id, "stale_or_unexpected_cancelled_seq"))
                    continue
                if lease.in_flight_sent_tick is not None and rc.tick < lease.in_flight_sent_tick:
                    rejected_receipts.append((rc.receipt_id, "receipt_tick_before_command_sent"))
                    continue
                if rc.action_id is not None and rc.action_id != lease.in_flight_action_id:
                    rejected_receipts.append((rc.receipt_id, "receipt_action_mismatch"))
                    continue
                if rc.unit_id is not None and rc.unit_id not in lease.in_flight_orders:
                    rejected_receipts.append((rc.receipt_id, "receipt_unit_not_in_flight"))
                    continue
                if rc.unit_id is not None and rc.unit_id not in lease.pending_ack_units:
                    rejected_receipts.append((rc.receipt_id, "duplicate_or_unexpected_cancelled_unit"))
                    continue
                if rc.order_verb:
                    if rc.unit_id is not None:
                        if rc.order_verb != lease.in_flight_orders[rc.unit_id].verb:
                            rejected_receipts.append((rc.receipt_id, "receipt_order_verb_mismatch"))
                            continue
                    elif rc.order_verb not in {o.verb for o in lease.in_flight_orders.values()}:
                        rejected_receipts.append((rc.receipt_id, "receipt_order_verb_mismatch"))
                        continue

                cancelled_action_id = lease.in_flight_action_id
                if rc.unit_id is not None:
                    remaining = tuple(u for u in lease.pending_ack_units if u != rc.unit_id)
                else:
                    remaining = ()
                lease.pending_ack_units = remaining
                if not remaining:
                    lease.in_flight_seq = None
                    lease.in_flight_action_id = None
                    lease.in_flight_sent_tick = None
                    lease.in_flight_orders.clear()
                    lease.cancel_snapshot_queue = ()
                if (
                    task is not None
                    and task.current_action is not None
                    and task.current_action.action_id == cancelled_action_id
                ):
                    task.current_action = task.current_action.with_status(ActionStatus.CANCELLED)
                if lease.state == LeaseState.ACTIVE:
                    self._apply_host_revoke_pending(
                        lease=lease,
                        task=task,
                        observation=observation,
                        reason=rc.reason or "host_cancelled",
                        base_yields=base_yields,
                        step_auth=step_auth,
                        step_transitions=step_transitions,
                    )

            elif rc.status == ReceiptStatus.UNKNOWN:
                if rc.command_seq == 0:
                    if lease.state not in (LeaseState.REVOKING, LeaseState.UNKNOWN_HOLD):
                        rejected_receipts.append((rc.receipt_id, "stale_or_unexpected_unknown_seq"))
                        continue
                    if rc.action_id is not None:
                        rejected_receipts.append((rc.receipt_id, "receipt_action_mismatch"))
                        continue
                    if rc.order_verb and (lease.kind != LeaseKind.SQUAD or rc.order_verb != "guard"):
                        rejected_receipts.append((rc.receipt_id, "receipt_order_verb_mismatch"))
                        continue
                else:
                    if lease.in_flight_seq is not None:
                        if rc.command_seq != lease.in_flight_seq:
                            rejected_receipts.append((rc.receipt_id, "stale_or_unexpected_unknown_seq"))
                            continue
                        if lease.in_flight_sent_tick is not None and rc.tick < lease.in_flight_sent_tick:
                            rejected_receipts.append((rc.receipt_id, "receipt_tick_before_command_sent"))
                            continue
                        if rc.action_id is not None and rc.action_id != lease.in_flight_action_id:
                            rejected_receipts.append((rc.receipt_id, "receipt_action_mismatch"))
                            continue
                        if rc.unit_id is not None and rc.unit_id not in lease.in_flight_orders:
                            rejected_receipts.append((rc.receipt_id, "receipt_unit_not_in_flight"))
                            continue
                        if rc.order_verb:
                            if rc.unit_id is not None:
                                if rc.order_verb != lease.in_flight_orders[rc.unit_id].verb:
                                    rejected_receipts.append((rc.receipt_id, "receipt_order_verb_mismatch"))
                                    continue
                            elif rc.order_verb not in {o.verb for o in lease.in_flight_orders.values()}:
                                rejected_receipts.append((rc.receipt_id, "receipt_order_verb_mismatch"))
                                continue
                    elif lease.state == LeaseState.REVOKING and lease.last_command_seq > 0 and rc.command_seq == lease.last_command_seq:
                        # Escalate same-tick partially rejected batch to UNKNOWN_HOLD when another unit reply is unknown.
                        pass
                    else:
                        rejected_receipts.append((rc.receipt_id, "stale_or_unexpected_unknown_seq"))
                        continue

                lease.in_flight_seq = None
                lease.in_flight_action_id = None
                lease.in_flight_sent_tick = None
                lease.pending_ack_units = ()
                lease.in_flight_orders.clear()
                lease.cancel_snapshot_queue = ()
                reason = f"receipt_unknown:{rc.reason or 'unknown'}"
                if task is not None:
                    if rc.command_seq > 0 and task.current_action is not None:
                        task.current_action = task.current_action.with_status(ActionStatus.UNKNOWN)
                    if task.state not in TERMINAL_TASK_STATES and task.state != TaskState.PAUSED:
                        prev = task.state
                        task.state = TaskState.OUT_OF_CONTROL
                        task.updated_tick = observation.tick
                        task.last_reason = reason
                        self._record_transition(
                            tick=observation.tick,
                            kind=TransitionKind.OUT_OF_CONTROL,
                            task_id=task.task_id,
                            lease_id=lease.lease_id,
                            from_state=prev.value,
                            to_state=TaskState.OUT_OF_CONTROL.value,
                            reason=reason,
                            step_sink=step_transitions,
                        )
                self._begin_lease_revoke(
                    lease,
                    tick=observation.tick,
                    reason=reason,
                    force_unknown_hold=True,
                    directives=lease_directives,
                    yields=base_yields,
                    auth_sink=step_auth,
                    trans_sink=step_transitions,
                    goal_id=task.goal_id if task else None,
                    observation=observation,
                )

            elif rc.status == ReceiptStatus.REVOKED:
                if rc.command_seq != 0:
                    rejected_receipts.append((rc.receipt_id, "lifecycle_receipt_nonzero_seq"))
                    continue
                if rc.action_id is not None or bool(rc.order_verb):
                    rejected_receipts.append((rc.receipt_id, "lifecycle_receipt_unexpected_order_fields"))
                    continue
                self._apply_host_revoke_pending(
                    lease=lease,
                    task=task,
                    observation=observation,
                    reason=rc.reason or "host_revoked",
                    base_yields=base_yields,
                    step_auth=step_auth,
                    step_transitions=step_transitions,
                )

            elif rc.status == ReceiptStatus.RELEASED:
                if rc.command_seq != 0:
                    rejected_receipts.append((rc.receipt_id, "lifecycle_receipt_nonzero_seq"))
                    continue
                if rc.action_id is not None or bool(rc.order_verb):
                    rejected_receipts.append((rc.receipt_id, "lifecycle_receipt_unexpected_order_fields"))
                    continue
                prev_lease = lease.state
                reason = rc.reason or "released"
                rec = self._record_authority(
                    tick=observation.tick,
                    lease_id=lease.lease_id,
                    task_id=lease.task_id,
                    action="release",
                    unit_ids=lease.unit_ids,
                    reason=reason,
                    step_sink=step_auth,
                )
                if lease.revoke_seq is None:
                    lease.revoke_seq = rec.seq
                lease.state = LeaseState.RELEASED
                lease.in_flight_seq = None
                lease.in_flight_action_id = None
                lease.in_flight_sent_tick = None
                lease.pending_ack_units = ()
                lease.in_flight_orders.clear()
                lease.cancel_snapshot_queue = ()
                self._release_lease_units(lease)
                self._record_transition(
                    tick=observation.tick,
                    kind=TransitionKind.LEASE_RELEASE,
                    task_id=lease.task_id,
                    lease_id=lease.lease_id,
                    from_state=prev_lease.value,
                    to_state=LeaseState.RELEASED.value,
                    reason=reason,
                    step_sink=step_transitions,
                )
                bound_task = task
                self._clear_task_lease_binding(bound_task, lease)
                if bound_task is not None and bound_task.state not in TERMINAL_TASK_STATES and bound_task.state != TaskState.PAUSED:
                    prev_t = bound_task.state
                    new_t = TaskState.INVALIDATED if reason == "actor_lost" else TaskState.OUT_OF_CONTROL
                    tk = TransitionKind.INVALIDATE if reason == "actor_lost" else TransitionKind.OUT_OF_CONTROL
                    bound_task.state = new_t
                    bound_task.updated_tick = observation.tick
                    bound_task.last_reason = f"lease_released:{reason}"
                    self._record_transition(
                        tick=observation.tick,
                        kind=tk,
                        task_id=bound_task.task_id,
                        lease_id=lease.lease_id,
                        from_state=prev_t.value,
                        to_state=new_t.value,
                        reason=bound_task.last_reason,
                        step_sink=step_transitions,
                    )
                base_yields.append(self._build_base_yield(
                    tick=observation.tick,
                    task_id=bound_task.task_id if bound_task else lease.task_id,
                    goal_id=bound_task.goal_id if bound_task else None,
                    lease_id=lease.lease_id,
                    candidate_unit_ids=lease.unit_ids,
                    lease_kind=lease.kind,
                    reason=f"lease_released:{reason}",
                    observation=observation,
                ))

    def _reconcile_leases_and_units(
        self,
        *,
        observation: SeatObservation,
        lease_directives: list[LeaseDirective],
        base_yields: list[BaseYield],
        step_auth: list[AuthorityRecord],
        step_transitions: list[TransitionRecord],
    ) -> None:
        own_map = {u.unit_id: u for u in observation.own_units}
        for lease in sorted(self._leases.values(), key=lambda l: l.lease_id):
            if lease.state != LeaseState.ACTIVE:
                continue
            task = self._task_bound_to_lease(lease)
            goal_id = task.goal_id if task else None

            # 1. In-flight receipt timeout -> unknown_hold (fail-closed!)
            if (
                lease.in_flight_seq is not None
                and lease.in_flight_sent_tick is not None
                and observation.tick - lease.in_flight_sent_tick >= self._config.receipt_timeout_ticks
            ):
                lease.in_flight_seq = None
                lease.in_flight_action_id = None
                lease.in_flight_sent_tick = None
                lease.pending_ack_units = ()
                lease.in_flight_orders.clear()
                lease.cancel_snapshot_queue = ()
                if task is not None:
                    if task.current_action is not None:
                        task.current_action = task.current_action.with_status(ActionStatus.UNKNOWN)
                    if task.state not in TERMINAL_TASK_STATES:
                        prev = task.state
                        task.state = TaskState.OUT_OF_CONTROL
                        task.updated_tick = observation.tick
                        task.last_reason = "receipt_unknown:receipt_timeout"
                        self._record_transition(
                            tick=observation.tick,
                            kind=TransitionKind.OUT_OF_CONTROL,
                            task_id=task.task_id,
                            lease_id=lease.lease_id,
                            from_state=prev.value,
                            to_state=TaskState.OUT_OF_CONTROL.value,
                            reason=task.last_reason,
                            step_sink=step_transitions,
                        )
                self._begin_lease_revoke(
                    lease,
                    tick=observation.tick,
                    reason="receipt_unknown:receipt_timeout",
                    force_unknown_hold=True,
                    directives=lease_directives,
                    yields=base_yields,
                    auth_sink=step_auth,
                    trans_sink=step_transitions,
                    goal_id=goal_id,
                    observation=observation,
                )
                continue

            # 2. Unit validity check (atomic squad/queue retirement)
            invalid_units = [
                u for u in lease.unit_ids
                if u not in own_map or not own_map[u].is_available_for(lease.kind)
            ]
            if invalid_units:
                reason = f"unit_invalid:{','.join(str(u) for u in invalid_units)}"
                if task is not None and task.state not in TERMINAL_TASK_STATES:
                    prev = task.state
                    task.state = TaskState.INVALIDATED
                    task.updated_tick = observation.tick
                    task.last_reason = reason
                    self._record_transition(
                        tick=observation.tick,
                        kind=TransitionKind.INVALIDATE,
                        task_id=task.task_id,
                        lease_id=lease.lease_id,
                        from_state=prev.value,
                        to_state=TaskState.INVALIDATED.value,
                        reason=reason,
                        step_sink=step_transitions,
                    )
                settled = self._begin_lease_revoke(
                    lease,
                    tick=observation.tick,
                    reason=reason,
                    target_terminal_state=LeaseState.INVALIDATED,
                    directives=lease_directives,
                    yields=base_yields,
                    auth_sink=step_auth,
                    trans_sink=step_transitions,
                    goal_id=goal_id,
                    observation=observation,
                )
                if settled:
                    self._clear_task_lease_binding(task, lease)
                continue

            # 3. Lease expiration check
            if observation.tick >= lease.expires_tick:
                in_flight = lease.in_flight_seq is not None
                reason = "lease_expired_in_flight" if in_flight else "lease_expired"
                if task is not None and task.state not in TERMINAL_TASK_STATES:
                    prev = task.state
                    new_state = TaskState.OUT_OF_CONTROL if in_flight else TaskState.INVALIDATED
                    tk = TransitionKind.OUT_OF_CONTROL if in_flight else TransitionKind.INVALIDATE
                    task.state = new_state
                    task.updated_tick = observation.tick
                    task.last_reason = reason
                    self._record_transition(
                        tick=observation.tick,
                        kind=tk,
                        task_id=task.task_id,
                        lease_id=lease.lease_id,
                        from_state=prev.value,
                        to_state=new_state.value,
                        reason=reason,
                        step_sink=step_transitions,
                    )
                settled = self._begin_lease_revoke(
                    lease,
                    tick=observation.tick,
                    reason=reason,
                    target_terminal_state=LeaseState.EXPIRED,
                    force_unknown_hold=in_flight,
                    directives=lease_directives,
                    yields=base_yields,
                    auth_sink=step_auth,
                    trans_sink=step_transitions,
                    goal_id=goal_id,
                    observation=observation,
                )
                if settled:
                    self._clear_task_lease_binding(task, lease)
                continue

            # 4. Observed control consistency (external override -> control_lost)
            if lease.in_flight_seq is None:
                inconsistent_unit = None
                for u in lease.unit_ids:
                    unit = own_map[u]
                    if not _observed_consistent(
                        lease.kind,
                        lease.expected_orders.get(u),
                        lease.expected_queues.get(u),
                        unit,
                    ):
                        inconsistent_unit = u
                        break
                if inconsistent_unit is not None:
                    reason = f"control_lost:{inconsistent_unit}"
                    if task is not None and task.state not in TERMINAL_TASK_STATES:
                        prev = task.state
                        task.state = TaskState.OUT_OF_CONTROL
                        task.updated_tick = observation.tick
                        task.last_reason = reason
                        self._record_transition(
                            tick=observation.tick,
                            kind=TransitionKind.OUT_OF_CONTROL,
                            task_id=task.task_id,
                            lease_id=lease.lease_id,
                            from_state=prev.value,
                            to_state=TaskState.OUT_OF_CONTROL.value,
                            reason=reason,
                            step_sink=step_transitions,
                        )
                    settled = self._begin_lease_revoke(
                        lease,
                        tick=observation.tick,
                        reason=reason,
                        directives=lease_directives,
                        yields=base_yields,
                        auth_sink=step_auth,
                        trans_sink=step_transitions,
                        goal_id=goal_id,
                        observation=observation,
                    )
                    if settled:
                        self._clear_task_lease_binding(task, lease)
                else:
                    # Update expected state after legitimate completion (e.g., attack -> idle, head trained)
                    for u in lease.unit_ids:
                        unit = own_map[u]
                        if lease.kind == LeaseKind.QUEUE:
                            lease.expected_queues[u] = unit.queue
                        else:
                            lease.expected_orders[u] = unit.observed_order_spec()

    def _collect_triggers(
        self,
        *,
        observation: SeatObservation,
        events: Sequence[TaskEvent],
        lease_directives: list[LeaseDirective],
        base_yields: list[BaseYield],
        step_auth: list[AuthorityRecord],
        step_transitions: list[TransitionRecord],
        ignored_dup_events: list[str],
        debounced_events: list[str],
        dropped_events: list[tuple[str, str]],
    ) -> dict[str, list[TaskEvent]]:
        # Expire goals & task deadlines first
        for goal in sorted(self._goals.values(), key=lambda g: g.goal_id):
            if goal.state == GoalState.ACTIVE and goal.deadline_tick is not None and observation.tick >= goal.deadline_tick:
                goal.state = GoalState.EXPIRED

        for task in sorted(self._tasks.values(), key=lambda t: t.task_id):
            if task.state in TERMINAL_TASK_STATES:
                continue
            goal = self._goals.get(task.goal_id)
            if goal is None or goal.state == GoalState.EXPIRED or observation.tick >= task.deadline_tick:
                reason = "goal_deadline_expired" if (goal and goal.state == GoalState.EXPIRED) else "deadline_expired"
                prev = task.state
                task.state = TaskState.ABANDONED
                task.updated_tick = observation.tick
                task.last_reason = reason
                self._record_transition(
                    tick=observation.tick,
                    kind=TransitionKind.ABANDON,
                    task_id=task.task_id,
                    lease_id=task.active_lease_id,
                    from_state=prev.value,
                    to_state=TaskState.ABANDONED.value,
                    reason=reason,
                    step_sink=step_transitions,
                )
                if task.active_lease_id is not None:
                    lease = self._leases[task.active_lease_id]
                    settled = self._begin_lease_revoke(
                        lease,
                        tick=observation.tick,
                        reason=reason,
                        directives=lease_directives,
                        yields=base_yields,
                        auth_sink=step_auth,
                        trans_sink=step_transitions,
                        goal_id=task.goal_id,
                        observation=observation,
                    )
                    if settled:
                        self._clear_task_lease_binding(task, lease)
                else:
                    base_yields.append(self._build_base_yield(
                        tick=observation.tick,
                        task_id=task.task_id,
                        goal_id=task.goal_id,
                        lease_id=None,
                        candidate_unit_ids=task.unit_ids,
                        lease_kind=task.lease_kind,
                        reason=reason,
                        observation=observation,
                    ))

        # Update interrupt cause clearance flags from seat-visible observation
        for task in sorted(self._tasks.values(), key=lambda t: t.task_id):
            if task.state == TaskState.PAUSED and task.interrupt_cause is not None:
                key = task.interrupt_cause.cause_key
                if key in observation.active_hazards:
                    task.interrupt_cause = task.interrupt_cause.mark_active()
                elif key in observation.cleared_causes and not task.interrupt_cause.cleared:
                    task.interrupt_cause = task.interrupt_cause.mark_cleared(observation.tick)

        # Enforce event capacity deterministically (prioritize non-debounceable integrity events)
        incoming = list(events)
        if len(incoming) > self._config.max_events_per_tick:
            critical = [e for e in incoming if e.kind in NON_DEBOUNCEABLE_EVENTS]
            regular = [e for e in incoming if e.kind not in NON_DEBOUNCEABLE_EVENTS]
            ordered = critical + regular
            kept = ordered[:self._config.max_events_per_tick]
            for extra in ordered[self._config.max_events_per_tick:]:
                dropped_events.append((extra.event_id, "capacity_exceeded:max_events_per_tick"))
            incoming = kept

        triggers: dict[str, list[TaskEvent]] = {}

        def _accept_event(ev: TaskEvent) -> None:
            if ev.match_id != self._match_id:
                dropped_events.append((ev.event_id, "stale_match_event"))
                return
            if ev.tick > observation.tick:
                dropped_events.append((ev.event_id, "future_tick_event"))
                return
            if observation.tick - ev.tick > self._config.max_event_lag_ticks:
                dropped_events.append((ev.event_id, "stale_lag_event"))
                return
            if ev.event_id in self._seen_event_set:
                ignored_dup_events.append(ev.event_id)
                return
            self._remember_event_id(ev.event_id)

            db_key = canonical_digest({
                "kind": ev.kind.value,
                "cause_key": ev.cause_key,
                "units": list(ev.subject_units),
                "task_id": ev.task_id,
                "goal_id": ev.goal_id,
            })
            last_t = self._debounce_ticks.get(db_key)
            if (
                ev.kind not in NON_DEBOUNCEABLE_EVENTS
                and self._config.event_debounce_ticks > 0
                and last_t is not None
                and observation.tick - last_t < self._config.event_debounce_ticks
            ):
                debounced_events.append(ev.event_id)
                return
            self._debounce_ticks[db_key] = observation.tick

            if ev.kind == EventKind.TARGET_VANISHED and ev.goal_id and ev.goal_id in self._goals:
                self._goals[ev.goal_id].state = GoalState.VANISHED

            ev_lease_id = ev.payload.get("lease_id")
            ev_grant_seq = ev.payload.get("lease_grant_seq")
            matched_any = False
            filtered_by_lease = False

            for task in sorted(self._tasks.values(), key=lambda t: t.task_id):
                if task.state in TERMINAL_TASK_STATES:
                    continue
                matches = (
                    (ev.task_id is not None and ev.task_id == task.task_id)
                    or (ev.goal_id is not None and ev.goal_id == task.goal_id)
                    or (bool(ev.subject_units) and bool(set(ev.subject_units) & set(task.unit_ids)))
                    or (ev.task_id is None and ev.goal_id is None and not ev.subject_units)
                )
                if not matches:
                    continue
                if ev_lease_id is not None and task.active_lease_id != ev_lease_id:
                    filtered_by_lease = True
                    continue
                if ev_grant_seq is not None and task.active_lease_grant_seq != ev_grant_seq:
                    filtered_by_lease = True
                    continue
                if ev.kind in LEASE_LIFECYCLE_EVENTS:
                    active_lease = (
                        self._leases.get(task.active_lease_id)
                        if task.active_lease_id is not None else None
                    )
                    if active_lease is None or ev.tick < active_lease.granted_tick:
                        filtered_by_lease = True
                        continue
                matched_any = True
                if (
                    task.state == TaskState.PAUSED
                    and task.interrupt_cause is not None
                    and ev.kind in (EventKind.HAZARD_CLEARED, EventKind.ROUTE_CLEARED)
                    and ev.cause_key == task.interrupt_cause.cause_key
                    and ev.cause_key not in observation.active_hazards
                ):
                    task.interrupt_cause = task.interrupt_cause.mark_cleared(observation.tick)
                triggers.setdefault(task.task_id, []).append(ev)

            if not matched_any and filtered_by_lease:
                dropped_events.append((ev.event_id, "stale_lease_event"))

        for ev in incoming:
            _accept_event(ev)

        # Synthesize internal seat-visible triggers (target invisibility, progress stall, commitment expiry)
        vis_ids = {c.contact_id for c in observation.visible_contacts}
        for task in sorted(self._tasks.values(), key=lambda t: t.task_id):
            if task.state != TaskState.EXECUTING:
                continue
            goal = self._goals.get(task.goal_id)
            if goal is not None and goal.target_contact_id is not None and goal.target_contact_id not in vis_ids:
                _accept_event(TaskEvent(
                    event_id=f"sys:target_not_visible:{task.task_id}:{observation.tick}",
                    match_id=self._match_id,
                    seat=self._seat,
                    tick=observation.tick,
                    kind=EventKind.TARGET_NOT_VISIBLE,
                    cause_key=f"target_not_visible:{goal.target_contact_id}",
                    subject_units=task.unit_ids,
                    task_id=task.task_id,
                    goal_id=task.goal_id,
                ))
            if (
                observation.tick - task.progress.last_progress_tick >= task.progress.stall_limit_ticks
                and not task.progress.stalled
            ):
                task.progress.stalled = True
                _accept_event(TaskEvent(
                    event_id=f"sys:progress_stalled:{task.task_id}:{observation.tick}",
                    match_id=self._match_id,
                    seat=self._seat,
                    tick=observation.tick,
                    kind=EventKind.PROGRESS_STALLED,
                    cause_key=f"progress_stalled:{task.task_id}",
                    subject_units=task.unit_ids,
                    task_id=task.task_id,
                    goal_id=task.goal_id,
                ))
            if observation.tick >= task.commitment_until_tick:
                _accept_event(TaskEvent(
                    event_id=f"sys:commitment_expired:{task.task_id}:{observation.tick}",
                    match_id=self._match_id,
                    seat=self._seat,
                    tick=observation.tick,
                    kind=EventKind.COMMITMENT_EXPIRED,
                    cause_key=f"commitment_expired:{task.task_id}",
                    subject_units=task.unit_ids,
                    task_id=task.task_id,
                    goal_id=task.goal_id,
                ))

        return triggers

    def _validate_resume_legality(
        self,
        task: TaskInstance,
        goal: Goal,
        decision: EvaluationDecision,
        observation: SeatObservation,
    ) -> tuple[bool, str]:
        if task.state != TaskState.PAUSED:
            return False, "resume_blocked:not_paused"
        if goal.state != GoalState.ACTIVE:
            return False, f"resume_blocked:goal_{goal.state.value}"
        if observation.tick >= task.deadline_tick:
            return False, "resume_blocked:deadline_expired"
        if task.resume_count >= self._config.max_resumes_per_task:
            return False, "resume_blocked:max_resumes_exceeded"
        if decision.candidate is None:
            return False, "resume_blocked:missing_candidate"
        if not decision.compared_plan_ids:
            return False, "resume_blocked:missing_recomparison"
        candidate = decision.candidate
        if not candidate.route_safe:
            return False, "resume_blocked:route_still_dangerous"

        cause = task.interrupt_cause
        cause_cleared = (
            cause is None
            or (cause.cleared and cause.cause_key not in observation.active_hazards)
        )
        same_plan = (
            task.suspended_plan_signature is not None
            and candidate.plan_signature == task.suspended_plan_signature
        )
        same_action = (
            task.suspended_action_signature is not None
            and candidate.orders_signature() == task.suspended_action_signature
        )
        same_route = (
            bool(task.suspended_route_tag)
            and candidate.route_tag == task.suspended_route_tag
        )
        if not cause_cleared and (same_plan or same_action or same_route):
            return False, "resume_blocked:cause_not_cleared_old_plan_forbidden"

        try:
            _validate_orders_for_lease(candidate.orders, task.lease_kind, task.unit_ids)
        except ValueError as exc:
            return False, f"resume_blocked:invalid_orders:{exc}"
        return True, ""

    def _evaluate_tasks(
        self,
        *,
        observation: SeatObservation,
        evaluator: TaskEvaluator,
        task_triggers: dict[str, list[TaskEvent]],
        order_proposals: list[OrderProposal],
        lease_directives: list[LeaseDirective],
        base_yields: list[BaseYield],
        step_auth: list[AuthorityRecord],
        step_transitions: list[TransitionRecord],
        evaluated_task_ids: list[str],
    ) -> None:
        own_map = {u.unit_id: u for u in observation.own_units}
        for task in sorted(self._tasks.values(), key=lambda t: t.task_id):
            if task.state in TERMINAL_TASK_STATES:
                continue
            goal = self._goals.get(task.goal_id)
            if goal is None:
                continue
            events_for_task = tuple(task_triggers.get(task.task_id, ()))
            lease = self._leases.get(task.active_lease_id) if task.active_lease_id is not None else None

            if task.state == TaskState.EXECUTING:
                if lease is None or lease.state != LeaseState.ACTIVE or lease.in_flight_seq is not None:
                    continue
                action_completed = False
                if task.current_action is not None and task.current_action.status == ActionStatus.CONFIRMED:
                    if lease.kind == LeaseKind.SQUAD:
                        action_completed = all(
                            o.unit_id in own_map and (
                                (o.verb in ("move", "attack") and own_map[o.unit_id].order_verb == "idle")
                                or (o.verb == "assault" and own_map[o.unit_id].order_verb == "guard")
                            )
                            for o in task.current_action.orders
                        )
                    else:
                        action_completed = all(u in own_map and not own_map[u].queue for u in lease.unit_ids)
                within_commitment = observation.tick < task.commitment_until_tick
                if within_commitment and not events_for_task and not action_completed:
                    continue

                trigger_reason = (
                    events_for_task[0].kind.value
                    if events_for_task
                    else ("action_completed" if action_completed else "commitment_expired")
                )
                ctx = EvaluationContext(
                    observation=observation,
                    goal=goal,
                    task=task,
                    lease=lease,
                    trigger_reason=trigger_reason,
                    trigger_events=events_for_task,
                    own_history=tuple(
                        t for t in self._transitions
                        if t.task_id == task.task_id and t.seat == self._seat and t.match_id == self._match_id
                    ),
                    interrupt_cause=task.interrupt_cause,
                    cause_cleared=True,
                    is_resume_attempt=False,
                    within_commitment=within_commitment,
                )
                decision = evaluator.evaluate(ctx)
                evaluated_task_ids.append(task.task_id)
                self._apply_executing_decision(
                    task=task,
                    goal=goal,
                    lease=lease,
                    decision=decision,
                    observation=observation,
                    trigger_events=events_for_task,
                    order_proposals=order_proposals,
                    lease_directives=lease_directives,
                    base_yields=base_yields,
                    step_auth=step_auth,
                    step_transitions=step_transitions,
                )

            elif task.state == TaskState.PAUSED:
                cause = task.interrupt_cause
                cause_cleared = (
                    cause is None
                    or (cause.cleared and cause.cause_key not in observation.active_hazards)
                )
                pause_aged = (
                    task.paused_tick is not None
                    and observation.tick - task.paused_tick >= self._config.max_pause_duration_ticks
                )
                if not events_for_task and not cause_cleared and not pause_aged:
                    continue
                trigger_reason = (
                    events_for_task[0].kind.value
                    if events_for_task
                    else ("pause_duration_exceeded" if pause_aged else "cause_cleared")
                )
                ctx = EvaluationContext(
                    observation=observation,
                    goal=goal,
                    task=task,
                    lease=lease,
                    trigger_reason=trigger_reason,
                    trigger_events=events_for_task,
                    own_history=tuple(
                        t for t in self._transitions
                        if t.task_id == task.task_id and t.seat == self._seat and t.match_id == self._match_id
                    ),
                    interrupt_cause=cause,
                    cause_cleared=cause_cleared,
                    is_resume_attempt=True,
                    within_commitment=False,
                )
                decision = evaluator.evaluate(ctx)
                evaluated_task_ids.append(task.task_id)
                self._apply_paused_decision(
                    task=task,
                    goal=goal,
                    decision=decision,
                    observation=observation,
                    trigger_events=events_for_task,
                    order_proposals=order_proposals,
                    lease_directives=lease_directives,
                    base_yields=base_yields,
                    step_auth=step_auth,
                    step_transitions=step_transitions,
                )

    def _update_progress(self, task: TaskInstance, metric: float | None, tick: int) -> None:
        if metric is None:
            return
        task.progress.updates += 1
        if metric > task.progress.metric + self._config.progress_epsilon:
            task.progress.metric = metric
            task.progress.last_progress_tick = tick
            task.progress.stalled = False

    def _apply_executing_decision(
        self,
        *,
        task: TaskInstance,
        goal: Goal,
        lease: UnitLease,
        decision: EvaluationDecision,
        observation: SeatObservation,
        trigger_events: tuple[TaskEvent, ...],
        order_proposals: list[OrderProposal],
        lease_directives: list[LeaseDirective],
        base_yields: list[BaseYield],
        step_auth: list[AuthorityRecord],
        step_transitions: list[TransitionRecord],
    ) -> None:
        self._update_progress(task, decision.progress_metric, observation.tick)
        event_ids = tuple(e.event_id for e in trigger_events)

        if decision.kind == DecisionKind.CONTINUE:
            # Continue original plan: ZERO duplicate order emitted!
            if observation.tick >= task.commitment_until_tick:
                commit = decision.commitment_ticks or self._config.default_commitment_ticks
                commit = min(commit, self._config.max_commitment_ticks)
                task.commitment_until_tick = observation.tick + commit
            task.updated_tick = observation.tick
            task.last_reason = decision.reason or "continue_no_op"
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.CONTINUE,
                task_id=task.task_id,
                lease_id=lease.lease_id,
                from_state=TaskState.EXECUTING.value,
                to_state=TaskState.EXECUTING.value,
                reason=task.last_reason,
                event_ids=event_ids,
                step_sink=step_transitions,
            )
            return

        if decision.kind == DecisionKind.ADJUST:
            _require(decision.candidate is not None, "ADJUST decision requires candidate")
            candidate = decision.candidate
            if not candidate.route_safe:
                self._record_transition(
                    tick=observation.tick,
                    kind=TransitionKind.CONTINUE,
                    task_id=task.task_id,
                    lease_id=lease.lease_id,
                    from_state=TaskState.EXECUTING.value,
                    to_state=TaskState.EXECUTING.value,
                    reason="adjust_rejected:unsafe_route",
                    event_ids=event_ids,
                    step_sink=step_transitions,
                )
                return
            orders = _validate_orders_for_lease(candidate.orders, lease.kind, lease.unit_ids)
            # Idempotency guard: if adjusted orders are identical to active confirmed action, do NOT re-issue!
            if (
                task.current_action is not None
                and task.current_action.status == ActionStatus.CONFIRMED
                and task.current_action.signature() == candidate.orders_signature()
            ):
                own_map = {u.unit_id: u for u in observation.own_units}
                still_active = all(
                    u in own_map and (
                        (lease.kind == LeaseKind.SQUAD and own_map[u].observed_order_spec() == o)
                        or (lease.kind == LeaseKind.QUEUE and bool(own_map[u].queue))
                    )
                    for o in orders for u in (o.unit_id,)
                )
                if still_active:
                    task.updated_tick = observation.tick
                    task.last_reason = "continue_identical_action_no_reissue"
                    self._record_transition(
                        tick=observation.tick,
                        kind=TransitionKind.CONTINUE,
                        task_id=task.task_id,
                        lease_id=lease.lease_id,
                        from_state=TaskState.EXECUTING.value,
                        to_state=TaskState.EXECUTING.value,
                        reason=task.last_reason,
                        event_ids=event_ids,
                        step_sink=step_transitions,
                    )
                    return

            if task.current_action is not None:
                task.current_action = task.current_action.with_status(ActionStatus.SUPERSEDED)
            action, prop = self._build_proposal(
                task=task, lease=lease, candidate=candidate, observation=observation
            )
            task.current_action = action
            task.plan_id = candidate.plan_id
            task.plan_signature = candidate.plan_signature
            task.route_tag = candidate.route_tag
            task.adjust_count += 1
            commit = decision.commitment_ticks or candidate.commitment_ticks or self._config.default_commitment_ticks
            task.commitment_until_tick = observation.tick + min(commit, self._config.max_commitment_ticks)
            prev = task.state
            task.state = TaskState.ADJUSTING
            task.updated_tick = observation.tick
            task.last_reason = decision.reason or f"adjust:{candidate.plan_id}"
            order_proposals.append(prop)
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.ADJUST,
                task_id=task.task_id,
                lease_id=lease.lease_id,
                from_state=prev.value,
                to_state=TaskState.ADJUSTING.value,
                reason=task.last_reason,
                event_ids=event_ids,
                step_sink=step_transitions,
            )
            return

        if decision.kind == DecisionKind.INTERRUPT_PAUSE:
            cause = decision.interrupt_cause
            if cause is None:
                first_ev = trigger_events[0] if trigger_events else None
                cause = InterruptCause(
                    cause_key=first_ev.cause_key if first_ev else f"interrupt:{task.task_id}",
                    event_kind=first_ev.kind if first_ev else EventKind.PAUSE_REQUESTED,
                    event_id=first_ev.event_id if first_ev else f"sys:pause:{task.task_id}:{observation.tick}",
                    detected_tick=observation.tick,
                    summary=decision.reason or "interrupted",
                    hazardous_route_tag=task.route_tag,
                )
            _require(cause.detected_tick <= observation.tick,
                     "interrupt_cause detected_tick exceeds observation tick")
            if cause.cleared_tick is not None:
                _require(cause.cleared_tick <= observation.tick,
                         "interrupt_cause cleared_tick exceeds observation tick")
            prev = task.state
            task.state = TaskState.INTERRUPTED
            task.interrupt_cause = cause
            task.updated_tick = observation.tick
            task.last_reason = decision.reason or f"interrupted:{cause.cause_key}"
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.INTERRUPT,
                task_id=task.task_id,
                lease_id=lease.lease_id,
                from_state=prev.value,
                to_state=TaskState.INTERRUPTED.value,
                reason=task.last_reason,
                event_ids=event_ids,
                step_sink=step_transitions,
            )

            # Enforce paused-task capacity bound (fail-closed to ABANDONED if saturated)
            if self._paused_task_count() >= self._config.max_paused_tasks_per_seat:
                task.state = TaskState.ABANDONED
                task.last_reason = "capacity_exceeded:max_paused_tasks_per_seat"
                self._record_transition(
                    tick=observation.tick,
                    kind=TransitionKind.ABANDON,
                    task_id=task.task_id,
                    lease_id=lease.lease_id,
                    from_state=TaskState.INTERRUPTED.value,
                    to_state=TaskState.ABANDONED.value,
                    reason=task.last_reason,
                    event_ids=event_ids,
                    step_sink=step_transitions,
                )
                settled = self._begin_lease_revoke(
                    lease,
                    tick=observation.tick,
                    reason=task.last_reason,
                    directives=lease_directives,
                    yields=base_yields,
                    auth_sink=step_auth,
                    trans_sink=step_transitions,
                    goal_id=goal.goal_id,
                    observation=observation,
                )
                if settled:
                    self._clear_task_lease_binding(task, lease)
                return

            task.suspended_plan_signature = task.plan_signature
            task.suspended_action_signature = (
                task.current_action.signature() if task.current_action is not None else None
            )
            task.suspended_route_tag = task.route_tag
            task.paused_tick = observation.tick
            task.state = TaskState.PAUSED
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.PAUSE,
                task_id=task.task_id,
                lease_id=lease.lease_id,
                from_state=TaskState.INTERRUPTED.value,
                to_state=TaskState.PAUSED.value,
                reason=f"paused:{cause.cause_key}",
                event_ids=event_ids,
                step_sink=step_transitions,
            )
            settled = self._begin_lease_revoke(
                lease,
                tick=observation.tick,
                reason=f"paused:{cause.cause_key}",
                directives=lease_directives,
                yields=base_yields,
                auth_sink=step_auth,
                trans_sink=step_transitions,
                goal_id=goal.goal_id,
                observation=observation,
            )
            if settled:
                self._clear_task_lease_binding(task, lease)
            return

        if decision.kind == DecisionKind.COMPLETE:
            prev = task.state
            task.state = TaskState.COMPLETED
            if task.current_action is not None:
                task.current_action = task.current_action.with_status(ActionStatus.COMPLETED)
            task.updated_tick = observation.tick
            task.last_reason = decision.reason or "completed"
            goal.state = GoalState.SATISFIED
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.COMPLETE,
                task_id=task.task_id,
                lease_id=lease.lease_id,
                from_state=prev.value,
                to_state=TaskState.COMPLETED.value,
                reason=task.last_reason,
                event_ids=event_ids,
                step_sink=step_transitions,
            )
            settled = self._begin_lease_revoke(
                lease,
                tick=observation.tick,
                reason=task.last_reason,
                directives=lease_directives,
                yields=base_yields,
                auth_sink=step_auth,
                trans_sink=step_transitions,
                emit_yield=False,
                goal_id=goal.goal_id,
                observation=observation,
            )
            if settled:
                self._clear_task_lease_binding(task, lease)
            return

        if decision.kind in (DecisionKind.ABANDON, DecisionKind.YIELD_TO_BASE):
            prev = task.state
            is_yield = decision.kind == DecisionKind.YIELD_TO_BASE
            reason = (
                f"no_suitable_candidate:{decision.reason}" if is_yield and decision.reason
                else ("no_suitable_candidate" if is_yield else (decision.reason or "abandoned"))
            )
            task.state = TaskState.ABANDONED
            task.updated_tick = observation.tick
            task.last_reason = reason
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.YIELD_TO_BASE if is_yield else TransitionKind.ABANDON,
                task_id=task.task_id,
                lease_id=lease.lease_id,
                from_state=prev.value,
                to_state=TaskState.ABANDONED.value,
                reason=reason,
                event_ids=event_ids,
                step_sink=step_transitions,
            )
            settled = self._begin_lease_revoke(
                lease,
                tick=observation.tick,
                reason=reason,
                directives=lease_directives,
                yields=base_yields,
                auth_sink=step_auth,
                trans_sink=step_transitions,
                goal_id=goal.goal_id,
                observation=observation,
            )
            if settled:
                self._clear_task_lease_binding(task, lease)
            return

        raise ValueError(f"unsupported decision {decision.kind.value} for EXECUTING task")

    def _apply_paused_decision(
        self,
        *,
        task: TaskInstance,
        goal: Goal,
        decision: EvaluationDecision,
        observation: SeatObservation,
        trigger_events: tuple[TaskEvent, ...],
        order_proposals: list[OrderProposal],
        lease_directives: list[LeaseDirective],
        base_yields: list[BaseYield],
        step_auth: list[AuthorityRecord],
        step_transitions: list[TransitionRecord],
    ) -> None:
        event_ids = tuple(e.event_id for e in trigger_events)

        if decision.kind == DecisionKind.CONTINUE:
            task.updated_tick = observation.tick
            task.last_reason = decision.reason or "remain_paused"
            return

        if decision.kind in (DecisionKind.ABANDON, DecisionKind.YIELD_TO_BASE):
            is_yield = decision.kind == DecisionKind.YIELD_TO_BASE
            reason = (
                f"no_suitable_candidate:{decision.reason}" if is_yield and decision.reason
                else ("no_suitable_candidate" if is_yield else (decision.reason or "abandoned_from_pause"))
            )
            task.state = TaskState.ABANDONED
            task.updated_tick = observation.tick
            task.last_reason = reason
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.YIELD_TO_BASE if is_yield else TransitionKind.ABANDON,
                task_id=task.task_id,
                lease_id=task.active_lease_id,
                from_state=TaskState.PAUSED.value,
                to_state=TaskState.ABANDONED.value,
                reason=reason,
                event_ids=event_ids,
                step_sink=step_transitions,
            )
            if task.active_lease_id is not None:
                lease = self._leases[task.active_lease_id]
                settled = self._begin_lease_revoke(
                    lease,
                    tick=observation.tick,
                    reason=reason,
                    directives=lease_directives,
                    yields=base_yields,
                    auth_sink=step_auth,
                    trans_sink=step_transitions,
                    goal_id=goal.goal_id,
                    observation=observation,
                )
                if settled:
                    self._clear_task_lease_binding(task, lease)
            else:
                base_yields.append(self._build_base_yield(
                    tick=observation.tick,
                    task_id=task.task_id,
                    goal_id=goal.goal_id,
                    lease_id=None,
                    candidate_unit_ids=task.unit_ids,
                    lease_kind=task.lease_kind,
                    reason=reason,
                    observation=observation,
                ))
            return

        if decision.kind == DecisionKind.COMPLETE:
            task.state = TaskState.COMPLETED
            task.updated_tick = observation.tick
            task.last_reason = decision.reason or "completed_while_paused"
            goal.state = GoalState.SATISFIED
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.COMPLETE,
                task_id=task.task_id,
                lease_id=task.active_lease_id,
                from_state=TaskState.PAUSED.value,
                to_state=TaskState.COMPLETED.value,
                reason=task.last_reason,
                event_ids=event_ids,
                step_sink=step_transitions,
            )
            return

        if decision.kind == DecisionKind.RESUME:
            legal, block_reason = self._validate_resume_legality(task, goal, decision, observation)
            if not legal:
                task.updated_tick = observation.tick
                task.last_reason = block_reason
                self._record_transition(
                    tick=observation.tick,
                    kind=TransitionKind.RESUME_BLOCKED,
                    task_id=task.task_id,
                    lease_id=task.active_lease_id,
                    from_state=TaskState.PAUSED.value,
                    to_state=TaskState.PAUSED.value,
                    reason=block_reason,
                    event_ids=event_ids,
                    step_sink=step_transitions,
                )
                return

            if self._active_task_count() >= self._config.max_active_tasks_per_seat:
                self._record_transition(
                    tick=observation.tick,
                    kind=TransitionKind.RESUME_BLOCKED,
                    task_id=task.task_id,
                    lease_id=task.active_lease_id,
                    from_state=TaskState.PAUSED.value,
                    to_state=TaskState.PAUSED.value,
                    reason="capacity_exceeded:max_active_tasks_per_seat",
                    event_ids=event_ids,
                    step_sink=step_transitions,
                )
                return

            ttl = self._config.default_lease_ttl_ticks
            lease, err = self._allocate_lease(
                task_id=task.task_id,
                controller=task.controller,
                lease_kind=task.lease_kind,
                unit_ids=task.unit_ids,
                observation=observation,
                ttl_ticks=ttl,
                auth_sink=step_auth,
                trans_sink=step_transitions,
            )
            if lease is None:
                if err.startswith("unit_invalid:"):
                    task.state = TaskState.INVALIDATED
                    task.updated_tick = observation.tick
                    task.last_reason = err
                    self._record_transition(
                        tick=observation.tick,
                        kind=TransitionKind.INVALIDATE,
                        task_id=task.task_id,
                        lease_id=task.active_lease_id,
                        from_state=TaskState.PAUSED.value,
                        to_state=TaskState.INVALIDATED.value,
                        reason=err,
                        event_ids=event_ids,
                        step_sink=step_transitions,
                    )
                    base_yields.append(self._build_base_yield(
                        tick=observation.tick,
                        task_id=task.task_id,
                        goal_id=goal.goal_id,
                        lease_id=task.active_lease_id,
                        candidate_unit_ids=task.unit_ids,
                        lease_kind=task.lease_kind,
                        reason=err,
                        observation=observation,
                    ))
                else:
                    task.updated_tick = observation.tick
                    task.last_reason = err
                    self._record_transition(
                        tick=observation.tick,
                        kind=TransitionKind.RESUME_BLOCKED,
                        task_id=task.task_id,
                        lease_id=task.active_lease_id,
                        from_state=TaskState.PAUSED.value,
                        to_state=TaskState.PAUSED.value,
                        reason=err,
                        event_ids=event_ids,
                        step_sink=step_transitions,
                    )
                return

            candidate = decision.candidate
            assert candidate is not None
            action, prop = self._build_proposal(
                task=task, lease=lease, candidate=candidate, observation=observation
            )
            task.active_lease_id = lease.lease_id
            task.active_lease_grant_seq = lease.grant_seq
            task.current_action = action
            task.plan_id = candidate.plan_id
            task.plan_signature = candidate.plan_signature
            task.route_tag = candidate.route_tag
            task.resume_count += 1
            task.paused_tick = None
            task.interrupt_cause = None
            task.last_recomparison_candidates = decision.compared_plan_ids
            commit = decision.commitment_ticks or candidate.commitment_ticks or self._config.default_commitment_ticks
            task.commitment_until_tick = observation.tick + min(commit, self._config.max_commitment_ticks)
            task.progress.last_progress_tick = observation.tick
            task.progress.stalled = False
            task.state = TaskState.RESUMING
            task.updated_tick = observation.tick
            task.last_reason = decision.reason or f"resumed:{candidate.plan_id}"
            order_proposals.append(prop)
            lease_directives.append(LeaseDirective(
                directive_kind="grant",
                match_id=self._match_id,
                seat=self._seat,
                task_id=task.task_id,
                lease_id=lease.lease_id,
                grant_seq=lease.grant_seq,
                revoke_seq=None,
                controller=lease.controller,
                lease_kind=lease.kind,
                unit_ids=lease.unit_ids,
                ttl_ticks=ttl,
                reason=task.last_reason,
            ))
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.RESUME,
                task_id=task.task_id,
                lease_id=lease.lease_id,
                from_state=TaskState.PAUSED.value,
                to_state=TaskState.RESUMING.value,
                reason=task.last_reason,
                event_ids=event_ids,
                step_sink=step_transitions,
            )
            return

        raise ValueError(f"unsupported decision {decision.kind.value} for PAUSED task")

    def to_dict(self) -> dict[str, Any]:
        """Serialize full machine state into a versioned canonical dict with a SHA-256 byte digest.

        Note: ``sha256`` checks canonical byte integrity only; it is NOT cryptographic source
        authentication. Callers restoring snapshots from untrusted storage must authenticate
        provenance outside this pure reference model, and ``from_dict`` independently verifies
        all structural, referential, ownership, generation, seat, and temporal invariants.
        """
        body = {
            "match_id": self._match_id,
            "seat": self._seat,
            "match_generation": self._match_generation,
            "last_tick": self._last_tick,
            "clock_fault": self._clock_fault,
            "authority_seq": self._authority_seq,
            "transition_seq": self._transition_seq,
            "next_lease_id": self._next_lease_id,
            "next_task_id": self._next_task_id,
            "next_proposal_id": self._next_proposal_id,
            "next_action_id": self._next_action_id,
            "config": self._config.to_dict(),
            "goals": [g.to_dict() for _, g in sorted(self._goals.items())],
            "tasks": [t.to_dict() for _, t in sorted(self._tasks.items())],
            "leases": [l.to_dict() for _, l in sorted(self._leases.items())],
            "unit_owners": [[u, lid] for u, lid in sorted(self._unit_owners.items())],
            "seen_event_ids": list(self._seen_event_ids),
            "seen_receipt_ids": list(self._seen_receipt_ids),
            "debounce_ticks": dict(sorted(self._debounce_ticks.items())),
            "authority_journal": [a.to_dict() for a in self._authority_journal],
            "transitions": [t.to_dict() for t in self._transitions],
        }
        return {
            "schema": SCHEMA_VERSION,
            "body": body,
            "sha256": canonical_digest(body),
        }

    def state_digest(self) -> str:
        return self.to_dict()["sha256"]

    def to_json(self) -> str:
        return canonical_encode(self.to_dict()).decode("utf-8")

    @classmethod
    def _validate_transition_states(cls, tr: TransitionRecord, machine: TaskStateMachine) -> None:
        k = tr.kind
        if k == TransitionKind.PROPOSE:
            _require(tr.from_state is None and tr.to_state == TaskState.PROPOSED.value,
                     "invalid PROPOSE transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "PROPOSE transition requires valid task and lease")
        elif k == TransitionKind.EXECUTE:
            _require(tr.from_state in (TaskState.PROPOSED.value, TaskState.ADJUSTING.value, TaskState.RESUMING.value)
                     and tr.to_state == TaskState.EXECUTING.value,
                     "invalid EXECUTE transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "EXECUTE transition requires valid task and lease")
        elif k == TransitionKind.CONTINUE:
            _require(tr.from_state == TaskState.EXECUTING.value and tr.to_state == TaskState.EXECUTING.value,
                     "invalid CONTINUE transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "CONTINUE transition requires valid task and lease")
        elif k == TransitionKind.ADJUST:
            _require(tr.from_state == TaskState.EXECUTING.value and tr.to_state == TaskState.ADJUSTING.value,
                     "invalid ADJUST transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "ADJUST transition requires valid task and lease")
        elif k == TransitionKind.INTERRUPT:
            _require(tr.from_state == TaskState.EXECUTING.value and tr.to_state == TaskState.INTERRUPTED.value,
                     "invalid INTERRUPT transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "INTERRUPT transition requires valid task and lease")
        elif k == TransitionKind.PAUSE:
            _require(tr.from_state == TaskState.INTERRUPTED.value and tr.to_state == TaskState.PAUSED.value,
                     "invalid PAUSE transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "PAUSE transition requires valid task and lease")
        elif k == TransitionKind.RESUME:
            _require(tr.from_state == TaskState.PAUSED.value and tr.to_state == TaskState.RESUMING.value,
                     "invalid RESUME transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "RESUME transition requires valid task and lease")
        elif k == TransitionKind.RESUME_BLOCKED:
            _require(tr.from_state == TaskState.PAUSED.value and tr.to_state == TaskState.PAUSED.value,
                     "invalid RESUME_BLOCKED transition states")
            _require(tr.task_id in machine._tasks, "RESUME_BLOCKED requires valid task")
        elif k == TransitionKind.COMPLETE:
            _require(tr.from_state in (TaskState.EXECUTING.value, TaskState.PAUSED.value)
                     and tr.to_state == TaskState.COMPLETED.value,
                     "invalid COMPLETE transition states")
            _require(tr.task_id in machine._tasks, "COMPLETE requires valid task")
        elif k == TransitionKind.ABANDON:
            _require(tr.from_state in TASK_STATE_VALUES and tr.to_state == TaskState.ABANDONED.value,
                     "invalid ABANDON transition states")
            _require(tr.task_id in machine._tasks, "ABANDON requires valid task")
        elif k == TransitionKind.OUT_OF_CONTROL:
            _require(tr.from_state in TASK_STATE_VALUES and tr.to_state == TaskState.OUT_OF_CONTROL.value,
                     "invalid OUT_OF_CONTROL transition states")
            _require(tr.task_id in machine._tasks, "OUT_OF_CONTROL requires valid task")
        elif k == TransitionKind.INVALIDATE:
            _require(tr.from_state in (TASK_STATE_VALUES | LEASE_STATE_VALUES)
                     and tr.to_state == TaskState.INVALIDATED.value,
                     "invalid INVALIDATE transition states")
            _require(tr.task_id in machine._tasks, "INVALIDATE requires valid task")
        elif k == TransitionKind.YIELD_TO_BASE:
            if tr.task_id is None:
                _require(tr.lease_id is None and tr.from_state is None and tr.to_state is None,
                         "invalid taskless YIELD_TO_BASE transition")
            else:
                _require(tr.task_id in machine._tasks
                         and tr.from_state in TASK_STATE_VALUES
                         and tr.to_state == TaskState.ABANDONED.value,
                         "invalid task YIELD_TO_BASE transition")
        elif k == TransitionKind.LEASE_GRANT:
            _require(tr.from_state is None and tr.to_state == LeaseState.ACTIVE.value,
                     "invalid LEASE_GRANT transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "LEASE_GRANT requires valid task and lease")
        elif k == TransitionKind.LEASE_REVOKE:
            _require(tr.from_state in LEASE_STATE_VALUES and tr.to_state == LeaseState.REVOKING.value,
                     "invalid LEASE_REVOKE transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "LEASE_REVOKE requires valid task and lease")
        elif k == TransitionKind.LEASE_HOLD_UNKNOWN:
            _require(tr.from_state in LEASE_STATE_VALUES and tr.to_state == LeaseState.UNKNOWN_HOLD.value,
                     "invalid LEASE_HOLD_UNKNOWN transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "LEASE_HOLD_UNKNOWN requires valid task and lease")
        elif k == TransitionKind.LEASE_RELEASE:
            _require(tr.from_state in LEASE_STATE_VALUES and tr.to_state == LeaseState.RELEASED.value,
                     "invalid LEASE_RELEASE transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "LEASE_RELEASE requires valid task and lease")
        elif k == TransitionKind.LEASE_EXPIRE:
            _require(tr.from_state in LEASE_STATE_VALUES and tr.to_state == LeaseState.EXPIRED.value,
                     "invalid LEASE_EXPIRE transition states")
            _require(tr.task_id in machine._tasks and tr.lease_id in machine._leases,
                     "LEASE_EXPIRE requires valid task and lease")
        elif k == TransitionKind.LEASE_DENIED:
            _require(tr.from_state is None and tr.to_state is None and tr.lease_id in machine._leases,
                     "invalid LEASE_DENIED transition")
        elif k == TransitionKind.TIME_ROLLBACK:
            from_tick = _parse_canonical_nonneg_int(tr.from_state)
            to_tick = _parse_canonical_nonneg_int(tr.to_state)
            _require(
                tr.task_id is None and tr.lease_id is None
                and from_tick is not None and to_tick is not None
                and tr.reason in ("clock_moved_backwards", "clock_fault_active"),
                "invalid TIME_ROLLBACK transition",
            )
            _require(machine._last_tick is not None and from_tick <= machine._last_tick,
                     "TIME_ROLLBACK from_state exceeds last_tick")
            _require(tr.tick == min(from_tick, to_tick),
                     "TIME_ROLLBACK tick mismatches from/to bounds")
            if tr.reason == "clock_moved_backwards":
                _require(to_tick < from_tick, "clock_moved_backwards requires to_tick < from_tick")
            else:
                _require(to_tick >= from_tick, "clock_fault_active requires to_tick >= from_tick")
        elif k == TransitionKind.NEW_MATCH:
            _require(tr.task_id is None and tr.lease_id is None
                     and isinstance(tr.from_state, str) and bool(tr.from_state.strip())
                     and tr.to_state == machine._match_id,
                     "invalid NEW_MATCH transition")
        else:
            raise ValueError(f"unsupported transition kind: {k}")

    @classmethod
    def _validate_loaded_machine(cls, machine: TaskStateMachine) -> None:
        """Independently verify full snapshot semantics beyond SHA-256 byte integrity.

        Validates all references, bidirectional task<->lease links, unit ownership,
        authorization generation monotonicity, seat/match isolation, state legality,
        and history/event/temporal consistency before returning a usable machine.
        """
        cfg = machine._config
        last_tick = machine._last_tick

        if machine._clock_fault:
            _require(last_tick is not None, "clock_fault requires non-None last_tick")

        if last_tick is None:
            _require(not machine._tasks and not machine._leases and not machine._unit_owners,
                     "tasks/leases/unit_owners require non-None last_tick")
            _require(not machine._seen_event_ids and not machine._seen_receipt_ids and not machine._debounce_ticks,
                     "events/receipts/debounce state require non-None last_tick")

        # 1. Goals capacity & temporal checks
        active_goals = 0
        for g in machine._goals.values():
            _require(g.match_id == machine._match_id and g.seat == machine._seat,
                     "goal seat/match mismatch")
            if last_tick is not None:
                _require(g.created_tick <= last_tick, "goal created_tick exceeds last_tick")
            else:
                _require(g.created_tick == 0, "goal created_tick requires non-None last_tick")
            if g.state == GoalState.ACTIVE:
                active_goals += 1
        _require(active_goals <= cfg.max_goals_per_seat, "active goals exceed capacity")

        # 2. Leases internal, ownership, generation, and task-reference checks
        expected_owners: dict[int, int] = {}
        seen_grant_seqs: set[int] = set()
        leases_by_task: dict[str, list[UnitLease]] = {}
        owning_lease_ids: set[int] = set()
        total_cmd_seqs = 0

        for l in sorted(machine._leases.values(), key=lambda x: x.lease_id):
            _require(l.match_id == machine._match_id and l.seat == machine._seat,
                     "lease seat/match mismatch")
            _require(1 <= l.lease_id < machine._next_lease_id, "lease_id out of range")
            _require(l.grant_seq <= machine._authority_seq, "grant_seq exceeds authority_seq")
            _require(l.grant_seq not in seen_grant_seqs, "duplicate lease grant_seq")
            seen_grant_seqs.add(l.grant_seq)
            _require(len(l.unit_ids) <= cfg.max_units_per_task, "lease unit count exceeds capacity")
            _require(l.expires_tick - l.granted_tick <= cfg.max_lease_ttl_ticks,
                     "lease ttl exceeds max_lease_ttl_ticks")
            _require(last_tick is not None and l.granted_tick <= last_tick,
                     "lease granted_tick exceeds last_tick")
            if l.state == LeaseState.ACTIVE:
                _require(l.revoke_seq is None, "active lease cannot have revoke_seq")
                _require(not machine._clock_fault, "active lease forbidden under clock_fault")
            else:
                _require(l.revoke_seq is not None and l.revoke_seq <= machine._authority_seq,
                         "non-active lease requires valid revoke_seq <= authority_seq")

            _require(l.task_id in machine._tasks, f"lease {l.lease_id} references unknown task {l.task_id}")
            t = machine._tasks[l.task_id]
            _require(l.kind == t.lease_kind, "lease kind mismatches task lease_kind")
            _require(l.unit_ids == t.unit_ids, "lease unit_ids mismatch task unit_ids")
            _require(l.controller == t.controller, "lease controller mismatches task controller")
            _require(l.granted_tick >= t.created_tick, "lease granted_tick precedes task created_tick")

            # In-flight field tuple consistency
            in_flight_set = (
                l.in_flight_seq is not None,
                l.in_flight_action_id is not None,
                l.in_flight_sent_tick is not None,
            )
            _require(all(in_flight_set) or not any(in_flight_set),
                     "inconsistent partial in-flight lease fields")
            if l.in_flight_seq is not None:
                _require(l.state in OWNING_LEASE_STATES, "closed lease cannot have in-flight command")
                _require(l.in_flight_sent_tick is not None and l.in_flight_sent_tick <= last_tick,
                         "in_flight_sent_tick exceeds last_tick")
                _require(bool(l.pending_ack_units), "in-flight lease must have non-empty pending_ack_units")
                _require(set(l.in_flight_orders.keys()) == set(l.unit_ids),
                         "in_flight_orders must cover exact lease unit_ids")
                _validate_orders_for_lease(tuple(l.in_flight_orders.values()), l.kind, l.unit_ids)
                if l.in_flight_action_id and l.in_flight_action_id.startswith("act-"):
                    suffix = l.in_flight_action_id[4:]
                    if suffix.isdigit():
                        _require(1 <= int(suffix) < machine._next_action_id,
                                 "in_flight_action_id exceeds next_action_id")
            else:
                _require(not l.pending_ack_units and not l.in_flight_orders and not l.cancel_snapshot_queue,
                         "non-in-flight lease cannot retain pending ack/order state")

            if l.kind == LeaseKind.QUEUE:
                _require(not l.expected_orders, "queue lease cannot have expected_orders")
            else:
                _require(not l.expected_queues, "squad lease cannot have expected_queues")

            total_cmd_seqs += l.last_command_seq
            leases_by_task.setdefault(l.task_id, []).append(l)

            if l.state in OWNING_LEASE_STATES:
                owning_lease_ids.add(l.lease_id)
                for u in l.unit_ids:
                    _require(u not in expected_owners, f"duplicate unit owner in snapshot: {u}")
                    expected_owners[u] = l.lease_id

        _require(machine._unit_owners == expected_owners, "unit_owners inconsistent with owning leases")
        _require(total_cmd_seqs <= machine._next_proposal_id - 1,
                 "lease command sequences exceed next_proposal_id")
        _require(total_cmd_seqs <= machine._next_action_id - 1,
                 "lease command sequences exceed next_action_id")

        # 3. Tasks bidirectional references, state legality, generation monotonicity, and capacity
        referenced_active_leases: set[int] = set()
        for t in sorted(machine._tasks.values(), key=lambda x: x.task_id):
            _require(t.match_id == machine._match_id and t.seat == machine._seat,
                     "task seat/match mismatch")
            if t.task_id.startswith("task-"):
                suffix = t.task_id[5:]
                if suffix.isdigit():
                    _require(1 <= int(suffix) < machine._next_task_id, "task_id exceeds next_task_id")
            _require(t.goal_id in machine._goals, f"task {t.task_id} references unknown goal {t.goal_id}")
            g = machine._goals[t.goal_id]
            _require(g.lease_kind == t.lease_kind, "task lease_kind mismatches goal lease_kind")
            _require(len(t.unit_ids) <= cfg.max_units_per_task, "task unit count exceeds capacity")
            if t.lease_kind == LeaseKind.QUEUE:
                _require(len(t.unit_ids) == 1, "queue task must cover exactly one producer")
            _require(t.resume_count <= cfg.max_resumes_per_task, "resume_count exceeds max_resumes_per_task")
            _require(last_tick is not None and t.created_tick <= last_tick and t.updated_tick <= last_tick,
                     "task ticks exceed last_tick")
            _require(t.created_tick <= t.progress.last_progress_tick <= last_tick,
                     "task progress tick out of bounds")
            _require(t.deadline_tick > t.created_tick
                     and t.deadline_tick - t.created_tick <= cfg.max_task_duration_ticks,
                     "task deadline_tick out of bounds")
            _require(t.commitment_until_tick >= t.created_tick
                     and t.commitment_until_tick <= last_tick + cfg.max_commitment_ticks,
                     "task commitment_until_tick out of bounds")
            if t.paused_tick is not None:
                _require(t.created_tick <= t.paused_tick <= t.updated_tick, "task paused_tick out of bounds")
            if t.resume_count > 0:
                _require(bool(t.last_recomparison_candidates),
                         "resumed task must record last_recomparison_candidates")

            task_leases = leases_by_task.get(t.task_id, [])
            _require(len(task_leases) == t.resume_count + 1,
                     f"task {t.task_id} lease count {len(task_leases)} inconsistent with resume_count {t.resume_count}")
            for idx in range(len(task_leases) - 1):
                older = task_leases[idx]
                newer = task_leases[idx + 1]
                _require(older.state in CLOSED_LEASE_STATES,
                         "historical superseded lease must be closed")
                _require(older.revoke_seq is not None and older.revoke_seq < newer.grant_seq,
                         "superseded lease revoke_seq must precede newer lease grant_seq")
                _require(older.granted_tick <= newer.granted_tick,
                         "historical lease granted_tick must be monotonic")

            if t.current_action is not None:
                _validate_orders_for_lease(t.current_action.orders, t.lease_kind, t.unit_ids)
                _require(t.created_tick <= t.current_action.proposed_tick <= last_tick,
                         "current_action proposed_tick out of bounds")
                if t.current_action.confirmed_tick is not None:
                    _require(t.current_action.proposed_tick <= t.current_action.confirmed_tick <= last_tick,
                             "current_action confirmed_tick out of bounds")
                if t.current_action.action_id.startswith("act-"):
                    suffix = t.current_action.action_id[4:]
                    if suffix.isdigit():
                        _require(1 <= int(suffix) < machine._next_action_id,
                                 "current_action action_id exceeds next_action_id")

            if t.interrupt_cause is not None:
                _require(t.interrupt_cause.detected_tick <= last_tick,
                         "interrupt_cause detected_tick exceeds last_tick")
                if t.interrupt_cause.cleared_tick is not None:
                    _require(t.interrupt_cause.cleared_tick <= last_tick,
                             "interrupt_cause cleared_tick exceeds last_tick")

            # Bidirectional active_lease_id <-> lease validation
            if t.active_lease_id is not None:
                _require(t.active_lease_id in machine._leases,
                         f"task {t.task_id} references unknown lease {t.active_lease_id}")
                _require(t.active_lease_id not in referenced_active_leases,
                         f"lease {t.active_lease_id} referenced by multiple tasks")
                referenced_active_leases.add(t.active_lease_id)
                lease = machine._leases[t.active_lease_id]
                _require(lease.task_id == t.task_id,
                         f"task {t.task_id} active_lease_id {lease.lease_id} belongs to task {lease.task_id}")
                _require(lease.grant_seq == t.active_lease_grant_seq,
                         f"task {t.task_id} active_lease_grant_seq mismatch")
                _require(lease.state in OWNING_LEASE_STATES,
                         f"task {t.task_id} active_lease_id points to closed lease {lease.lease_id}")
                _require(lease.lease_id == task_leases[-1].lease_id,
                         f"task {t.task_id} active_lease_id must reference its latest lease")
            else:
                _require(t.state not in ACTIVE_TASK_STATES,
                         f"active task {t.task_id} ({t.state.value}) requires an active lease")

            # State-specific consistency
            if machine._clock_fault:
                _require(t.state in TERMINAL_TASK_STATES, "non-terminal task forbidden under clock_fault")

            if t.state in (TaskState.PROPOSED, TaskState.ADJUSTING, TaskState.RESUMING):
                lease = machine._leases[t.active_lease_id]
                _require(lease.state == LeaseState.ACTIVE, "in-flight task requires ACTIVE lease")
                _require(lease.in_flight_seq is not None, "in-flight task requires in-flight lease seq")
                _require(t.current_action is not None
                         and t.current_action.status == ActionStatus.PROPOSED
                         and t.current_action.action_id == lease.in_flight_action_id,
                         "in-flight task requires matching PROPOSED current_action")
                _require(t.paused_tick is None and t.interrupt_cause is None,
                         "active task cannot retain paused metadata")
            elif t.state == TaskState.EXECUTING:
                lease = machine._leases[t.active_lease_id]
                _require(lease.state == LeaseState.ACTIVE, "EXECUTING task requires ACTIVE lease")
                _require(lease.in_flight_seq is None, "EXECUTING task cannot have in-flight lease seq")
                _require(t.current_action is not None and t.current_action.status == ActionStatus.CONFIRMED,
                         "EXECUTING task requires CONFIRMED current_action")
                _require(t.paused_tick is None and t.interrupt_cause is None,
                         "EXECUTING task cannot retain paused metadata")
            elif t.state == TaskState.INTERRUPTED:
                lease = machine._leases[t.active_lease_id]
                _require(lease.state == LeaseState.ACTIVE, "INTERRUPTED task requires ACTIVE lease")
            elif t.state == TaskState.PAUSED:
                _require(t.paused_tick is not None, "PAUSED task requires paused_tick")
                _require(t.interrupt_cause is not None, "PAUSED task requires interrupt_cause")
                _require(t.suspended_plan_signature is not None, "PAUSED task requires suspended_plan_signature")
                if t.active_lease_id is not None:
                    lease = machine._leases[t.active_lease_id]
                    _require(lease.state in (LeaseState.REVOKING, LeaseState.UNKNOWN_HOLD),
                             "PAUSED task cannot hold an ACTIVE lease")
            elif t.state in TERMINAL_TASK_STATES:
                if t.active_lease_id is not None:
                    lease = machine._leases[t.active_lease_id]
                    _require(lease.state in (LeaseState.REVOKING, LeaseState.UNKNOWN_HOLD),
                             "terminal task cannot hold an ACTIVE lease")

        _require(referenced_active_leases == owning_lease_ids,
                 "owning leases must correspond 1-to-1 with task active_lease_id references")
        _require(machine._active_task_count() <= cfg.max_active_tasks_per_seat,
                 "active task count exceeds capacity")
        _require(machine._paused_task_count() <= cfg.max_paused_tasks_per_seat,
                 "paused task count exceeds capacity")

        # 4. Event/receipt/debounce boundedness & temporal checks
        _require(len(machine._seen_event_ids) <= cfg.max_seen_event_ids,
                 "seen_event_ids exceeds max_seen_event_ids")
        _require(len(machine._seen_event_set) == len(machine._seen_event_ids),
                 "duplicate entry in seen_event_ids")
        _require(all(bool(x.strip()) for x in machine._seen_event_ids), "blank seen_event_id")

        _require(len(machine._seen_receipt_ids) <= cfg.max_seen_receipt_ids,
                 "seen_receipt_ids exceeds max_seen_receipt_ids")
        _require(len(machine._seen_receipt_set) == len(machine._seen_receipt_ids),
                 "duplicate entry in seen_receipt_ids")
        _require(all(bool(x.strip()) for x in machine._seen_receipt_ids), "blank seen_receipt_id")

        for db_key, db_tick in machine._debounce_ticks.items():
            _require(bool(db_key.strip()), "blank debounce key")
            _require(last_tick is not None and db_tick <= last_tick,
                     "debounce tick exceeds last_tick")

        # 5. Transitions seat/match, sequence, temporal, state-domain, reference, and event-id checks
        _require(len(machine._transitions) == min(machine._transition_seq, cfg.max_history_entries),
                 "transitions count inconsistent with transition_seq and max_history_entries")
        events_complete = len(machine._seen_event_ids) < cfg.max_seen_event_ids
        propose_seq_by_task: dict[str, int] = {}
        grant_seq_by_lease_tr: dict[int, int] = {}
        for tr in machine._transitions:
            if tr.kind == TransitionKind.PROPOSE and tr.task_id is not None:
                propose_seq_by_task[tr.task_id] = tr.seq
            elif tr.kind == TransitionKind.LEASE_GRANT and tr.lease_id is not None:
                grant_seq_by_lease_tr[tr.lease_id] = tr.seq

        def _is_valid_rollback_lease_state(lease_obj: UnitLease, task_obj: TaskInstance) -> bool:
            if task_obj.state != TaskState.INVALIDATED or task_obj.last_reason != "time_rollback":
                return False
            if lease_obj.state not in (
                LeaseState.UNKNOWN_HOLD,
                LeaseState.REVOKING,
                LeaseState.INVALIDATED,
                LeaseState.RELEASED,
            ):
                return False
            return (
                lease_obj.revoke_reason == "time_rollback"
                or (
                    lease_obj.revoke_reason.startswith("receipt_unknown:")
                    and lease_obj.state in (LeaseState.UNKNOWN_HOLD, LeaseState.RELEASED)
                )
            )

        transition_rollbacks: list[tuple[int, int]] = []
        prev_tr_seq: int | None = None
        high_water_tr_tick = -1
        n_transitions = len(machine._transitions)
        for idx, tr in enumerate(machine._transitions):
            _require(tr.match_id == machine._match_id and tr.seat == machine._seat,
                     "transition record seat/match mismatch")
            if prev_tr_seq is None:
                expected_first = max(1, machine._transition_seq - cfg.max_history_entries + 1)
                _require(tr.seq == expected_first, "transition sequence window mismatch")
            else:
                _require(tr.seq == prev_tr_seq + 1, "non-consecutive transition seq")
            prev_tr_seq = tr.seq
            if last_tick is not None:
                _require(tr.tick <= last_tick, "transition tick exceeds last_tick")
            else:
                _require(tr.kind == TransitionKind.NEW_MATCH and tr.tick == 0,
                         "unexpected transition when last_tick is None")

            cls._validate_transition_states(tr, machine)
            if tr.lease_id is not None:
                _require(tr.lease_id in machine._leases, "transition references unknown lease")
                if tr.kind != TransitionKind.LEASE_DENIED:
                    _require(tr.task_id == machine._leases[tr.lease_id].task_id,
                             "transition lease/task mismatch")
            if tr.task_id is not None and tr.kind != TransitionKind.LEASE_DENIED:
                _require(tr.task_id in machine._tasks, "transition references unknown task")
            if events_complete:
                for ev_id in tr.event_ids:
                    _require(ev_id in machine._seen_event_set,
                             f"transition event_id {ev_id!r} missing from seen_event_ids")

            if tr.kind == TransitionKind.TIME_ROLLBACK:
                from_tick = _parse_canonical_nonneg_int(tr.from_state)
                to_tick = _parse_canonical_nonneg_int(tr.to_state)
                assert from_tick is not None and to_tick is not None
                _require(high_water_tr_tick <= from_tick,
                         "TIME_ROLLBACK from_state precedes earlier transition tick")
                high_water_tr_tick = max(high_water_tr_tick, from_tick)
                if tr.reason == "clock_moved_backwards":
                    transition_rollbacks.append((from_tick, to_tick))
                for t in machine._tasks.values():
                    if t.state not in TERMINAL_TASK_STATES:
                        _require(
                            t.created_tick >= from_tick and propose_seq_by_task.get(t.task_id, 0) > tr.seq,
                            "non-terminal task cannot survive TIME_ROLLBACK",
                        )
                for l in machine._leases.values():
                    if l.state == LeaseState.ACTIVE:
                        _require(
                            l.granted_tick >= from_tick and grant_seq_by_lease_tr.get(l.lease_id, 0) > tr.seq,
                            "ACTIVE lease cannot survive TIME_ROLLBACK",
                        )
                for earlier_tr in machine._transitions[:idx]:
                    if earlier_tr.kind == TransitionKind.LEASE_DENIED:
                        continue
                    if earlier_tr.task_id is not None:
                        _require(
                            machine._tasks[earlier_tr.task_id].state in TERMINAL_TASK_STATES,
                            "pre-rollback task cannot remain non-terminal",
                        )
                    if earlier_tr.lease_id is not None:
                        _require(
                            machine._leases[earlier_tr.lease_id].state != LeaseState.ACTIVE,
                            "pre-rollback lease cannot remain ACTIVE",
                        )
                continue

            in_rollback_burst = False
            if (
                tr.reason == "time_rollback"
                and tr.kind in (TransitionKind.INVALIDATE, TransitionKind.LEASE_REVOKE, TransitionKind.LEASE_HOLD_UNKNOWN)
                and tr.task_id is not None
            ):
                scan = idx + 1
                while scan < n_transitions:
                    nxt = machine._transitions[scan]
                    if (
                        nxt.reason == "time_rollback"
                        and nxt.kind in (TransitionKind.INVALIDATE, TransitionKind.LEASE_REVOKE, TransitionKind.LEASE_HOLD_UNKNOWN)
                        and nxt.tick == tr.tick
                    ):
                        scan += 1
                        continue
                    break
                if scan < n_transitions:
                    rb_tr = machine._transitions[scan]
                    rb_from = _parse_canonical_nonneg_int(rb_tr.from_state) if rb_tr.kind == TransitionKind.TIME_ROLLBACK else None
                    rb_to = _parse_canonical_nonneg_int(rb_tr.to_state) if rb_tr.kind == TransitionKind.TIME_ROLLBACK else None
                    if (
                        rb_tr.kind == TransitionKind.TIME_ROLLBACK
                        and rb_tr.reason == "clock_moved_backwards"
                        and rb_from is not None and rb_to is not None
                        and rb_to < rb_from
                        and rb_tr.tick == tr.tick == rb_to
                        and high_water_tr_tick <= rb_from
                    ):
                        t_obj = machine._tasks[tr.task_id]
                        if t_obj.state == TaskState.INVALIDATED and t_obj.last_reason == "time_rollback":
                            if tr.lease_id is None or _is_valid_rollback_lease_state(machine._leases[tr.lease_id], t_obj):
                                in_rollback_burst = True

            if not in_rollback_burst:
                _require(tr.tick >= high_water_tr_tick, "non-monotonic transition tick without rollback")
                high_water_tr_tick = tr.tick
                if tr.task_id is not None and tr.kind != TransitionKind.LEASE_DENIED:
                    _require(tr.tick >= machine._tasks[tr.task_id].created_tick,
                             "transition tick precedes task created_tick")

        # 6. Authority journal seat/match, sequence, temporal, and lease-generation consistency
        _require(len(machine._authority_journal) == min(machine._authority_seq, cfg.max_history_entries),
                 "authority_journal count inconsistent with authority_seq and max_history_entries")
        latest_grant_seq_by_task = {
            tid: ls[-1].grant_seq for tid, ls in leases_by_task.items() if ls
        }
        prev_a_seq: int | None = None
        high_water_a_tick = -1
        journal_by_seq: dict[int, AuthorityRecord] = {}
        active_rb_seq: int | None = None
        active_rb_from_tick: int | None = None
        active_rb_to_tick: int | None = None
        active_rb_end_seq: int | None = None
        active_rb_has_lease_rec = False

        def _validate_lease_auth_record(rec: AuthorityRecord) -> tuple[UnitLease, TaskInstance]:
            _require(rec.lease_id is not None and rec.lease_id in machine._leases,
                     "authority record references unknown lease")
            _require(rec.task_id in machine._tasks, "authority record references unknown task")
            l_obj = machine._leases[rec.lease_id]
            t_obj = machine._tasks[rec.task_id]
            _require(rec.task_id == l_obj.task_id and rec.unit_ids == l_obj.unit_ids,
                     "authority record task/unit mismatch with lease")
            if rec.action == "grant":
                _require(rec.seq == l_obj.grant_seq and rec.tick == l_obj.granted_tick,
                         "grant authority record mismatches lease grant metadata")
            else:
                _require(l_obj.revoke_seq is not None and rec.seq >= l_obj.revoke_seq and rec.seq > l_obj.grant_seq,
                         "non-grant authority record mismatches lease revoke_seq")
            return l_obj, t_obj

        def _close_active_rb_burst() -> None:
            nonlocal active_rb_seq, active_rb_from_tick, active_rb_to_tick
            nonlocal active_rb_end_seq, active_rb_has_lease_rec
            if active_rb_to_tick is None:
                return
            assert active_rb_seq is not None and active_rb_from_tick is not None and active_rb_end_seq is not None
            _require(active_rb_has_lease_rec,
                     "time_rollback authority record requires rollback lease invalidation")
            for l_obj in machine._leases.values():
                if l_obj.grant_seq < active_rb_seq:
                    _require(l_obj.state != LeaseState.ACTIVE,
                             "lease granted before time_rollback cannot remain ACTIVE")
                    _require(l_obj.revoke_seq is not None and l_obj.revoke_seq <= active_rb_end_seq,
                             "lease granted before time_rollback must be revoked at or before rollback")
                if l_obj.granted_tick < active_rb_from_tick:
                    _require(l_obj.state != LeaseState.ACTIVE,
                             "lease granted before rollback tick cannot remain ACTIVE")
            for t_obj in machine._tasks.values():
                if latest_grant_seq_by_task.get(t_obj.task_id, 0) < active_rb_seq:
                    _require(t_obj.state in TERMINAL_TASK_STATES,
                             "task from before time_rollback cannot remain non-terminal")
                if t_obj.created_tick < active_rb_from_tick:
                    _require(t_obj.state in TERMINAL_TASK_STATES,
                             "task created before rollback tick cannot remain non-terminal")
            active_rb_seq = None
            active_rb_from_tick = None
            active_rb_to_tick = None
            active_rb_end_seq = None
            active_rb_has_lease_rec = False

        for rec in machine._authority_journal:
            _require(rec.match_id == machine._match_id and rec.seat == machine._seat,
                     "authority record seat/match mismatch")
            if prev_a_seq is None:
                expected_first = max(1, machine._authority_seq - cfg.max_history_entries + 1)
                _require(rec.seq == expected_first, "authority sequence window mismatch")
            else:
                _require(rec.seq == prev_a_seq + 1, "non-consecutive authority seq")
            prev_a_seq = rec.seq
            if last_tick is not None:
                _require(rec.tick <= last_tick, "authority tick exceeds last_tick")
            else:
                raise ValueError("authority record requires non-None last_tick")

            if rec.action == "time_rollback":
                _close_active_rb_burst()
                _require(rec.lease_id is None and rec.task_id is None and not rec.unit_ids,
                         "time_rollback authority record must not reference lease/task/units")
                parsed = _parse_clock_rollback_reason(rec.reason)
                _require(parsed is not None, "invalid time_rollback authority reason")
                from_tick, to_tick = parsed
                _require(to_tick < from_tick <= last_tick, "invalid time_rollback authority tick bounds")
                _require(rec.tick == to_tick, "time_rollback authority tick mismatch")
                _require(high_water_a_tick <= from_tick,
                         "time_rollback authority from_tick precedes earlier authority tick")
                high_water_a_tick = max(high_water_a_tick, from_tick)
                active_rb_seq = rec.seq
                active_rb_from_tick = from_tick
                active_rb_to_tick = to_tick
                active_rb_end_seq = rec.seq
                active_rb_has_lease_rec = False
                journal_by_seq[rec.seq] = rec
                continue

            if (
                active_rb_to_tick is not None
                and rec.tick == active_rb_to_tick
                and rec.action in ("unknown_hold", "revoke", "invalidate")
                and rec.reason == "time_rollback"
            ):
                l_obj, t_obj = _validate_lease_auth_record(rec)
                _require(_is_valid_rollback_lease_state(l_obj, t_obj),
                         "rollback authority record inconsistent with lease/task state")
                active_rb_has_lease_rec = True
                active_rb_end_seq = rec.seq
                journal_by_seq[rec.seq] = rec
                continue

            if (
                active_rb_to_tick is None
                and rec.tick < high_water_a_tick
                and rec.action in ("unknown_hold", "revoke", "invalidate")
                and rec.reason == "time_rollback"
            ):
                matching_rb = [
                    (rb_from, rb_to)
                    for rb_from, rb_to in transition_rollbacks
                    if rb_to == rec.tick and high_water_a_tick <= rb_from <= last_tick
                ]
                if matching_rb:
                    rb_from = max(rb_f for rb_f, _ in matching_rb)
                    l_obj, t_obj = _validate_lease_auth_record(rec)
                    _require(_is_valid_rollback_lease_state(l_obj, t_obj),
                             "rollback authority record inconsistent with lease/task state")
                    high_water_a_tick = max(high_water_a_tick, rb_from)
                    active_rb_seq = rec.seq
                    active_rb_from_tick = rb_from
                    active_rb_to_tick = rec.tick
                    active_rb_end_seq = rec.seq
                    active_rb_has_lease_rec = True
                    journal_by_seq[rec.seq] = rec
                    continue

            _close_active_rb_burst()
            _require(rec.tick >= high_water_a_tick, "non-monotonic authority tick without rollback")
            high_water_a_tick = rec.tick

            if rec.action == "deny":
                if rec.lease_id is not None:
                    _require(rec.lease_id in machine._leases, "deny authority references unknown lease")
            else:
                _validate_lease_auth_record(rec)
            journal_by_seq[rec.seq] = rec

        _close_active_rb_burst()

        if machine._authority_journal:
            min_j_seq = machine._authority_journal[0].seq
            for l in machine._leases.values():
                if l.grant_seq >= min_j_seq:
                    rec = journal_by_seq.get(l.grant_seq)
                    _require(rec is not None and rec.action == "grant"
                             and rec.lease_id == l.lease_id and rec.task_id == l.task_id,
                             f"missing matching grant journal entry for lease {l.lease_id}")
                if l.revoke_seq is not None and l.revoke_seq >= min_j_seq:
                    rec = journal_by_seq.get(l.revoke_seq)
                    _require(rec is not None and rec.action in ("revoke", "unknown_hold", "release", "expire", "invalidate")
                             and rec.lease_id == l.lease_id and rec.task_id == l.task_id,
                             f"missing matching revoke journal entry for lease {l.lease_id}")

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        evaluator: TaskEvaluator | None = None,
    ) -> TaskStateMachine:
        """Restore and verify full state machine integrity and semantics (fail-closed).

        Verifies canonical ``sha256`` byte integrity AND independently validates every
        reference, bidirectional link, unit owner, authorization generation, seat/match
        boundary, state invariant, and history/event/temporal relation before returning.
        Invalid snapshots raise ``ValueError`` before any directives or orders can be emitted.
        """
        try:
            _require(isinstance(data, dict) and set(data) == {"schema", "body", "sha256"},
                     "invalid serialized envelope")
            _require(data["schema"] == SCHEMA_VERSION, f"unsupported schema: {data['schema']}")
            body = data["body"]
            _require(isinstance(body, dict) and set(body) == SNAPSHOT_BODY_KEYS,
                     "serialized body keys invalid")
            _require(isinstance(data["sha256"], str) and canonical_digest(body) == data["sha256"],
                     "serialized state digest mismatch")

            config = TaskConfig.from_dict(body["config"])
            machine = cls(body["match_id"], body["seat"], config=config, evaluator=evaluator)
            _require(_is_int(body["match_generation"]) and body["match_generation"] >= 1,
                     "invalid match_generation")
            machine._match_generation = body["match_generation"]
            last_tick = body["last_tick"]
            _require(last_tick is None or (_is_int(last_tick) and last_tick >= 0), "invalid last_tick")
            machine._last_tick = last_tick
            _require(isinstance(body["clock_fault"], bool), "invalid clock_fault")
            machine._clock_fault = body["clock_fault"]

            for attr in ("authority_seq", "transition_seq"):
                val = body[attr]
                _require(_is_int(val) and val >= 0, f"invalid {attr}")
                setattr(machine, f"_{attr}", val)
            for attr in ("next_lease_id", "next_task_id", "next_proposal_id", "next_action_id"):
                val = body[attr]
                _require(_is_int(val) and val >= 1, f"invalid {attr}")
                setattr(machine, f"_{attr}", val)

            for seq_key in ("goals", "tasks", "leases", "unit_owners", "seen_event_ids",
                            "seen_receipt_ids", "authority_journal", "transitions"):
                _require(isinstance(body[seq_key], list), f"{seq_key} must be list")

            for gd in body["goals"]:
                g = Goal.from_dict(gd)
                _require(g.match_id == machine._match_id and g.seat == machine._seat,
                         "goal seat/match mismatch")
                _require(g.goal_id not in machine._goals, "duplicate goal_id")
                machine._goals[g.goal_id] = g

            for td in body["tasks"]:
                t = TaskInstance.from_dict(td)
                _require(t.match_id == machine._match_id and t.seat == machine._seat,
                         "task seat/match mismatch")
                _require(t.task_id not in machine._tasks, "duplicate task_id")
                machine._tasks[t.task_id] = t

            for ld in body["leases"]:
                l = UnitLease.from_dict(ld)
                _require(l.match_id == machine._match_id and l.seat == machine._seat,
                         "lease seat/match mismatch")
                _require(l.lease_id not in machine._leases, "duplicate lease_id")
                machine._leases[l.lease_id] = l

            loaded_owners: dict[int, int] = {}
            for pair in body["unit_owners"]:
                _require(isinstance(pair, list) and len(pair) == 2
                         and _is_int(pair[0]) and pair[0] >= 0 and _is_int(pair[1]) and pair[1] > 0,
                         "invalid unit_owners entry")
                _require(pair[0] not in loaded_owners, "duplicate unit_owners key")
                loaded_owners[pair[0]] = pair[1]
            machine._unit_owners = loaded_owners

            seen_ev = body["seen_event_ids"]
            _require(all(isinstance(x, str) for x in seen_ev), "invalid seen_event_ids")
            machine._seen_event_ids = list(seen_ev)
            machine._seen_event_set = set(seen_ev)

            seen_rc = body["seen_receipt_ids"]
            _require(all(isinstance(x, str) for x in seen_rc), "invalid seen_receipt_ids")
            machine._seen_receipt_ids = list(seen_rc)
            machine._seen_receipt_set = set(seen_rc)

            db = body["debounce_ticks"]
            _require(isinstance(db, dict) and all(isinstance(k, str) and _is_int(v) and v >= 0
                                                for k, v in db.items()), "invalid debounce_ticks")
            machine._debounce_ticks = dict(db)

            machine._authority_journal = [AuthorityRecord.from_dict(x) for x in body["authority_journal"]]
            machine._transitions = [TransitionRecord.from_dict(x) for x in body["transitions"]]

            cls._validate_loaded_machine(machine)
            return machine
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed snapshot structure: {exc}") from exc

    @classmethod
    def from_json(
        cls,
        raw: str,
        *,
        evaluator: TaskEvaluator | None = None,
    ) -> TaskStateMachine:
        _require(isinstance(raw, str), "expected JSON string")
        return cls.from_dict(json.loads(raw), evaluator=evaluator)
