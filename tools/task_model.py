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


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_number(value: Any) -> bool:
    return (type(value) is int or type(value) is float) and math.isfinite(value)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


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
            _require(_is_int(self.confirmed_tick) and self.confirmed_tick >= 0, "invalid confirmed_tick")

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
        if self.cleared_tick is not None:
            _require(_is_int(self.cleared_tick) and self.cleared_tick >= 0, "invalid cleared_tick")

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
        self.pending_ack_units = _norm_unit_ids(self.pending_ack_units, allow_empty=True)
        self.cancel_snapshot_queue = tuple(self.cancel_snapshot_queue)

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
            pending_ack_units=tuple(data.get("pending_ack_units", ())),
            in_flight_orders={int(k): UnitOrderSpec.from_dict(v)
                              for k, v in data.get("in_flight_orders", {}).items()},
            expected_orders={int(k): UnitOrderSpec.from_dict(v)
                             for k, v in data.get("expected_orders", {}).items()},
            expected_queues={int(k): tuple(v)
                             for k, v in data.get("expected_queues", {}).items()},
            cancel_snapshot_queue=tuple(data.get("cancel_snapshot_queue", ())),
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
        self.last_recomparison_candidates = tuple(self.last_recomparison_candidates)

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
    """Explicit signal returning control to the base controller rather than forcing an action."""
    match_id: str
    seat: int
    tick: int
    task_id: str | None
    goal_id: str | None
    lease_id: int | None
    unit_ids: tuple[int, ...]
    reason: str
    ownership_settled: bool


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
            event_ids=tuple(data.get("event_ids", ())),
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
    ) -> bool:
        """Initiate or settle lease revocation. Returns True iff ownership is already settled."""
        if lease.state in (LeaseState.RELEASED, LeaseState.EXPIRED, LeaseState.INVALIDATED):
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
                yields.append(BaseYield(
                    match_id=self._match_id,
                    seat=self._seat,
                    tick=tick,
                    task_id=lease.task_id,
                    goal_id=goal_id,
                    lease_id=lease.lease_id,
                    unit_ids=lease.unit_ids,
                    reason=reason,
                    ownership_settled=False,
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
                yields.append(BaseYield(
                    match_id=self._match_id,
                    seat=self._seat,
                    tick=tick,
                    task_id=lease.task_id,
                    goal_id=goal_id,
                    lease_id=lease.lease_id,
                    unit_ids=lease.unit_ids,
                    reason=reason,
                    ownership_settled=False,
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
            yields.append(BaseYield(
                match_id=self._match_id,
                seat=self._seat,
                tick=tick,
                task_id=lease.task_id,
                goal_id=goal_id,
                lease_id=lease.lease_id,
                unit_ids=lease.unit_ids,
                reason=reason,
                ownership_settled=True,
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
            owner_id = self._unit_owners.get(u)
            if owner_id is not None:
                owner = self._leases[owner_id]
                reason = ("lease_denied:unknown_hold"
                          if owner.state == LeaseState.UNKNOWN_HOLD
                          else "lease_denied:unit_already_owned")
                self._record_authority(
                    tick=observation.tick,
                    lease_id=owner.lease_id,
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
                    lease_id=owner.lease_id,
                    from_state=None,
                    to_state=None,
                    reason=reason,
                    step_sink=trans_sink,
                )
                return None, reason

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
        """Register a seat-scoped goal subject to seat isolation and capacity bounds."""
        _require(isinstance(goal, Goal), "expected Goal")
        _require(goal.seat == self._seat, "cross-seat goal rejected")
        _require(goal.match_id == self._match_id, "cross-match goal rejected")
        active_goals = sum(1 for g in self._goals.values() if g.state == GoalState.ACTIVE)
        if goal.goal_id not in self._goals:
            _require(active_goals < self._config.max_goals_per_seat,
                     "capacity_exceeded:max_goals_per_seat")
        self._goals[goal.goal_id] = goal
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
                base_yield=BaseYield(
                    match_id=self._match_id,
                    seat=self._seat,
                    tick=observation.tick,
                    task_id=None,
                    goal_id=request.goal_id,
                    lease_id=None,
                    unit_ids=_norm_unit_ids(request.unit_ids, allow_empty=True),
                    reason="clock_rollback_fault",
                    ownership_settled=False,
                ),
            )
        goal = self._goals.get(request.goal_id)
        if goal is None or goal.state != GoalState.ACTIVE:
            return ProposalOutcome(accepted=False, reason="goal_not_active")
        if goal.deadline_tick is not None and observation.tick >= goal.deadline_tick:
            goal.state = GoalState.EXPIRED
            return ProposalOutcome(accepted=False, reason="goal_deadline_expired")
        if self._active_task_count() >= self._config.max_active_tasks_per_seat:
            return ProposalOutcome(accepted=False, reason="capacity_exceeded:max_active_tasks_per_seat")

        unit_ids = _norm_unit_ids(request.unit_ids)
        if request.candidate is None:
            by = BaseYield(
                match_id=self._match_id,
                seat=self._seat,
                tick=observation.tick,
                task_id=None,
                goal_id=goal.goal_id,
                lease_id=None,
                unit_ids=unit_ids,
                reason="no_suitable_candidate",
                ownership_settled=all(u not in self._unit_owners for u in unit_ids),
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
        self._last_tick = observation.tick if self._last_tick is None else max(self._last_tick, observation.tick)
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
    ) -> tuple[tuple[LeaseDirective, ...], tuple[BaseYield, ...]]:
        """Explicitly initiate orderly revocation of an active lease."""
        _require(_is_int(lease_id) and lease_id in self._leases, "unknown lease_id")
        _require(_is_int(tick) and tick >= 0, "invalid tick")
        lease = self._leases[lease_id]
        task = self._tasks.get(lease.task_id)
        directives: list[LeaseDirective] = []
        yields: list[BaseYield] = []
        auth_sink: list[AuthorityRecord] = []
        trans_sink: list[TransitionRecord] = []
        self._begin_lease_revoke(
            lease,
            tick=tick,
            reason=reason,
            directives=directives,
            yields=yields,
            auth_sink=auth_sink,
            trans_sink=trans_sink,
            goal_id=task.goal_id if task else None,
        )
        if task and task.state not in TERMINAL_TASK_STATES and task.state != TaskState.PAUSED:
            prev = task.state
            task.state = TaskState.ABANDONED
            task.updated_tick = tick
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
            self._clock_fault = True
            for task in sorted(self._tasks.values(), key=lambda t: t.task_id):
                if task.state not in TERMINAL_TASK_STATES:
                    prev = task.state
                    task.state = TaskState.INVALIDATED
                    task.last_reason = "time_rollback"
                    self._record_transition(
                        tick=observation.tick,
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
                        self._begin_lease_revoke(
                            lease,
                            tick=observation.tick,
                            reason="time_rollback",
                            target_terminal_state=LeaseState.INVALIDATED,
                            force_unknown_hold=lease.in_flight_seq is not None,
                            directives=lease_directives,
                            yields=base_yields,
                            auth_sink=step_auth,
                            trans_sink=step_transitions,
                            goal_id=task.goal_id,
                        )
            self._record_transition(
                tick=observation.tick,
                kind=TransitionKind.TIME_ROLLBACK,
                task_id=None,
                lease_id=None,
                from_state=str(self._last_tick),
                to_state=str(observation.tick),
                reason="clock_moved_backwards",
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
                base_yields=tuple(base_yields),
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

        return StepResult(
            match_id=self._match_id,
            seat=self._seat,
            tick=observation.tick,
            clock_rollback=False,
            new_match_reset=new_match_reset,
            order_proposals=tuple(order_proposals),
            lease_directives=tuple(lease_directives),
            base_yields=tuple(base_yields),
            transitions=tuple(step_transitions),
            authority_records=tuple(step_auth),
            ignored_duplicate_event_ids=tuple(ignored_dup_events),
            debounced_event_ids=tuple(debounced_events),
            dropped_events=tuple(dropped_events),
            ignored_duplicate_receipt_ids=tuple(ignored_dup_receipts),
            rejected_receipts=tuple(rejected_receipts),
            evaluated_task_ids=tuple(evaluated_task_ids),
        )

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
            task = self._tasks.get(lease.task_id)

            if rc.status == ReceiptStatus.ACCEPTED:
                if rc.command_seq == 0 and lease.state in (LeaseState.REVOKING, LeaseState.UNKNOWN_HOLD):
                    # Fallback guard ack from host while revoking; await RELEASED to free units.
                    continue
                if lease.state != LeaseState.ACTIVE:
                    rejected_receipts.append((rc.receipt_id, "accepted_for_non_active_lease"))
                    continue
                if lease.in_flight_seq is None or rc.command_seq != lease.in_flight_seq:
                    # Duplicate or out-of-sequence accepted reply -> fail-closed unknown_hold!
                    if task and task.current_action is not None:
                        task.current_action = task.current_action.with_status(ActionStatus.UNKNOWN)
                    if task and task.state not in TERMINAL_TASK_STATES:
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
                    )
                    rejected_receipts.append((rc.receipt_id, "unexpected_accepted_seq"))
                    continue

                if rc.unit_id is not None:
                    if rc.unit_id not in lease.pending_ack_units:
                        # Duplicate ack for same unit/seq -> fail-closed!
                        if task and task.current_action is not None:
                            task.current_action = task.current_action.with_status(ActionStatus.UNKNOWN)
                        if task and task.state not in TERMINAL_TASK_STATES:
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
                        )
                        continue
                    remaining = tuple(u for u in lease.pending_ack_units if u != rc.unit_id)
                else:
                    remaining = ()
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
                lease.in_flight_seq = None
                lease.in_flight_action_id = None
                lease.in_flight_sent_tick = None
                lease.pending_ack_units = ()
                lease.in_flight_orders.clear()
                reason = f"host_rejected:{rc.reason or 'rejected'}"
                if task is not None:
                    if task.current_action is not None:
                        task.current_action = task.current_action.with_status(ActionStatus.REJECTED)
                    if task.state not in TERMINAL_TASK_STATES:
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
                    directives=lease_directives,
                    yields=base_yields,
                    auth_sink=step_auth,
                    trans_sink=step_transitions,
                    goal_id=task.goal_id if task else None,
                )

            elif rc.status == ReceiptStatus.CANCELLED:
                if lease.in_flight_seq == rc.command_seq:
                    lease.in_flight_seq = None
                    lease.in_flight_action_id = None
                    lease.in_flight_sent_tick = None
                    lease.pending_ack_units = ()
                    lease.in_flight_orders.clear()
                if task is not None and task.current_action is not None:
                    task.current_action = task.current_action.with_status(ActionStatus.CANCELLED)

            elif rc.status == ReceiptStatus.UNKNOWN:
                lease.in_flight_seq = None
                lease.in_flight_action_id = None
                lease.in_flight_sent_tick = None
                lease.pending_ack_units = ()
                lease.in_flight_orders.clear()
                reason = f"receipt_unknown:{rc.reason or 'unknown'}"
                if task is not None:
                    if task.current_action is not None:
                        task.current_action = task.current_action.with_status(ActionStatus.UNKNOWN)
                    if task.state not in TERMINAL_TASK_STATES:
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
                )

            elif rc.status == ReceiptStatus.REVOKED:
                reason = rc.reason or "host_revoked"
                if lease.state == LeaseState.ACTIVE:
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
                    base_yields.append(BaseYield(
                        match_id=self._match_id,
                        seat=self._seat,
                        tick=observation.tick,
                        task_id=task.task_id,
                        goal_id=task.goal_id,
                        lease_id=lease.lease_id,
                        unit_ids=lease.unit_ids,
                        reason=task.last_reason,
                        ownership_settled=False,
                    ))

            elif rc.status == ReceiptStatus.RELEASED:
                if lease.state not in (LeaseState.RELEASED, LeaseState.EXPIRED, LeaseState.INVALIDATED):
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
                    if task is not None and task.active_lease_id == lease.lease_id:
                        task.active_lease_id = None
                        task.active_lease_grant_seq = None
                    if task is not None and task.state not in TERMINAL_TASK_STATES and task.state != TaskState.PAUSED:
                        prev_t = task.state
                        new_t = TaskState.INVALIDATED if reason == "actor_lost" else TaskState.OUT_OF_CONTROL
                        tk = TransitionKind.INVALIDATE if reason == "actor_lost" else TransitionKind.OUT_OF_CONTROL
                        task.state = new_t
                        task.updated_tick = observation.tick
                        task.last_reason = f"lease_released:{reason}"
                        self._record_transition(
                            tick=observation.tick,
                            kind=tk,
                            task_id=task.task_id,
                            lease_id=lease.lease_id,
                            from_state=prev_t.value,
                            to_state=new_t.value,
                            reason=task.last_reason,
                            step_sink=step_transitions,
                        )
                    base_yields.append(BaseYield(
                        match_id=self._match_id,
                        seat=self._seat,
                        tick=observation.tick,
                        task_id=task.task_id if task else None,
                        goal_id=task.goal_id if task else None,
                        lease_id=lease.lease_id,
                        unit_ids=lease.unit_ids,
                        reason=f"lease_released:{reason}",
                        ownership_settled=True,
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
            task = self._tasks.get(lease.task_id)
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
                self._begin_lease_revoke(
                    lease,
                    tick=observation.tick,
                    reason=reason,
                    target_terminal_state=LeaseState.INVALIDATED,
                    directives=lease_directives,
                    yields=base_yields,
                    auth_sink=step_auth,
                    trans_sink=step_transitions,
                    goal_id=goal_id,
                )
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
                self._begin_lease_revoke(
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
                )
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
                    self._begin_lease_revoke(
                        lease,
                        tick=observation.tick,
                        reason=reason,
                        directives=lease_directives,
                        yields=base_yields,
                        auth_sink=step_auth,
                        trans_sink=step_transitions,
                        goal_id=goal_id,
                    )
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
                    self._begin_lease_revoke(
                        self._leases[task.active_lease_id],
                        tick=observation.tick,
                        reason=reason,
                        directives=lease_directives,
                        yields=base_yields,
                        auth_sink=step_auth,
                        trans_sink=step_transitions,
                        goal_id=task.goal_id,
                    )
                else:
                    base_yields.append(BaseYield(
                        match_id=self._match_id,
                        seat=self._seat,
                        tick=observation.tick,
                        task_id=task.task_id,
                        goal_id=task.goal_id,
                        lease_id=None,
                        unit_ids=task.unit_ids,
                        reason=reason,
                        ownership_settled=all(u not in self._unit_owners for u in task.unit_ids),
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
                if (
                    task.state == TaskState.PAUSED
                    and task.interrupt_cause is not None
                    and ev.kind in (EventKind.HAZARD_CLEARED, EventKind.ROUTE_CLEARED)
                    and ev.cause_key == task.interrupt_cause.cause_key
                    and ev.cause_key not in observation.active_hazards
                ):
                    task.interrupt_cause = task.interrupt_cause.mark_cleared(observation.tick)
                triggers.setdefault(task.task_id, []).append(ev)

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
                    own_history=tuple(t for t in self._transitions if t.task_id == task.task_id),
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
                    own_history=tuple(t for t in self._transitions if t.task_id == task.task_id),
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
                self._begin_lease_revoke(
                    lease,
                    tick=observation.tick,
                    reason=task.last_reason,
                    directives=lease_directives,
                    yields=base_yields,
                    auth_sink=step_auth,
                    trans_sink=step_transitions,
                    goal_id=goal.goal_id,
                )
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
            )
            if settled:
                task.active_lease_id = None
                task.active_lease_grant_seq = None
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
            )
            if settled:
                task.active_lease_id = None
                task.active_lease_grant_seq = None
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
            )
            if settled:
                task.active_lease_id = None
                task.active_lease_grant_seq = None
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
                self._begin_lease_revoke(
                    self._leases[task.active_lease_id],
                    tick=observation.tick,
                    reason=reason,
                    directives=lease_directives,
                    yields=base_yields,
                    auth_sink=step_auth,
                    trans_sink=step_transitions,
                    goal_id=goal.goal_id,
                )
            else:
                base_yields.append(BaseYield(
                    match_id=self._match_id,
                    seat=self._seat,
                    tick=observation.tick,
                    task_id=task.task_id,
                    goal_id=goal.goal_id,
                    lease_id=None,
                    unit_ids=task.unit_ids,
                    reason=reason,
                    ownership_settled=all(u not in self._unit_owners for u in task.unit_ids),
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
                        lease_id=None,
                        from_state=TaskState.PAUSED.value,
                        to_state=TaskState.INVALIDATED.value,
                        reason=err,
                        event_ids=event_ids,
                        step_sink=step_transitions,
                    )
                    base_yields.append(BaseYield(
                        match_id=self._match_id,
                        seat=self._seat,
                        tick=observation.tick,
                        task_id=task.task_id,
                        goal_id=goal.goal_id,
                        lease_id=None,
                        unit_ids=task.unit_ids,
                        reason=err,
                        ownership_settled=True,
                    ))
                else:
                    task.updated_tick = observation.tick
                    task.last_reason = err
                    self._record_transition(
                        tick=observation.tick,
                        kind=TransitionKind.RESUME_BLOCKED,
                        task_id=task.task_id,
                        lease_id=None,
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
        """Serialize full machine state into a sealed, versioned, canonical dict."""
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
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        evaluator: TaskEvaluator | None = None,
    ) -> TaskStateMachine:
        """Restore and verify full state machine integrity (fail-closed on tampering)."""
        _require(isinstance(data, dict) and set(data) == {"schema", "body", "sha256"},
                 "invalid serialized envelope")
        _require(data["schema"] == SCHEMA_VERSION, f"unsupported schema: {data['schema']}")
        body = data["body"]
        _require(isinstance(body, dict), "serialized body must be dict")
        _require(canonical_digest(body) == data["sha256"], "serialized state digest mismatch")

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

        expected_owners: dict[int, int] = {}
        for ld in body["leases"]:
            l = UnitLease.from_dict(ld)
            _require(l.match_id == machine._match_id and l.seat == machine._seat,
                     "lease seat/match mismatch")
            _require(l.lease_id not in machine._leases, "duplicate lease_id")
            _require(l.lease_id < machine._next_lease_id, "lease_id exceeds next_lease_id")
            _require(l.grant_seq <= machine._authority_seq, "grant_seq exceeds authority_seq")
            if l.revoke_seq is not None:
                _require(l.revoke_seq <= machine._authority_seq, "revoke_seq exceeds authority_seq")
            machine._leases[l.lease_id] = l
            if l.state in OWNING_LEASE_STATES:
                for u in l.unit_ids:
                    _require(u not in expected_owners, f"duplicate unit owner in snapshot: {u}")
                    expected_owners[u] = l.lease_id

        raw_owners = body["unit_owners"]
        _require(isinstance(raw_owners, list), "unit_owners must be list")
        loaded_owners: dict[int, int] = {}
        for pair in raw_owners:
            _require(isinstance(pair, list) and len(pair) == 2
                     and _is_int(pair[0]) and _is_int(pair[1]), "invalid unit_owners entry")
            _require(pair[0] not in loaded_owners, "duplicate unit_owners key")
            loaded_owners[pair[0]] = pair[1]
        _require(loaded_owners == expected_owners, "unit_owners inconsistent with owning leases")
        machine._unit_owners = loaded_owners

        seen_ev = body["seen_event_ids"]
        _require(isinstance(seen_ev, list) and all(isinstance(x, str) for x in seen_ev),
                 "invalid seen_event_ids")
        machine._seen_event_ids = list(seen_ev)
        machine._seen_event_set = set(seen_ev)

        seen_rc = body["seen_receipt_ids"]
        _require(isinstance(seen_rc, list) and all(isinstance(x, str) for x in seen_rc),
                 "invalid seen_receipt_ids")
        machine._seen_receipt_ids = list(seen_rc)
        machine._seen_receipt_set = set(seen_rc)

        db = body["debounce_ticks"]
        _require(isinstance(db, dict) and all(isinstance(k, str) and _is_int(v) and v >= 0
                                            for k, v in db.items()), "invalid debounce_ticks")
        machine._debounce_ticks = dict(db)

        machine._authority_journal = [AuthorityRecord.from_dict(x) for x in body["authority_journal"]]
        machine._transitions = [TransitionRecord.from_dict(x) for x in body["transitions"]]
        return machine

    @classmethod
    def from_json(
        cls,
        raw: str,
        *,
        evaluator: TaskEvaluator | None = None,
    ) -> TaskStateMachine:
        _require(isinstance(raw, str), "expected JSON string")
        return cls.from_dict(json.loads(raw), evaluator=evaluator)
