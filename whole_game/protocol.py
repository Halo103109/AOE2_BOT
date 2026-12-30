"""WHOLE-01. Only SeatFrame crosses from the trusted host to a seat."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from tools.task_model import HostReceipt, LeaseDirective, PlanCandidate, UnitOrderSpec

if TYPE_CHECKING:
    from sim import Order, View

VERSION = "ab.whole.v1"
# Single-object command families. No arbitrary Order or controller callback on the wire.
VERBS = {
    "economy": ("gather",),
    "construction": ("build", "finish"),
    "upgrade": ("research",),
    "production": ("train",),
    "scouting": ("move",),
    "tactics": ("guard", "assault"),
}
DOMAINS = (*VERBS, "lifecycle")
QUEUE = ("production", "upgrade")
MODES = ("rule", "shadow", "policy", "fallback", "unsupported")


@dataclass(frozen=True)
class Beat:
    match_id: str
    generation: int
    tick: int


@dataclass(frozen=True)
class Grant:
    """LeaseDirective is a capability description, never proof of execution."""
    lease: LeaseDirective
    generation: int
    unit_generation: int
    domain: str
    goal: str
    expires: int
    target: UnitOrderSpec | None
    phase: str = "active"

    @property
    def actor(self):
        return self.lease.unit_ids[0]


@dataclass(frozen=True)
class Request:
    beat: Beat
    seat: int
    operation: str
    domain: str
    actor: int
    goal: str
    ttl: int | None
    candidate: PlanCandidate | None
    prior: Grant | None = None


@dataclass(frozen=True)
class Command:
    beat: Beat
    seat: int
    source: str
    order: Order
    grant: Grant | None = None
    decision: str = ""
    sequence: int = 0


@dataclass(frozen=True)
class Reply:
    command: Command
    serial: tuple[int, int] | None
    accepted: bool
    reason: str
    receipt: HostReceipt | None  # rules have no policy lease


@dataclass(frozen=True)
class SeatFrame:
    beat: Beat
    view: View
    modes: dict[str, str]
    grants: dict[int, Grant]
    replies: tuple[Reply, ...]

    def claim(self, domain: str, goal: str, ttl: int, order: UnitOrderSpec):
        return Request(self.beat, self.view.owner, "claim", domain, order.unit_id,
                       goal, ttl, PlanCandidate(goal, (order,)))

    def wait(self, domain: str, actor: int, goal: str, ttl: int):
        return Request(self.beat, self.view.owner, "wait", domain, actor, goal, ttl, None)

    def change(self, grant: Grant, operation: str, *, ttl=None, candidate=None):
        return Request(self.beat, self.view.owner, operation, grant.domain, grant.actor,
                       grant.goal, ttl, candidate, grant)


@dataclass(frozen=True)
class Event:
    reason: str
    actor: int
    request: Request | None = None
    grant: Grant | None = None
    blocked: Order | None = None


@dataclass(frozen=True)
class Record:
    beat: Beat
    seat: int
    ticks: int
    awake: bool
    modes: dict[str, str]
    grants: dict[int, Grant]
    events: tuple[Event, ...]
    replies: tuple[Reply, ...]
