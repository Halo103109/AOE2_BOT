"""Single-writer command dispatch for one headless World.

Policies see View objects and their own Lease. The match driver owns one
CommandControl, calls step every tick and routes receipts back by lease.
No policy reads private engine state or issues directly to World.
"""
from collections import defaultdict
from dataclasses import dataclass

from sim import Order


@dataclass(frozen=True, slots=True, eq=False)
class Lease:
    """Opaque local capability. Reacquiring the same actors yields a different object."""
    id: int
    slot: int
    controller: str
    kind: str
    actors: tuple[int, ...]
    expires: int


@dataclass(frozen=True, slots=True)
class Receipt:
    tick: int
    lease: Lease
    sequence: int
    status: str
    order: Order | None
    reason: str


@dataclass(slots=True)
class _State:
    lease: Lease
    expected: dict
    sequence: int = 0
    issued: int = -1
    pending: tuple[Order, ...] = ()
    closing: str = ""
    cancel_queue: tuple[str, ...] = ()


def _queued(before, order):
    return before[1:] if order.verb == "cancel" else before + (order.item,)


def _consistent(kind, before, unit):
    if kind == "queue":
        # Production can complete any prefix. New entries require a receipt.
        return len(unit.queue) <= len(before) and before[len(before)-len(unit.queue):] == unit.queue
    # Reaching a destination or losing a target can end a movement order.
    return (unit.order == before or
            (before.verb in ("move", "attack") and unit.order.verb == "idle") or
            (before.verb == "assault" and unit.order.verb == "guard"))


class CommandControl:
    """One atomic lease per squad or producer, one simultaneous batch per tick."""
    def __init__(self, world):
        self._world = world
        self._closed_tick = -1
        self._next = 1
        self._states = {}
        self._owners = {}
        rules = world.rules
        self._producers = {v.producer for v in (*rules.types.values(), *rules.techs.values())}

    def _open(self):
        if self._world.outcome is not None or self._world.tick <= self._closed_tick:
            raise ValueError("tick closed")
        return self._world.tick

    def _own(self, slot):
        try:
            view = self._world.observe(slot)
        except KeyError as exc:
            raise ValueError("unknown slot") from exc
        return {unit.id: unit for unit in view.own}

    def owner(self, slot, actor):
        """A closing lease still blocks handover until its fallback is settled."""
        return self._owners.get((slot, actor))

    def grant(self, slot, controller, actors, *, kind, ttl):
        tick = self._open()
        actors = tuple(actors)
        if (not isinstance(controller, str) or not controller.strip() or
                type(slot) is not int or type(ttl) is not int or ttl <= 0 or not actors or
                any(type(k) is not int for k in actors) or len(set(actors)) != len(actors) or
                kind not in ("squad", "queue") or (kind == "queue" and len(actors) != 1)):
            raise ValueError("invalid lease")
        own = self._own(slot)
        expected = {}
        for actor in sorted(actors):
            unit = own.get(actor)
            if not unit or unit.inside or not unit.finished:
                raise ValueError("unavailable actor")
            building = bool(self._world.rules.types[unit.kind].footprint)
            if (kind == "queue") != building or (building and unit.kind not in self._producers):
                raise ValueError("wrong actor kind")
            if self.owner(slot, actor):
                raise ValueError("actor already controlled")
            expected[actor] = unit.queue if building else unit.order
        lease = Lease(self._next, slot, controller, kind, tuple(expected), tick + ttl)
        self._next += 1
        self._states[lease] = _State(lease, expected)
        for actor in lease.actors:
            self._owners[slot, actor] = lease
        return lease

    def _active(self, lease):
        tick = self._open()
        state = self._states.get(lease)
        if not state or state.closing or tick >= lease.expires:
            raise ValueError("stale lease")
        return state

    def revoke(self, lease):
        """Withdraw authority. Does not refund or remove any installed production."""
        self._active(lease).closing = "revoked"

    def send(self, lease, sequence, orders, *, observed_tick):
        state = self._active(lease)
        if (type(observed_tick) is not int or observed_tick != self._world.tick or
                type(sequence) is not int or sequence <= state.sequence):
            raise ValueError("stale command")
        if state.pending:
            raise ValueError("one batch per tick")
        orders = tuple(orders)
        verbs = (("train", "research", "cancel") if lease.kind == "queue" else
                 ("attack", "move", "assault", "guard", "idle"))
        if any(not isinstance(o, Order) or type(o.actor) is not int or o.verb not in verbs or
               type(o.target) is not int or not isinstance(o.item, str) or
               (o.point is not None and (not isinstance(o.point, tuple) or len(o.point) != 2 or
                                         any(type(x) not in (int, float) for x in o.point))) for o in orders):
            raise ValueError("unsupported or mutable order")
        if tuple(sorted(o.actor for o in orders)) != lease.actors:
            raise ValueError("batch must cover exactly its actors")
        if orders[0].verb == "cancel":
            # The simulator cancels the queue head, never a named historical job.
            unit = self._own(lease.slot).get(orders[0].actor)
            state.cancel_queue = unit.queue if unit else ()
        state.issued, state.sequence, state.pending = observed_tick, sequence, orders

    def _check(self, state, own, tick):
        lease = state.lease
        if state.closing:
            return state.closing
        if tick >= lease.expires:
            return "timeout"
        if state.pending and state.issued != tick:
            return "stale_command"
        for actor in lease.actors:
            unit = own.get(actor)
            if not unit or unit.inside or not unit.finished:
                return "actor_lost"
            if not _consistent(lease.kind, state.expected[actor], unit):
                return "control_lost"
            if state.pending and state.pending[0].verb == "cancel" and unit.queue != state.cancel_queue:
                return "queue_changed"
            state.expected[actor] = unit.queue if lease.kind == "queue" else unit.order
        return ""

    def flush(self):
        """Install a single simultaneous batch. A receipt does not imply completion."""
        tick = self._open()
        self._closed_tick = tick
        slots = sorted({lease.slot for lease in self._states})
        own = {slot: self._own(slot) for slot in slots}
        events = []
        outgoing = defaultdict(list)
        packets = {}
        closing = set()

        def record(lease, status, reason="", order=None, sequence=0):
            events.append(Receipt(tick, lease, sequence, status, order, reason))

        for lease, state in self._states.items():
            units = own[lease.slot]
            reason = self._check(state, units, tick)
            sequence, orders = state.sequence, state.pending
            state.pending = ()
            if reason:
                if reason == "revoked" or not state.closing:
                    record(lease, "revoked", reason)
                for order in orders:
                    record(lease, "cancelled", reason, order, sequence)
                state.closing = "fallback"
                closing.add(lease)
                # A queue needs no compensating command. Paid work continues.
                orders = tuple(Order(actor, "guard") for actor in lease.actors
                               if lease.kind == "squad" and actor in units and not units[actor].inside)
                sequence = 0
            for order in orders:
                outgoing[lease.slot].append(order)
                packets[lease.slot, order.actor] = (lease, sequence, order)

        replies = defaultdict(list)
        missing = "missing_reply"
        if outgoing:
            try:
                for slot, actor, error in self._world.issue(dict(outgoing)):
                    replies[slot, actor].append(error)
            except TimeoutError:
                # Some commands may already have committed. Never replay paid work.
                missing = "reply_timeout"
        after = {slot: self._own(slot) for slot in outgoing}
        failed = set()
        for key, (lease, sequence, order) in packets.items():
            state = self._states[lease]
            received = replies[key]
            unit = after[lease.slot].get(order.actor)
            expected = (_queued(state.expected[order.actor], order)
                        if lease.kind == "queue" else order)
            if len(received) != 1:
                status, error = "unknown", missing if not received else "duplicate_reply"
            elif received[0]:
                status, error = "rejected", received[0]
            elif (not unit or (unit.queue if lease.kind == "queue" else unit.order) != expected or
                  (order.verb == "cancel" and not state.expected[order.actor])):
                status, error = "unknown", "inconsistent_reply"
            else:
                status, error = "accepted", ""
                state.expected[order.actor] = expected
            record(lease, status, error, order, sequence)
            if status != "accepted":
                failed.add(lease)

        for lease in tuple(self._states):
            if lease in failed:
                if lease not in closing:
                    record(lease, "revoked", "dispatch_failed")
                    self._states[lease].closing = "fallback"
                # Keep the reservation. Retry only the idempotent guard next tick.
                continue
            if lease in closing:
                for actor in lease.actors:
                    del self._owners[lease.slot, actor]
                del self._states[lease]
                reason = "preserve_queue" if lease.kind == "queue" else "hold"
                if not any(k in own[lease.slot] and not own[lease.slot][k].inside for k in lease.actors):
                    reason = "actor_lost"
                record(lease, "released", reason)
        return tuple(events)

    def step(self):
        events = self.flush()
        self._world.step()
        return events
