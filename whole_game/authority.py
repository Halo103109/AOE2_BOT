"""One seat's leases and one beat's arbitration. No access to Session or World."""
from __future__ import annotations

from dataclasses import replace

from sim import Order
from sim.model import amended
from tools.task_host_adapter import HostRawSnapshot, IdentityTracker, RawOwnUnitSample
from tools.task_model import LeaseDirective, LeaseKind
from training.tasks.schema import CANDIDATE_SLOT_IDS
from .orders import Orders, check
from .protocol import (DOMAINS, MODES, QUEUE, VERBS, Command, Event, Grant, Request, SeatFrame)

TASK_SLOTS = {"continue_current", "interrupt_pause", "yield_to_base"} & set(CANDIDATE_SLOT_IDS)


class Authority:
    def __init__(self, match_id, seat, modes):
        check(modes.keys() <= set(DOMAINS) and all(m in MODES and m != "fallback"
                                                    for m in modes.values()), "invalid-modes")
        self.modes = {d: modes.get(d, "rule") for d in DOMAINS}
        self.controlled = "policy" in self.modes.values()
        self.tracker = IdentityTracker(match_id, seat)
        self.grants = {}
        self.sequence = 0

    def observe(self, view, orders):
        units = tuple(RawOwnUnitSample(
            u.id, u.kind, u.pos, u.hp, orders.types[u.kind].hp, u.finished, bool(u.inside),
            any(u.kind in sites for sites in orders.sites.values()), u.order.verb, u.order.target,
            u.order.point, u.order.item, u.queue,
        ) for u in view.own)
        rollback, reset, _retired, _rotated = self.tracker.update(
            HostRawSnapshot(self.tracker.match_id, view.owner, view.tick, view.hz, own_units=units))
        check(not rollback and not reset, "clock-or-match-fault")


class Proposal:
    """A private working copy of Authority is published only after the barrier."""
    def __init__(self, state, beat, view, rules, replies, faults, span):
        self.state, self.beat, self.view = state, beat, view
        self.seat, self.grants = view.owner, state.grants
        self.orders = Orders(view, rules)
        self.events, self.writes, self.touched = [], {}, set()
        self.closing, self.span = {}, span
        self.replies = replies
        state.observe(view, self.orders)
        for actor, grant in tuple(self.grants.items()):
            u = self.orders.units.get(actor)
            if not u or u.inside or not u.finished or grant.unit_generation != self._generation(actor):
                self._close(grant, "actor-lost")
            elif beat.tick >= grant.expires:
                self._close(grant, "expired")
            elif grant.phase == "fallback":
                self._rotate(grant, "paused", "fallback-ended")
        for reply in replies:
            cmd = reply.command
            if not reply.accepted and cmd.grant is not None:
                self._fault(cmd.grant, "host-rejected")
        for grant in faults:
            self._fault(grant, "host-timeout")

    def _generation(self, actor):
        return self.state.tracker.unit_track(actor).unit_generation

    def frame(self):
        return SeatFrame(self.beat, self.view, self.state.modes, self.grants, self.replies)

    def _rotate(self, old, phase, reason, request=None, expires=None):
        actor = old.actor if old else request.actor
        domain = old.domain if old else request.domain
        self.state.sequence += 1
        seq = self.state.sequence
        ident = old.lease.lease_id if old else seq
        end = expires if expires is not None else old.expires
        source = "fallback" if phase == "fallback" else "policy"
        ttl = end - self.beat.tick
        lease = LeaseDirective(
            "grant", self.beat.match_id, self.seat, f"{self.beat.generation}/{self.seat}/{ident}",
            ident, seq, None, source, LeaseKind.QUEUE if domain in QUEUE else LeaseKind.SQUAD,
            (actor,), min(ttl, self.span) if phase == "fallback" else ttl, reason,
            execution_stage="sim_authority",
        )
        target = old.target if old else None
        if request and request.candidate:
            target = request.candidate.orders[0]
        grant = Grant(lease, self.beat.generation, self._generation(actor), domain,
                      old.goal if old else request.goal, end, target, phase)
        self.grants[actor] = grant
        self.events.append(Event(reason, actor, request, grant))
        return grant

    def _write(self, grant, order):
        check(order.actor == grant.actor and order.actor not in self.writes, "duplicate-writer")
        lease = grant.lease
        decision = f"{lease.task_id}/{self.beat.tick}/{lease.grant_seq}"
        self.writes[order.actor] = Command(self.beat, self.seat, lease.controller, order,
                                           grant, decision, lease.grant_seq)

    def _hold(self, grant):
        # No cancellation, refund or re-queue on any lifecycle transition.
        if grant.domain not in QUEUE:
            verb = "guard" if grant.domain in ("scouting", "tactics") else "idle"
            order = Order(grant.actor, verb)
            current = self.orders.units[grant.actor].order
            if current.verb != "idle" and current != order:
                self._write(grant, order)

    def _close(self, grant, reason, request=None):
        actor = grant.actor
        self.touched.add(actor)
        self.state.sequence += 1
        revoked = replace(grant.lease, directive_kind="revoke", reason=reason,
                          revoke_seq=self.state.sequence)
        self.events.append(Event(reason, actor, request, replace(grant, lease=revoked)))
        del self.grants[actor]
        # The old capability is gone. A compensating hold, if needed,
        # must have its own sequence and must never name another actor.
        if (grant.target is not None and grant.domain not in QUEUE and reason in ("expired", "revoke")
                and self.orders.units[actor].order.verb not in ("idle", "guard")):
            closing = self._rotate(grant, "fallback", "stop-on-release",
                                   expires=self.beat.tick + self.span)
            self._hold(closing)
            self.closing[actor] = self.grants.pop(actor)

    def _fault(self, grant, reason):
        actor = grant.actor
        if self.grants.get(actor) != grant or grant.phase != "active" or actor in self.touched:
            self.events.append(Event("stale-fault", actor, grant=grant))
            return
        self.touched.add(actor)
        fallback = self._rotate(grant, "fallback", reason)
        if grant.target is not None:
            self._hold(fallback)

    def apply(self, requests):
        for req in requests:
            check(type(req) is Request and type(req.actor) is int, "malformed-request")
            try:
                self._apply(req)
            except ValueError as exc:
                self.events.append(Event(str(exc), req.actor, req))

    def _apply(self, req):
        actor, domain, op = req.actor, req.domain, req.operation
        check(type(req.seat) is int and req.seat == self.seat, "wrong-seat")
        check(req.beat == self.beat, "stale-beat")
        check(domain in VERBS, "unsupported")
        mode = self.state.modes[domain]
        check(mode in ("policy", "shadow"), mode)
        self.orders.actor(domain, actor)
        old = self.grants.get(actor)
        if op in ("claim", "wait"):
            check(req.prior is None and (not old or mode == "shadow"), "actor-conflict")
            check(type(req.goal) is str and req.goal.strip(), "missing-goal")
        else:
            check(op in TASK_SLOTS or op in ("resume", "renew", "revoke"), "unsupported")
            check(old and old == req.prior and old.domain == domain and old.goal == req.goal,
                  "stale-grant")
            mode = self.state.modes["lifecycle"]
            check(mode in ("policy", "shadow"), mode)
            check(op != "resume" or old.phase == "paused", "not-paused")
            check(op != "interrupt_pause" or old.phase == "active", "not-active")
        if op in ("claim", "wait", "renew"):
            check(type(req.ttl) is int and req.ttl > 0, "bad-ttl")
            end = self.beat.tick + req.ttl
            check(op != "renew" or end > old.expires, "not-extension")
        else:
            check(req.ttl is None, "unexpected-ttl")
            end = old.expires
        if op == "claim" or (op == "resume" and domain not in QUEUE):
            order = self.orders.compile(req)
            check(op != "resume" or order.verb != "build", "no-repeat-payment")
        else:
            check(req.candidate is None, "unexpected-order")
            order = None
        if mode == "shadow":
            self.events.append(Event("shadow", actor, req))
            return
        check(actor not in self.touched, "actor-conflict")
        if order is not None:
            self.orders.debit(order)
        self.touched.add(actor)
        if op == "continue_current":
            self.events.append(Event(op, actor, req, old))
        elif op in ("revoke", "yield_to_base"):
            self._close(old, op, req)
        else:
            phase = old.phase if op == "renew" else "active"
            if op == "interrupt_pause":
                phase = "paused"
            grant = self._rotate(old, phase, op, req, end)
            if order is not None:
                self._write(grant, order)
            elif op == "interrupt_pause":
                self._hold(grant)

    def rule_view(self):
        """Governor.queue takes the first free producer in observation order."""
        held = {actor for actor, grant in self.grants.items() if grant.domain in QUEUE}
        if not held:
            return self.view
        # Stable order within each group. Keep real jobs, population, prerequisites,
        # drop-offs and unload eligibility. Never reorder the policy's own View.
        own = tuple(sorted(self.view.own, key=lambda unit: unit.id in held))
        return amended(self.view, own=own)

    def merge(self, base):
        """Defend leases even with no wake-up, no new orders, or a paid queue."""
        out = list(self.writes.values())
        for cmd in out:
            actor = cmd.order.actor
            owner = self.grants.get(actor) or self.closing.get(actor)
            check(owner == cmd.grant and owner.expires > self.beat.tick
                  and owner.lease.seat == self.seat and owner.generation == self.beat.generation
                  and owner.unit_generation == self._generation(actor), "lost-authority")
        paid = any(c.order.verb in ("train", "build", "research") for c in out)
        for order in base:
            actor = order.actor
            grant = self.grants.get(actor) or self.closing.get(actor)
            # Passenger release is independent of an otherwise idle TC queue.
            if actor in self.writes or (grant and not (grant.domain in QUEUE and order.verb == "unload")):
                self.events.append(Event("reserved", actor, grant=grant, blocked=order))
                continue
            if paid:
                try:
                    self.orders.debit(order)
                except ValueError as exc:
                    self.events.append(Event(str(exc), actor, blocked=order))
                    continue
            out.append(Command(self.beat, self.seat, "rule", order))
        check(len({c.order.actor for c in out}) == len(out), "duplicate-actor")
        return tuple(out)
