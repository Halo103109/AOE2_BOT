"""The only live writer in WHOLE-01. No World access or policy-driven clock."""
from collections import Counter
from copy import deepcopy
from uuid import uuid4

from sim import startup
from sim.session import Session
from sim.settlement import Governor
from sim.world import command_engine
from tools.task_model import HostReceipt, ReceiptStatus
from .authority import Authority, Proposal
from .orders import check
from .protocol import Beat, Record, Reply

# sim.startup hashes Python sources, independently of package path and line endings.
SIM_REVISION = "4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb"
SIM_SOURCE = "9b296621c2c0248b516ebb423a23cb5c678577c71c0f4871d45b5c16d63170af"


class _SeatGovernor(Governor):
    """Use only the seat's contacts for combat on any policy-enabled seat."""

    def __init__(self, native):
        # The pinned Decisions.fight indexes opponents even before checking memory.
        # Give it one non-secret placeholder. Never submit a blind search offset.
        super().__init__(native.grid.rows, native.rules, native.book, native.name,
                         native.home, (native.home,), native.cap, native.facing)

    def __call__(self, view):
        orders = super().__call__(view)
        recent = {e.pos for e in view.memory if e.owner not in view.allies
                  and 0 <= view.tick - e.tick < 45 * view.hz}
        return [o for o in orders if o.verb != "assault" or o.point in recent]


def _serials(view):
    return {actor: (count, tick) for actor, count, tick in view.commands}


def _resolve(before, frame, commands):
    """Correlate the simultaneous return exactly once. Never infer acceptance from motion."""
    check(frame.orders == tuple(c.order for c in commands) and len(frame.receipts) == len(commands),
          "missing-or-duplicate-receipt")
    old, new = _serials(before), _serials(frame.view)
    own = {u.id for u in frame.view.own}
    result = []
    for cmd, raw in zip(commands, frame.receipts, strict=True):
        actor = cmd.order.actor
        check(cmd.seat == before.owner == frame.view.owner and cmd.beat.tick == before.tick
              and (actor, cmd.order.verb) == (raw.actor, raw.verb), "wrong-receipt")
        # serial isn't a dataclass field. Rejected orders have no serial.
        serial = getattr(raw, "serial", None)
        expected = (old.get(actor, (0,))[0] + 1, before.tick)
        check(serial == (expected if raw.accepted else None), "unknown-or-stale-serial")
        if raw.accepted:
            old[actor] = expected
        receipt = None
        if cmd.grant:
            lease = cmd.grant.lease
            check(raw.accepted or cmd.grant.phase == "active", "unconfirmed-hold")
            receipt = HostReceipt(
                f"{lease.match_id}/{cmd.decision}/{cmd.sequence}", lease.match_id, cmd.seat,
                before.tick, lease.lease_id, lease.grant_seq, cmd.sequence,
                ReceiptStatus.ACCEPTED if raw.accepted else ReceiptStatus.REJECTED,
                actor, raw.verb, raw.reason, cmd.decision,
            )
        result.append(Reply(cmd, serial, raw.accepted, raw.reason, receipt))
    check(new == {k: v for k, v in old.items() if k in own}, "unattributed-write")
    return tuple(result)


def _settle(governor, previous, view, proposed, replies):
    """Governor writes retry/worker memory inside __call__, before seeing the barrier."""
    accepted = {r.command.order for r in replies if r.command.source == "rule" and r.accepted}
    for order in proposed:
        if order in accepted:
            continue
        if order.verb == "build" and governor.retry_s:
            governor.placements[view.owner].pop((order.item, order.point), None)
        if order.actor not in previous.carriers:
            governor.carriers = governor.carriers - {order.actor}
        if governor.attempts:
            governor.attempts.leaving.pop(order.actor, None)


class WholeGame:
    """Fresh, pinned Governor sessions. Callbacks only receive copies of their SeatFrame."""
    def __init__(self, config, *, seed, modes=None, book=None, reverse=False):
        check(startup.ENGINE == SIM_SOURCE, "unsupported-sim")
        check(type(reverse) is bool, "bad-reverse")
        session = Session.match(config, seed=seed, book=book, reverse=reverse)
        check(all(type(session._native.get(k)) is Governor for k in session.seats)
              and not session._spec["book"].get("systems"), "unsupported-controller-or-systems")
        self._session = session.control(manual=session.seats)
        self._governors = deepcopy(session._native)
        self._modes = deepcopy(modes or {})
        check(all(type(k) is int and k in session.seats for k in self._modes), "unknown-seat")
        self._match_id = uuid4().hex
        self._busy = self._failed = False
        self._saved = None
        self._reset(1)
        for seat, state in self._states.items():
            if state.controlled:
                self._governors[seat] = _SeatGovernor(self._governors[seat])

    def _reset(self, generation):
        self._beat = Beat(self._match_id, generation, self._session.tick)
        self._states = {k: Authority(self._match_id, k, self._modes.get(k, {}))
                        for k in self._session.seats}
        self._feedback = {k: () for k in self._session.seats}
        self._previous = None
        self._time = Counter()

    @property
    def beat(self):
        return self._beat

    @property
    def seconds(self):
        return {key: ticks / self._session.hz for key, ticks in self._time.items()}

    def frame(self, seat):
        return self._session.frame(seat)

    def _ready(self):
        s = self._session
        check(not self._busy and not self._failed, "busy-or-invalidated")
        check(s.tick == self.beat.tick and s.manual == s.seats and s.required == s.active
              and command_engine() is None, "unsupported-clock-or-writer")

    def save(self):
        """One trusted in-memory checkpoint. Manual replay cannot rebuild Governor memory."""
        self._ready()
        self._saved = self._session.dumps(), self._session.checksum, deepcopy(self._governors)

    def reload(self):
        """Replay the recording. A new generation starts without lease or reply rights."""
        self._ready()
        check(self._saved is not None, "no-checkpoint")
        data, checksum, governors = self._saved
        self._session = Session.loads(data, expected=checksum)
        self._governors = deepcopy(governors)
        self._reset(self.beat.generation + 1)

    def step(self, beat, wake=None, *, faults=None, ticks=None):
        """wake maps seats to proposal functions. Omitted seats do not run policy code.

        faults names exact grants timed out by the host. No timeout is inferred from silence.
        A barrier ends no later than its earliest live deadline.
        """
        self._ready()
        check(beat == self.beat and not self._session.done, "closed-beat")
        self._busy = True
        try:
            return self._advance(wake or {}, faults or {}, ticks)
        finally:
            self._busy = False

    def _read(self, seat):
        """A loaded Session may still display old replies. They have no new-generation inbox."""
        replies = self._feedback[seat]
        if self._previous is None:
            check(not replies, "archived-reply")
            return ()
        raw = self._session.receipts(seat)
        check(len(replies) == len(raw), "missing-or-duplicate-receipt")
        for reply, receipt in zip(replies, raw, strict=True):
            cmd = reply.command
            check(cmd.beat == self._previous and cmd.seat == seat and
                  (cmd.order.actor, cmd.order.verb, reply.serial, reply.accepted, reply.reason)
                  == (receipt.actor, receipt.verb, receipt.serial, receipt.accepted, receipt.reason),
                  "stale-reply")
        return replies

    def _advance(self, wake, faults, ticks):
        s, beat = self._session, self.beat
        active = s.active
        check(all(type(k) is int and k in active for k in (*wake, *faults)), "inactive-seat")
        span = s.interval_ticks if ticks is None else ticks
        check(type(span) is int and span > 0, "bad-ticks")
        states, governors = deepcopy(self._states), deepcopy(self._governors)
        plans = {k: Proposal(states[k], beat, s.observe(k), governors[k].rules,
                             self._read(k), faults.get(k, ()), span) for k in active}
        # Materialize every generator before calling the first stateful Governor.
        requests = {k: deepcopy(tuple(wake[k](deepcopy(p.frame())))) if k in wake else ()
                    for k, p in plans.items()}
        base, commands = {}, {}
        for k, p in plans.items():
            p.apply(requests[k])
            base[k] = tuple(governors[k](p.rule_view()))
            commands[k] = p.merge(base[k])
            for grant in p.grants.values():
                span = min(span, grant.expires - beat.tick)
        batches = {k: tuple(c.order for c in row) for k, row in commands.items()}
        check(s.tick == beat.tick and s.manual == s.seats and tuple(batches) == s.required
              and command_engine() is None, "lost-barrier")
        # Fail closed after a possibly committed write. Never retry a partial receipt set.
        self._failed = True
        turn = s.step(batches, ticks=span)
        elapsed = turn.tick - beat.tick
        check(elapsed == span or (s.done and 0 < elapsed <= span), "bad-clock")
        records = {}
        for k, p in plans.items():
            replies = _resolve(p.view, s.frame(k), commands[k])
            if p.state.controlled:
                _settle(governors[k], self._governors[k], p.view, base[k], replies)
            modes = p.state.modes.copy()
            for domain, mode in modes.items():
                if mode == "policy":
                    owners = [g for g in (*p.grants.values(), *p.closing.values())
                              if domain in (g.domain, "lifecycle")]
                    if any(g.phase == "fallback" for g in owners):
                        modes[domain] = "fallback"
                    elif not owners:
                        modes[domain] = "rule"
                self._time[k, domain, modes[domain]] += elapsed
            records[k] = Record(beat, k, elapsed, k in wake, modes, p.grants.copy(),
                                tuple(p.events), replies)
        self._feedback = {k: row.replies for k, row in records.items()}
        self._previous = beat
        self._states, self._governors = states, governors
        self._beat = Beat(beat.match_id, beat.generation, turn.tick)
        self._failed = False
        return deepcopy(records)
