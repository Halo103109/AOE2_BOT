"""Optional, non-blocking observation of one local decision. No game or service I/O.

Use one Advisor per seat and one owner thread for poll/reload. Only the trusted
callable runs on a daemon thread. It receives the allowlisted JSON string alone.
The transport must supply its own I/O limits. A stuck worker disables new calls
for that seat without delaying local play or spawning replacement workers.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from queue import Empty, Queue
from threading import Thread
from time import monotonic_ns

from .protocol import require
from .shadow import ALLOWED, Menu, Observation, Shadow, number

SCHEMA = "ab.advisory.v1"


@dataclass(frozen=True, slots=True)
class Report:
    reason: str
    local_id: int | None
    proposed_id: int | None = None
    sequence: int | None = None
    generation: int | None = None
    version: int | None = None
    digest: str | None = None
    elapsed_game_s: int | None = None
    elapsed_wall_ns: int | None = None


def _request_digest(ticket, shadow):
    # A local correlation key, never a credential or model-visible capability.
    data = (SCHEMA, ticket.session.run, ticket.session.seat, ticket.generation,
            ticket.sequence, ticket.game_s, ticket.monotonic_ns, shadow.game_ttl,
            shadow.wall_ttl, ticket.menu.producer, ticket.menu.version, ticket.menu.payload())
    return sha256(json.dumps(data, separators=(",", ":")).encode("ascii")).hexdigest()


def _call(ask, payload, mailbox):
    try:
        text = ask(payload)
        if text is not None and (type(text) is not str or len(text) > 96 or not text.isascii()):
            text = ""
    except Exception:
        # Do not expose a provider's error string, authentication material or raw response.
        text = None
    mailbox.put_nowait(text)


def range_menu(trace, *, index, version, seat, generation, match):
    """Project an actual local pick and its *prefix* mask. Lazy SIM import.

    Supply a newly computed trace for the current state, or None to revoke.
    Never recover choices from the old menu, a stale receipt, or the referee.
    """
    if trace is None:
        return None
    from opening_policy.choice import Trace
    require(type(trace) is Trace and number(index) and number(version, 1), "bad trace binding")
    o = trace.opening
    require((o.seat, o.generation, o.match) == (seat, generation, match), "foreign trace")
    if index >= len(trace.actions):
        return None
    step = o.step(trace.actions[:index])
    pick = trace.actions[index]
    require(pick in step.legal, "illegal local action")
    names = {unit: key for key, unit in ALLOWED.items()}
    if pick.domain != "production" or pick.verb != "train" or pick.item not in names:
        return None
    choices = tuple(sorted(names[a.item] for a in step.legal
                           if a.actor == pick.actor and a.domain == "production"
                           and a.verb == "train" and a.item in names))
    return Menu(pick.actor, version, step.state.age, step.available, step.remaining_pop,
                choices, names[pick.item])


class Advisor:
    """Diagnostics only. Neither the callback nor a Report can submit a command."""

    def __init__(self, session, ask, *, match, generation=1, game_ttl=30, wall_ttl=10):
        require(callable(ask) and type(match) is str and match, "bad advisor binding")
        self._match = match
        self._ask = ask
        self._shadow = Shadow(session, generation=generation, game_ttl=game_ttl, wall_ttl=wall_ttl)
        self._worker = self._mailbox = None

    def reload(self, generation):
        # An old worker retains its private return slot, never a newer ticket.
        self._shadow.reload(generation)

    def poll_trace(self, trace, *, index, version, tick, hz, wall_ns=None, request=False):
        """Match a fresh trace to the seat and caller's authoritative clock.

        A foreign, stale, or illegal selection revokes any outstanding request.
        The trusted caller advances the producer version even on A→B→A changes.
        """
        require(number(tick) and number(hz, 1), "invalid tick")
        s = self._shadow
        try:
            live = range_menu(trace, index=index, version=version, seat=s.session.seat,
                              generation=s.generation, match=self._match)
            if trace is not None:
                o = trace.opening
                require((o.tick, o.state.tick, o.state.hz) == (tick, tick, hz), "stale trace")
        except ValueError:
            self.poll(None, game_s=tick // hz, wall_ns=wall_ns)
            return Report("invalid_trace", None)
        return self.poll(live, game_s=tick // hz, wall_ns=wall_ns, request=request)

    def poll(self, live, *, game_s, wall_ns=None, request=False):
        """Inspect one event without waiting for a response or queuing more work.

        Passing None revokes the ticket. A changed menu is never silently retried.
        One poll can finish an earlier request OR launch a new one, never both.
        """
        require((live is None or type(live) is Menu) and type(request) is bool, "bad event")
        wall_ns = monotonic_ns() if wall_ns is None else wall_ns
        s = self._shadow
        clock = dict(game_s=game_s, wall_ns=wall_ns)
        local = live.default_id if live is not None else None
        ticket = s.current

        def report(obs):
            return Report(obs.reason, obs.local_id, obs.proposed_id, ticket.sequence,
                          ticket.generation, ticket.menu.version, _request_digest(ticket, s),
                          game_s - ticket.game_s, wall_ns - ticket.monotonic_ns)

        if ticket is not None:
            dropped = s.check(ticket, live, **clock)
            if dropped is not None:
                return report(dropped)
            if self._worker.is_alive():
                return report(Observation("pending", local))
            try:
                reply = self._mailbox.get_nowait()
            except Empty:
                reply = None
            self._worker = self._mailbox = None
            return report(s.observe(ticket, reply, live, **clock))

        s.clock(game_s, wall_ns)
        if self._worker is not None:
            if self._worker.is_alive():
                return Report("busy", local)
            self._worker = self._mailbox = None  # discard any late result
        if not request:
            return Report("idle", local)
        if live is None or len(live.choices) < 2 or not live.free_population:
            return Report("no_alternative", local)

        ticket, payload = s.open(live, **clock)
        self._mailbox = Queue(maxsize=1)
        try:
            self._worker = Thread(target=_call, args=(self._ask, payload, self._mailbox),
                                  daemon=True, name="advisory")
            self._worker.start()
        except (RuntimeError, OSError):
            self._worker = self._mailbox = None
            return report(s.observe(ticket, None, live, **clock))
        return report(Observation("sent", local))
