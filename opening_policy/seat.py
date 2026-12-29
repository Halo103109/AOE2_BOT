"""Two-phase per-seat callback. No loop, environment step or parameter update."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

from .audit import Outcome, audit
from .choice import Trace, choose
from .credit import Wake
from .menu import Opening, check


def stream_seed(root, opening):
    stream = f"{root}/{opening.generation}/{opening.seat}/{opening.tick}"
    return int.from_bytes(sha256(stream.encode("ascii")).digest(), "big")


@dataclass(frozen=True)
class Result:
    trace: Trace
    outcomes: tuple[Outcome, ...]
    wake: Wake | None  # credit diagnostic only. Never a training permit.


class SeatPolicy:
    """One frozen policy for one seat and load generation.

    Pass this callable as the seat's wake callback. After the host commits,
    call settle(record) once. Discard the instance on an uncertain host write,
    match change or reload. A trusted adapter may supply visible terrain.
    """
    def __init__(self, rules, *, match, generation, seat, version, seed, ttl,
                 score, critic, greedy=False, temperature=1.):
        check(all(type(s) is str and s for s in (match, version)), "missing version")
        check(all(type(n) is int for n in (generation, seat, seed, ttl)) and
              generation >= 0 and seat >= 1 and ttl > 0, "invalid seat configuration")
        self.rules = rules
        self.identity = match, generation, seat
        self.version, self.seed, self.ttl = version, seed, ttl
        self.score, self.critic = score, critic
        self.greedy, self.temperature = greedy, temperature
        self._pending = None
        self._next_tick = 0

    def _check_frame(self, frame):
        check(self._pending is None, "unsettled proposal")
        beat = frame.beat
        check((beat.match_id, beat.generation, frame.view.owner) == self.identity,
              "foreign seat or generation")
        check(beat.tick >= self._next_tick, "stale callback")

    def _sample(self, menu):
        # Value is computed before any sampled field. No replies or host objects.
        value = self.critic(menu.step())
        check(type(value) in (int, float) and isfinite(value), "invalid pre-action critic")
        # Caller assigns a seed per game. A random host UUID must not perturb replay.
        seed = stream_seed(self.seed, menu)
        trace = choose(menu, self.score, seed=seed, greedy=self.greedy, temperature=self.temperature)
        wake = None if self.greedy else Wake.from_trace(trace, policy=self.version, critic=value)
        return trace, wake

    def __call__(self, frame, *, buildable=()):
        self._check_frame(frame)
        tiles = frozenset(buildable)
        menu = Opening.from_frame(frame, self.rules, buildable=tiles)
        trace, wake = self._sample(menu)
        requests = menu.requests(frame, self.rules, trace.actions, ttl=self.ttl, buildable=tiles)
        self._pending = trace, wake
        return requests

    def settle(self, record, *, window=None):
        check(self._pending is not None, "no pending proposal")
        trace, wake = self._pending
        outcomes = audit(trace, record, window=window)
        self._next_tick = record.beat.tick + record.ticks
        self._pending = None
        return Result(trace, outcomes, wake)
