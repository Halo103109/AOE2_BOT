"""Offline terminal-credit diagnostics, independent of the historical PPO contract.

One observation per real wake-up, not per sampled field. The caller must verify
provenance, partition, behavior probability, and host outcomes before training.
No parameter updates or differences of privileged game scores are used here.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from training.loop.rewards import terminal

FIXED = "fixed-0.95"
CLOCK = "game-half-life-900s"
FULL = "monte-carlo"
SCHEDULES = (FIXED, CLOCK, FULL)


@dataclass(frozen=True)
class Wake:
    match: str
    generation: int
    seat: int
    policy: str
    tick: int
    hz: int
    critic: float
    choice: bool

    @classmethod
    def from_trace(cls, trace, *, policy, critic):
        if trace.greedy:
            raise ValueError("evaluation has no behavior sample")
        opening = trace.opening
        return cls(opening.match, opening.generation, opening.seat, policy, opening.tick,
                   opening.state.hz, critic, trace.trainable)

    @property
    def stream(self):
        return self.match, self.generation, self.seat, self.policy, self.hz


@dataclass(frozen=True)
class Credit:
    tick: int
    seconds: float
    choice: bool
    advantage: float
    value_target: float
    terminal_coefficient: float


@dataclass(frozen=True)
class Review:
    stream: tuple
    target: str
    stop_tick: int
    schedule: str
    wake_count: int
    rows: tuple[Credit, ...]


def review(wakes, *, target, stop_tick, schedule):
    """Compare fixed, elapsed-time and full-return GAE at gamma=1.

    The coefficient multiplies the *last TD residual*, not the full information
    available to an early decision. No fictitious extra decision at episode end.
    """
    wakes = tuple(wakes)
    if not wakes or schedule not in SCHEDULES or type(stop_tick) is not int:
        raise ValueError("need a complete registered schedule and timeline")
    score = terminal(target)  # rejects faults. Unresolved has no fitted target.
    horizon = stop_tick
    stream = wakes[0].stream
    out = []
    carry, coefficient, future = 0., 1., None
    for w in reversed(wakes):
        if (w.stream != stream or not all(type(s) is str and s for s in (w.match, w.policy))
                or not all(type(x) is int for x in (w.generation, w.seat, w.hz, w.tick))
                or w.seat < 1 or w.generation < 0 or w.hz <= 0 or not 0 <= w.tick < horizon
                or type(w.choice) is not bool or type(w.critic) not in (float, int)
                or not isfinite(w.critic)):
            raise ValueError("foreign stream or invalid wake")
        seconds = (horizon - w.tick) / w.hz
        horizon = w.tick
        if score is None:
            continue
        if future is None:
            carry = 2 * score - 1 - w.critic
        else:
            lam = .95 if schedule == FIXED else 1. if schedule == FULL else 2 ** (-seconds / 900)
            carry = future - w.critic + lam * carry
            coefficient *= lam
        value_target = w.critic + carry
        if not isfinite(carry) or not isfinite(value_target):
            raise ValueError("non-finite targets")
        out.append(Credit(w.tick, seconds, w.choice, carry, value_target, coefficient))
        future = w.critic
    return Review(stream, target, stop_tick, schedule, len(wakes), tuple(reversed(out)))
