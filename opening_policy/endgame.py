"""After-play proof for the interval between first defeat and final settlement.

A commit is real even when neither seat can issue orders. Only the suffix
starting with the commit *containing* the first defeat needs extra evidence.
No referee facts from this module enter a policy observation or a reward.
"""
from __future__ import annotations

from dataclasses import dataclass

from .menu import check

SEATS = (1, 2)


@dataclass(frozen=True)
class Tail:
    interval: int
    defeats: tuple[tuple[int, int], ...]  # (tick, owner) from the single referee export
    steps: tuple[tuple[int, int, tuple[int, ...]], ...]  # start, stop, active at start

    def verify(self, seat, tick, target, *, commits=None, decisions=None):
        """Reconstruct active seats, the exact decision count and any silent suffix."""
        check(type(self.interval) is int and self.interval > 0 and type(tick) is int
              and type(seat) is int and seat in SEATS and type(self.defeats) is tuple
              and 1 <= len(self.defeats) <= 2 and type(self.steps) is tuple and self.steps,
              "invalid defeat proof")
        deaths = {}
        prior = 0
        for item in self.defeats:
            check(type(item) is tuple and len(item) == 2, "invalid defeat row")
            t, owner = item
            check(type(t) is type(owner) is int and owner in SEATS and owner not in deaths
                  and 0 < t <= tick and prior <= t, "invalid or repeated defeat")
            deaths[owner] = t
            prior = t
        natural = "draw" if len(deaths) == 2 else "loss" if seat in deaths else "win"
        check(target in (natural, "unresolved"), "result contradicts defeats")
        awake = []
        previous = None
        for row in self.steps:
            check(type(row) is tuple and len(row) == 3, "invalid closing step")
            start, stop, active = row
            check(type(start) is type(stop) is int and 0 <= start < stop <= tick
                  and stop - start <= self.interval and type(active) is tuple
                  and all(type(k) is int for k in active)
                  and active == tuple(k for k in SEATS if deaths.get(k, tick) > start),
                  "invalid closing clock or seats")
            if previous is None:
                check(start < self.defeats[0][0] <= stop, "missing first defeat boundary")
            else:
                check(start == previous, "discontinuous closing clock")
            if seat in active:
                awake.append((start, stop))
            else:
                # The ordinary rule opponent has no policy grants to shorten a beat.
                check(stop == tick or stop - start == self.interval, "short silent commit")
            previous = stop
        check(previous == tick, "missing final commit")
        silent = len(self.steps) - len(awake)
        if commits is None:
            check(type(decisions) is tuple, "missing decision clock")
            commits = len(decisions) + silent
        check(type(commits) is int and 0 < commits <= tick, "invalid commit count")
        prefix = commits - len(self.steps)
        check(0 <= prefix <= self.steps[0][0] <= prefix * self.interval,
              "impossible prefix clock")
        if decisions is not None:
            check(len(decisions) == commits - silent and all(
                d.trace.opening.seat == seat and d.trace.opening.tick == start
                and d.ticks == stop - start
                for d, (start, stop) in zip(decisions[prefix:], awake, strict=True)),
                "wrong closing decisions")
        return commits - silent


def settle(events, timeline, *, interval, tick, seat, target, decisions, survivors):
    """Run once after terminal. Join real host submissions to the actual defeat ticks."""
    check(events[-1]["event"] == "ended", "events after terminal")
    defeats = []
    lost = set()
    for e in events:
        if e["event"] == "defeated":
            check(type(e.get("actor")) is int and e["actor"] == 0
                  and type(e.get("owner")) is int, "wrong defeat event")
            defeats.append((e["tick"], e["owner"]))
            lost.add(e["owner"])
        elif e["event"] in ("accepted", "rejected"):
            check(e["owner"] in SEATS and e["owner"] not in lost, "order after defeat")
    if survivors is not None:  # Native seat view. Receipt-only fixtures have no such view.
        check(survivors == tuple(k for k in SEATS if k not in lost)
              and (defeats or target == "unresolved"), "unproved terminal survivors")
    first = defeats[0][0] if defeats else tick + 1
    index = 0
    for _, stop, active in timeline:
        if stop >= first:
            break
        check(active == SEATS, "missing seat before defeat")
        index += 1
    if not defeats:
        return None
    tail = Tail(interval, tuple(defeats), tuple(timeline[index:]))
    tail.verify(seat, tick, target, commits=len(timeline), decisions=decisions)
    return tail
