"""Closed-batch numerical review. No rollout, winner inference or checkpoint write.

The caller must supply independently verified endings and a predeclared family
partition. This layer does not certify simulator provenance or authorize a fit.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isclose

import numpy as np

from .credit import Wake, review
from .endgame import Tail
from .menu import assignments, check
from .memory import Recurrent, checked_frame, sequence
from .objective import objective, verify_behavior
from .treasury import authority


@dataclass(frozen=True)
class Episode:
    family: str
    split: str
    target: str
    stop_tick: int
    decisions: tuple
    tail: Tail | None = None


@dataclass(frozen=True)
class Summary:
    matches: int
    unresolved: int
    included_families: tuple[str, ...]
    wakes: int
    choices: int
    loss: float | None
    gradient: dict | None


STATUS = dict(reserve="reserved", release="released", wait="held", resume="resumed",
              continue_current="continued", interrupt_pause="paused", renew="renewed",
              yield_to_base="released")


def _check_episode(ep, reference, schedule, exclusive):
    check(type(ep.decisions) is tuple and ep.decisions, "missing episode")
    tick = 0
    history = ()
    memory = reference.zero() if type(reference) is Recurrent else None
    wakes = []
    for d in ep.decisions:
        trace, w = d.trace, d.wake
        menu = trace.opening
        check(menu.state.exclusive == exclusive, "changed execution contract")
        check(w is not None and not trace.greedy and type(d.ticks) is int and d.ticks > 0,
              "non-sampled or invalid interval")
        check(w == Wake.from_trace(trace, policy=reference.version, critic=w.critic)
              and menu.tick == tick == menu.state.tick and menu.state.history == history,
              "wrong behavior, history or clock")
        if memory is None:
            check(d.memory == d.memory_after == (), "unexpected memory")
            scorer = reference
        else:
            scorer, memory = checked_frame(reference, d, memory)
        check(isclose(scorer.critic(menu.step()), w.critic, rel_tol=1e-10, abs_tol=1e-10),
              "pre-action value mismatch")
        check(tuple(row.action for row in d.outcomes) == tuple(a for _, a in assignments(trace.actions))
              and menu.step(trace.actions).saving == d.saving, "missing action evidence")
        for row in d.outcomes:
            expected = "diverted" if row.action.diversion else STATUS.get(row.action.verb)
            check((row.status == expected if expected else row.status in ("accepted", "rejected"))
                  and row.payment != "price-mismatch",
                  "incomplete command evidence")
            if row.action.verb in ("build", "train", "research"):
                check(all(t is None or type(t) is int and tick <= t <= ep.stop_tick
                          for t in (row.completed, row.lost))
                      and sum(x is not None for x in (row.completed, row.lost, row.refund))
                      <= int(row.status == "accepted"), "invalid payment endpoint")
                check((row.status == "accepted" and row.payment == "paid"
                       and row.cost == row.action.cost)
                      or (row.status == "rejected" and row.payment == "not-charged"),
                      "unverified payment")
        verify_behavior(scorer, trace)
        tick += d.ticks
        s = menu.state
        history = (*history[-3:], (s.tick, s.stock, s.population, len(s.contacts),
                                   tuple((a.domain, a.verb, a.item) for a in trace.actions)))
        wakes.append(w)
    if ep.tail is None:
        check(tick == ep.stop_tick, "incomplete clock")
    else:
        check(type(ep.tail) is Tail, "foreign closing proof")
        ep.tail.verify(wakes[0].seat, ep.stop_tick, ep.target, decisions=ep.decisions)
    return review(wakes, target=ep.target, stop_tick=ep.stop_tick, schedule=schedule)


def inspect_batch(actor, reference, episodes, *, roster, held_out, schedule, exclusive=(), **settings):
    """One sampled seat per registered match, equal families then matches then wakes."""
    check(type(actor) is type(reference), "incompatible model types")
    exclusive = authority(exclusive)
    episodes = tuple(episodes)
    check(roster and all(type(k) is str and k and type(v) is str and v for k, v in roster.items()),
          "missing roster")
    check(not set(roster.values()).intersection(held_out), "family split overlaps")
    seen, included = set(), []
    for ep in episodes:
        check(ep.split == "train", "evaluation partition")
        report = _check_episode(ep, reference, schedule, exclusive)
        match = report.stream[0]
        check(roster.get(match) == ep.family and match not in seen, "wrong or repeated match")
        seen.add(match)
        if report.rows:
            included.append((ep, report))
    check(seen == set(roster), "incomplete roster")
    counts = Counter(e.family for e, _ in included)
    if not counts:
        return Summary(len(seen), len(seen), (), 0, 0, None, None)
    total = choices = 0
    loss = 0.
    gradient = {k: np.zeros_like(v) for k, v in actor.weights.items()}
    for ep, report in included:
        scale = 1. / (len(counts) * counts[ep.family] * len(report.rows))
        if type(actor) is Recurrent:
            result = sequence(actor, reference, ep.decisions, report.rows, **settings)
            total += len(report.rows)
            choices += sum(int(c.choice) for c in report.rows)
            loss += scale * result.loss
            for name, g in result.gradient.items():
                gradient[name] += scale * g
            continue
        for decision, credit in zip(ep.decisions, report.rows, strict=True):
            result = objective(actor, reference, decision.trace, advantage=credit.advantage,
                               value_target=credit.value_target, **settings)
            total += 1
            choices += int(credit.choice)
            loss += scale * result.loss
            for name, g in result.gradient.items():
                gradient[name] += scale * g
    check(np.isfinite(loss) and all(np.isfinite(g).all() for g in gradient.values()),
          "non-finite batch result")
    return Summary(len(seen), len(seen) - len(included), tuple(sorted(counts)),
                   total, choices, loss, gradient)
