"""Factored sampling and teacher forcing on immutable seat-local menus.

This is a policy boundary and a probability oracle. It does not optimize weights.
The scorer receives only a Query. It never receives a frame, host or referee.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, isclose, isfinite, log
from random import Random

from .menu import MAX_PLANS, STOP, Intent, Opening, Step, check


@dataclass(frozen=True)
class Query:
    step: Step
    field: str
    parameters: tuple
    options: tuple


@dataclass(frozen=True)
class Pick:
    field: str
    options: tuple
    index: int
    log_probs: tuple[float, ...]


@dataclass(frozen=True)
class Trace:
    opening: Opening
    actions: tuple[Intent, ...]
    picks: tuple[Pick, ...]
    seed: int
    greedy: bool
    temperature: float

    @property
    def log_prob(self):
        return fsum(p.log_probs[p.index] for p in self.picks)

    @property
    def trainable(self):
        return not self.greedy and any(len(p.options) > 1 for p in self.picks)


def _log_probs(score, query, temperature):
    if len(query.options) == 1:
        return (0.,)
    logits = tuple(float(x) / temperature for x in score(query))
    check(len(logits) == len(query.options) and all(map(isfinite, logits)), "invalid logits")
    shift = max(logits)
    values = tuple(x - shift for x in logits)
    check(all(map(isfinite, values)), "logit range")
    offset = log(fsum(exp(x) for x in values))
    return tuple(x - offset for x in values)


def _index(log_probs, rng, greedy):
    if greedy or len(log_probs) == 1:
        return max(range(len(log_probs)), key=log_probs.__getitem__)
    sample = rng.random()
    for idx, value in enumerate(log_probs):
        sample -= exp(value)
        if sample < 0:
            return idx
    return max(range(len(log_probs)), key=log_probs.__getitem__)  # rounding at the upper edge


def _walk(opening, score, seed, greedy, temperature, old=None):
    check(type(seed) is int and type(greedy) is bool, "invalid sampling settings")
    check(type(temperature) in (int, float) and isfinite(temperature) and temperature > 0,
          "invalid temperature")
    rng = Random(seed)
    actions, picks = [], []
    while len(actions) < MAX_PLANS:
        step = opening.step(actions)
        remaining = step.legal
        parameters = []
        for field in ("domain", "verb", "actor", "item", "target", "point", "members"):
            options = tuple(dict.fromkeys(getattr(a, field) for a in remaining))
            if field != "domain" and options in (("",), (0,), (None,), ((),)):
                continue
            query = Query(step, field, tuple(parameters), options)
            probs = _log_probs(score, query, temperature)
            if old is None:
                idx = _index(probs, rng, greedy)
            else:
                check(len(picks) < len(old.picks), "incomplete trace")
                recorded = old.picks[len(picks)]
                check((field, options) == (recorded.field, recorded.options), "support changed")
                saved = recorded.log_probs
                check(len(saved) == len(options) and all(isfinite(x) and x <= 0 for x in saved)
                      and isclose(fsum(exp(x) for x in saved), 1., abs_tol=1e-12),
                      "invalid old distribution")
                idx = recorded.index
                check(type(idx) is int and 0 <= idx < len(options)
                      and _index(saved, rng, greedy) == idx, "choice changed")
            picks.append(Pick(field, options, idx, probs))
            value = options[idx]
            parameters.append((field, value))
            remaining = tuple(a for a in remaining if getattr(a, field) == value)
            if remaining == (STOP,):
                break
        check(len(remaining) == 1, "ambiguous action")
        if remaining[0] == STOP:
            break
        actions.append(remaining[0])
    if old is not None:
        check(len(picks) == len(old.picks) and tuple(actions) == old.actions, "trace mismatch")
    return Trace(opening, tuple(actions), tuple(picks), seed, greedy, temperature)


def choose(opening, score, *, seed, greedy=False, temperature=1.):
    return _walk(opening, score, seed, greedy, temperature)


def replay(trace, opening, score):
    """Re-score exactly the frozen semantic prefix, including any forced choices."""
    check(trace.opening == opening, "stale opening")
    return _walk(opening, score, trace.seed, trace.greedy, trace.temperature, trace)


def ratio(trace, opening, score):
    """One importance ratio per wake-up, including a voluntary STOP.

    Frozen replay of the recorded prefix, independent of the new policy's argmax.
    Greedy evaluation and entirely forced steps do not supply a policy gradient.
    """
    check(trace.opening == opening, "stale opening")
    check(trace.trainable, "no policy sample")
    new = replay(trace, opening, score)
    return exp(new.log_prob - trace.log_prob)
