"""Analytic one-wake PPO loss and gradient. Does not apply any updates.

This is a numerical primitive, not a data-eligibility check. Review and
partition the entire episode before considering any individual losses.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isclose, isfinite

import numpy as np

from .choice import replay
from .menu import check


@dataclass(frozen=True)
class Objective:
    loss: float
    ratio: float
    value: float
    entropy: float
    clipped: bool
    gradient: dict
    offset_gradient: np.ndarray  # derivative w.r.t. the shared pre-tanh context offset


def verify_behavior(reference, trace):
    check(not trace.greedy, "greedy evaluation")
    old = replay(trace, trace.opening, reference.score)
    for expected, saved in zip(old.picks, trace.picks, strict=True):
        check(all(isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
                  for a, b in zip(expected.log_probs, saved.log_probs, strict=True)),
              "behavior distribution changed")


def objective(actor, reference, trace, *, advantage, value_target,
              epsilon=.2, critic=.5, entropy=.01):
    """Teacher-force the original prefix. One ratio and one clip for the whole wake."""
    check(all(isfinite(x) for x in (advantage, value_target, epsilon, critic, entropy))
          and 0 < epsilon < 1 and critic >= 0 and entropy >= 0, "invalid loss settings")
    verify_behavior(reference, trace)
    caches = []

    def score(query):
        logits, cache = actor._forward(query)
        caches.append(cache)
        return logits

    current = replay(trace, trace.opening, score)
    choices = [p for p in current.picks if len(p.options) > 1]
    log_r = current.log_prob - trace.log_prob
    check(isfinite(log_r) and -700 < log_r < 700, "unstable joint ratio")
    r = exp(log_r)
    clipped = (advantage > 0 and r > 1 + epsilon) or (advantage < 0 and r < 1 - epsilon)
    bound = max(1 - epsilon, min(1 + epsilon, r))
    gain = min(r * advantage, bound * advantage) if choices else 0.
    d_logp = 0. if clipped else -r * advantage
    w = actor.weights
    grad = {name: np.zeros_like(x) for name, x in w.items()}
    offset = np.zeros_like(w["policy"])
    uncertainty = 0.
    for pick, (state, h, options, hidden) in zip(choices, caches, strict=True):
        log_probs = np.array(pick.log_probs)
        probabilities = np.exp(log_probs)
        h_cond = float(-(log_probs @ probabilities))
        uncertainty += h_cond
        # Conditional entropy at recorded prefixes, not a second importance ratio.
        d = -d_logp * probabilities
        d[pick.index] += d_logp
        d += entropy * probabilities * (log_probs + h_cond)
        d /= trace.temperature
        grad["policy"] += hidden.T @ d
        dz = np.outer(d, w["policy"]) * (1. - hidden**2)
        grad["option"] += dz.T @ options
        common = dz.sum(axis=0)
        grad["joint"] += np.outer(common, h)
        pre = (w["joint"].T @ common) * (1. - h**2)
        grad["encoder"] += np.outer(pre, state)
        offset += pre

    state, h = actor._context(trace.opening.step())
    value = float(w["critic"][0] + h @ w["critic"][1:])
    error = value - value_target
    dv = 2 * critic * error
    grad["critic"][0] = dv
    grad["critic"][1:] = dv * h
    pre = dv * w["critic"][1:] * (1. - h**2)
    grad["encoder"] += np.outer(pre, state)
    offset += pre
    loss = -gain - entropy * uncertainty + critic * error**2
    check(isfinite(loss) and all(np.isfinite(x).all() for x in grad.values()), "non-finite loss")
    check(np.isfinite(offset).all(), "non-finite memory gradient")
    return Objective(float(loss), r, value, uncertainty, bool(clipped), grad, offset)
