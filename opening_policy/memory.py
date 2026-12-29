"""Persistent per-seat GRU, separate from the historical production actor.

Only settled, seat-local traces advance memory. A new controller always starts
from zeros. Stored states are audit evidence, never candidate initial states.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from types import MappingProxyType

import numpy as np

from . import features
from .campaign import CampaignPolicy
from .menu import check
from .network import ActorCritic, Inference, _encode
from .objective import objective

VERSION = "campaign-gru-1"
INPUT = features.CONTEXT + 7


def observation(trace):
    """One input per settled wake, independent of the number of accepted orders."""
    step = trace.opening.step(trace.actions)
    seen = [c for c in step.state.contacts if c[-1]]
    points = [a.point for a in trace.actions if a.point is not None]

    def center(coords):
        return [sum(p[i] for p in coords) / (100*max(1, len(coords))) for i in range(2)]

    extra = [float(bool(seen)), *center([c[2] for c in seen]),
             sum(c[3] for c in seen) / 500, float(bool(points)), *center(points)]
    x = np.concatenate((features.context(step), np.clip(extra, -4., 4.)))
    check(x.shape == (INPUT,) and np.isfinite(x).all(), "invalid memory features")
    return x


class _Frame(Inference):
    """A read-only actor/critic bound to one pre-action state."""
    def __init__(self, base, memory):
        self.weights = base.weights
        self.memory = memory

    def _context(self, step):
        x = features.context(step)
        return x, np.tanh(self.weights["encoder"] @ x + self.memory)


def _state(h, width):
    data = np.asarray(h, dtype="<f8")
    check(data.shape == (width,) and np.isfinite(data).all() and
          np.max(abs(data)) <= 1., "invalid memory state")
    return np.frombuffer(data.tobytes(), dtype="<f8")


class Recurrent:
    """A frozen multi-domain actor plus one GRU matrix. No optimizer or live state."""
    def __init__(self, base, gate):
        check(type(base) is ActorCritic, "requires a campaign actor")
        self.base, self.width = base, base.width
        shape = (3*self.width, INPUT + self.width + 1)
        w = np.asarray(gate, dtype="<f8")
        check(w.shape == shape and np.isfinite(w).all(), "invalid recurrent weights")
        self.weights = MappingProxyType(dict(base.weights,
                                        gru=np.frombuffer(w.tobytes(), dtype="<f8").reshape(shape)))
        self.version = sha256(self.export()).hexdigest()

    @classmethod
    def attach(cls, base, *, seed):
        """Explicit research initialization, preserving all existing nonrecurrent parameters."""
        check(type(seed) is int and seed >= 0, "bad seed")
        shape = (3*base.width, INPUT + base.width + 1)
        gate = np.random.default_rng(seed).normal(size=shape) / np.sqrt(shape[1])
        return cls(base, gate)

    def export(self):
        return _encode(dict(schema=VERSION, view=features.VERSION, base_id=self.base.version,
                            base=json.loads(self.base.export()), gru=self.weights["gru"].tolist()))

    @classmethod
    def restore(cls, raw, *, expected):
        check(type(raw) is bytes and len(raw) <= 12_000_000
              and sha256(raw).hexdigest() == expected, "memory checkpoint mismatch")
        body = json.loads(raw)
        check(type(body) is dict and body.get("schema") == VERSION
              and body.get("view") == features.VERSION and "base" in body and "gru" in body,
              "unknown memory checkpoint")
        base = ActorCritic.restore(_encode(body["base"]), expected=body.get("base_id"))
        actor = cls(base, body["gru"])
        check(actor.export() == raw, "non-canonical memory checkpoint")
        return actor

    def zero(self):
        return _state(np.zeros(self.width), self.width)

    def bind(self, memory):
        return _Frame(self.base, _state(memory, self.width))

    def advance(self, memory, trace):
        """h' = (1-z) h + z tanh(W[x,r*h,1]). No update within a sampled prefix."""
        h, x, n = _state(memory, self.width), observation(trace), self.width
        w = self.weights["gru"]
        a = np.concatenate((x, h, [1.]))
        z, r = np.split(.5 + .5 * np.tanh((w[:2*n] @ a) / 2), 2)
        b = np.concatenate((x, r*h, [1.]))
        g = np.tanh(w[2*n:] @ b)
        state = _state((1-z)*h + z*g, n)
        return state, (h, a, b, z, r, g)

    def backward(self, future, cache):
        """Apply one transposed GRU Jacobian; feature inputs are fixed observations."""
        h, a, b, z, r, g = cache
        w, n = self.weights["gru"], self.width
        dg = future * z * (1 - g*g)
        dz = future * (g - h) * z * (1-z)
        drh = w[2*n:, INPUT:-1].T @ dg
        dr = drh * h * r * (1-r)
        gates = np.concatenate((dz, dr))
        dh = future * (1-z) + drh * r + w[:2*n, INPUT:-1].T @ gates
        return dh, np.vstack((np.outer(gates, a), np.outer(dg, b)))

    def controller(self, rules, **kwargs):
        return MemoryPolicy(self, rules, **kwargs)


class MemoryPolicy(CampaignPolicy):
    def __init__(self, model, rules, **kwargs):
        self._model = model
        self._frame = model.bind(model.zero())
        super().__init__(rules, version=model.version, score=lambda q: self._frame.score(q),
                         critic=lambda step: self._frame.critic(step), **kwargs)

    def settle(self, record, *, window=None):
        decision = super().settle(record, window=window)
        h = self._frame.memory
        nxt, _ = self._model.advance(h, decision.trace)
        self._frame = self._model.bind(nxt)
        return replace(decision, memory=tuple(map(float, h)), memory_after=tuple(map(float, nxt)))

def checked_frame(reference, decision, prior):
    def matches(saved, rebuilt):
        return (type(saved) is tuple and len(saved) == reference.width
                and all(type(v) is float for v in saved)
                and np.allclose(saved, rebuilt, atol=1e-12, rtol=1e-12))

    nxt, _ = reference.advance(prior, decision.trace)
    check(matches(decision.memory, prior) and matches(decision.memory_after, nxt),
          "recorded memory mismatch")
    return reference.bind(prior), nxt


@dataclass(frozen=True)
class Sequence:
    loss: float  # sum; the batch sets weights per family, match and wake
    ratios: tuple[float, ...]
    gradient: dict


def sequence(actor, reference, decisions, credits, *, span=64, **settings):
    """Rebuild both forward streams from zero, detach only gradients at boundaries.

    Full-episode forward reconstruction avoids burn-in approximations. The
    reference stream and state returns are fixed when differentiating the
    candidate. This numerical function does not certify training eligibility.
    """
    check(type(actor) is type(reference) is Recurrent and actor.width == reference.width,
          "incompatible recurrent models")
    check(type(span) is int and span > 0 and decisions and len(decisions) == len(credits),
          "invalid recurrent segment")
    current, old = actor.zero(), reference.zero()
    check(decisions[0].wake is not None, "missing recurrent wake")
    stream = decisions[0].wake.stream
    gradient = {k: np.zeros_like(w) for k, w in actor.weights.items()}
    pending, ratios, loss, tick = [], [], 0., 0
    for i, (d, label) in enumerate(zip(decisions, credits, strict=True)):
        o = d.trace.opening
        check(d.wake is not None and d.wake.stream == stream == (o.match, o.generation, o.seat, reference.version, o.state.hz)
              and o.tick == tick == d.wake.tick == label.tick and type(d.ticks) is int and d.ticks > 0,
              "broken recurrent stream")
        tick += d.ticks
        prior, old = checked_frame(reference, d, old)
        result = objective(actor.bind(current), prior, d.trace, advantage=label.advantage,
                           value_target=label.value_target, **settings)
        current, cache = actor.advance(current, d.trace)
        pending.append((result.offset_gradient, cache))
        ratios.append(result.ratio)
        loss += result.loss
        for name, g in result.gradient.items():
            gradient[name] += g
        if len(pending) == span or i + 1 == len(decisions):
            future = np.zeros(actor.width)
            for local, saved in reversed(pending):
                carried, grad = actor.backward(future, saved)
                gradient["gru"] += grad
                future = carried + local
            pending.clear()

    check(np.isfinite(loss) and all(np.isfinite(g).all() for g in gradient.values()),
          "non-finite recurrent result")
    return Sequence(loss, tuple(ratios), gradient)
