"""Small, immutable NumPy actor and scalar critic for campaign menus.

No model is loaded at import. A policy instance is frozen for its entire batch.
The independent four-class V, counterfactual Q and privileged G have no path here.
"""
from __future__ import annotations

import hashlib
import json
from types import MappingProxyType

import numpy as np

from . import features
from .menu import check

SCHEMA = "campaign-ac-1"


def shapes(width):
    check(type(width) is int and 2 <= width <= 128, "invalid policy width")
    return dict(encoder=(width, features.CONTEXT), option=(width, features.OPTION),
                joint=(width, width), policy=(width,), critic=(width+1,))


def _encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


class Inference:
    """Identical per-field logits and scalar value with or without recurrent context."""
    __slots__ = ()

    def _forward(self, query):
        state, encoded = self._context(query.step)
        options = features.options(query)
        w = self.weights
        hidden = np.tanh(options @ w["option"].T + w["joint"] @ encoded)
        return hidden @ w["policy"], (state, encoded, options, hidden)

    def score(self, query):
        return self._forward(query)[0]

    def critic(self, step):
        check(not step.prefix, "critic must precede all sampled choices")
        _, encoded = self._context(step)
        v = self.weights["critic"]
        return float(v[0] + encoded @ v[1:])


class ActorCritic(Inference):
    __slots__ = ("_weights", "_version", "_width")

    def __init__(self, width, parameters):
        expected = shapes(width)
        check(set(parameters) == set(expected), "wrong parameter set")
        tensors = {}
        for k, shape in expected.items():
            arr = np.asarray(parameters[k])
            check(arr.shape == shape and arr.dtype.kind in ("f", "i") and np.isfinite(arr).all(),
                  "bad parameters")
            # Bytes-backed tensors cannot be made writable by toggling array flags.
            tensors[k] = np.frombuffer(arr.astype("<f8").tobytes(), dtype="<f8").reshape(shape)
        self._width, self._weights = width, MappingProxyType(tensors)
        self._version = hashlib.sha256(self.export()).hexdigest()

    @property
    def weights(self):
        return self._weights

    @property
    def version(self):
        return self._version

    @property
    def width(self):
        return self._width

    @classmethod
    def initial(cls, *, seed, width=32):
        """A named cold start, not a clone of the historical production actor."""
        check(type(seed) is int and seed >= 0, "invalid initialization seed")
        rng = np.random.default_rng(seed)
        return cls(width, {name: rng.normal(size=shape)/np.sqrt(shape[-1])
                           for name, shape in shapes(width).items()})

    def export(self):
        return _encode(dict(schema=SCHEMA, view=features.VERSION, width=self._width,
                            weights={k: w.tolist() for k, w in self.weights.items()}))

    @classmethod
    def restore(cls, raw, *, expected):
        check(type(raw) is bytes and len(raw) <= 4_000_000
              and hashlib.sha256(raw).hexdigest() == expected, "checkpoint mismatch")
        body = json.loads(raw)
        check(type(body) is dict and body.get("schema") == SCHEMA
              and body.get("view") == features.VERSION and type(body.get("weights")) is dict,
              "unknown checkpoint")
        actor = cls(body.get("width"), body["weights"])
        check(actor.export() == raw, "non-canonical checkpoint")
        return actor

    def _context(self, step):
        state = features.context(step)
        return state, np.tanh(self.weights["encoder"] @ state)

    def controller(self, rules, **kwargs):
        from .campaign import CampaignPolicy
        return CampaignPolicy(rules, score=self.score, critic=self.critic,
                              version=self.version, **kwargs)
