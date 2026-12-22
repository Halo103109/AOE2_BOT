"""Read-only scorer for workers. No torch import, pickle or executable checkpoint."""
from __future__ import annotations

from copy import deepcopy
from math import exp, isfinite, tanh

from .actions import ACTIONS, ACTIONS_ID
from .observation import FIELDS, HISTORY
from .protocol import OUTCOMES, digest, require

SCHEMA = 'ab.loop.heads.v1'
STATE, N = len(FIELDS)*HISTORY, len(ACTIONS)


def vector(values, n):
    require(isinstance(values, (tuple, list)) and len(values) == n and
            all(type(x) in (float, int) and isfinite(x) and abs(x) < 1.e10 for x in values),
            'invalid numeric vector')


def validate(spec):
    if spec['schema'] == 'ab.loop.structured.v2':
        from .rich import Structured
        Structured.restore(spec)
        return
    width = spec['width']
    require(spec['schema'] == SCHEMA and spec['input'] == digest([FIELDS, HISTORY])
            and spec['actions'] == ACTIONS_ID and type(width) is int and 2 <= width <= 512
            and .05 <= spec['temperature'] <= 20 and isinstance(spec['reference'], str)
            and spec['reference'] and set(spec['phases']) <= {'clone', 'value', 'q', 'ppo'},
            'incompatible network')
    names = set()
    for part, size in (('actor', N+1), ('reference', len(OUTCOMES)), ('intervention', N)):
        for layer, source, target in ((0, STATE+N, width), (2, width, size)):
            key = f'{part}.{layer}.'
            names.update((key+'bias', key+'weight'))
            vector(spec['tensors'][key+'bias'], target)
            matrix = spec['tensors'][key+'weight']
            require(len(matrix) == target, 'matrix height')
            for row in matrix:
                vector(row, source)
    require(set(spec['tensors']) == names, 'unknown network tensors')


def softmax(scores, valid):
    top = max(a for a, ok in zip(scores, valid, strict=True) if ok)
    nums = [exp(a-top) if ok else 0. for a, ok in zip(scores, valid, strict=True)]
    total = sum(nums)
    return [n/total for n in nums]


class Frozen:
    def __new__(cls, spec):
        if spec['schema'] == 'ab.loop.structured.v2':
            from .rich import StructuredScorer
            return StructuredScorer(spec)
        return super().__new__(cls)

    def __init__(self, spec):
        validate(spec)
        self._weights = deepcopy(spec['tensors'])
        self.temperature = spec['temperature']
        self.phases = frozenset(spec['phases'])
        self.sha256 = digest(spec)

    def __deepcopy__(self, memo):
        # Stateless, immutable evaluation. No recurrent state is stored here.
        return self

    def infer(self, x, mask, *, state=None):
        vector(x, STATE)
        require(len(mask) == N and mask[0] and all(type(v) is bool for v in mask), 'invalid action mask')
        data = [*x, *mask]

        def linear(name, inputs):
            return [b+sum(a*v for a, v in zip(row, inputs, strict=True)) for row, b in
                    zip(self._weights[name+'.weight'], self._weights[name+'.bias'], strict=True)]

        def compute(name):
            z = [tanh(v) for v in linear(name+'.0', data)]
            return linear(name+'.2', z)

        action = compute('actor')
        v = [n/self.temperature for n in compute('reference')]
        q = [1/(1+exp(-max(-80., min(80., n)))) if ok else None
             for n, ok in zip(compute('intervention'), mask, strict=True)]
        return dict(pi=softmax(action[:-1], mask), critic=action[-1],
                    v=softmax(v, [True]*len(v)), q=q)
