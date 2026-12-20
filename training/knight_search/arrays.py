"""Batched integer fitness on a single device, with a pure Python reference."""
from __future__ import annotations

from . import actions
from .protocol import require


def arrays():
    """Make 384 observation codes and the terminal sentinel unambiguous on ties."""
    bits, bias = [], []
    priority = [2 - actions.TIE.index(a) for a in actions.ACTIONS]
    for n in range(actions.SENTINEL):
        first, mask = divmod(n, actions.MASKS)
        bits.append([(mask >> k) & 1 for k in range(actions.N_BUCKETS)])
        # A one-point score beats every priority. A tie goes to the prior,
        # then withdraw, front, raid. A closed node must always select 0.
        bias.append([4 * actions.BASE + 3 if a == first else priority[a] for a in range(3)])
    bits.append([0] * actions.N_BUCKETS)
    bias.append([1, 0, 0])
    return bits, bias


class Batch:
    """Reuse immutable observations across generations. All reductions use int64."""

    def __init__(self, cases, backend):
        require(backend in ("python", "numpy", "cuda", "torch-cpu"), "unknown scoring backend")
        require(cases, "empty training split")
        actions.scores(cases, [])  # validate shapes, integer code bounds and utility types
        require(sum(max(abs(v) for v in row) for _, row in cases) < 2 ** 63, "integer overflow")
        self.backend = backend
        self.cases = cases
        if backend == "python":
            return
        if backend == "numpy":
            import numpy as xp
            self.options = {"dtype": xp.int64}
        else:
            import torch as xp
            if backend == "cuda" and not xp.cuda.is_available():
                raise RuntimeError("CUDA unavailable, refusing implicit fallback")
            self.options = {"dtype": xp.int64, "device": "cuda" if backend == "cuda" else "cpu"}
        self.xp = xp
        bits, bias = arrays()
        self.mask = self.tensor(bits).reshape(1, -1, 7, 1)
        self.bias = self.tensor(bias)
        nodes, utilities = zip(*cases)
        self.codes = self.tensor(nodes)
        self.utilities = self.tensor(utilities)
        self.cols = xp.arange(len(cases), **self.options)

    def tensor(self, data):
        return self.xp.asarray(data, **self.options)

    def lookup(self, population):
        if self.backend == "python":
            return [actions.table(g) for g in population]
        actions.scores([], population)
        genes = self.tensor(population).reshape(-1, 1, 7, 3)
        return (4 * (genes * self.mask).sum(2) + self.bias).argmax(-1)

    def score(self, population):
        if self.backend == "python":
            return actions.scores(self.cases, population)
        lut = self.lookup(population)
        rows = self.xp.arange(len(population), **self.options).reshape(-1, 1)
        pos = 1 + lut[:, self.codes[:, 0]]
        pos = 3 * pos + 1 + lut[rows, self.codes[self.cols, pos]]
        idx = 3 * pos + 1 + lut[rows, self.codes[self.cols, pos]] - actions.NODES
        return self.utilities[self.cols, idx].sum(1).tolist()

    def preflight(self, population):
        """Before fitting, verify *every* action code and the actual path sum."""
        reference = [actions.table(g) for g in population]
        actual = self.lookup(population)
        if self.backend != "python":
            actual = actual.tolist()
        require(reference == actual, "device action table differs")
        scores = self.score(population)
        require(scores == actions.scores(self.cases, population), "device fitness differs")
        return scores
