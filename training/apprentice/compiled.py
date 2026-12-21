"""Frozen, validate-once wrapper for ``training.apprentice.student`` models.

``compile_model`` runs ``student._parse`` once and keeps private tuple copies of
names and parameters, so later edits to the source dict or its lists change
nothing. Each call still validates ``x`` and ``legal`` in full through the same
``student`` helpers, so scores, tie order and error type/message match
``student.scores``/``student.predict``. No caching, dynamic code or disk access.
"""
from . import student


class CompiledModel:
    __slots__ = ("_features", "_actions", "_mean", "_scale", "_w1", "_b1", "_w2", "_b2")

    def __init__(self, parsed):
        features, actions, mean, scale, w1, b1, w2, b2 = parsed
        frozen = (tuple(features), tuple(actions), tuple(mean), tuple(scale),
                  tuple(map(tuple, w1)), tuple(b1), tuple(map(tuple, w2)), tuple(b2))
        for name, value in zip(self.__slots__, frozen):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError("CompiledModel is frozen")

    def __delattr__(self, name):
        raise AttributeError("CompiledModel is frozen")

    def scores(self, x):
        """Same result as ``student.scores(model, x)`` for the compiled model."""
        z = student._finite([(v - m) / s for v, m, s in
                             zip(student._inputs(self._features, x), self._mean, self._scale)], "z")
        h = [max(0.0, t) for t in student._affine(self._w1, self._b1, z, "hidden")]
        return dict(zip(self._actions, student._affine(self._w2, self._b2, h, "logits")))

    def predict(self, x, legal):
        """Same result as ``student.predict(model, x, legal)``; ties go to model order."""
        table = self.scores(x)
        allowed = set(student._names(legal, "legal", student.MAX_A))
        unknown = [name for name in legal if name not in table]
        if unknown:
            raise ValueError(f"legal actions not in model: {unknown}")
        best = None
        for name, value in table.items():
            if name in allowed and (best is None or value > table[best]):
                best = name
        return best


def compile_model(model):
    """Validate ``model`` once (as ``student.check``) and return a frozen ``CompiledModel``."""
    return CompiledModel(student._parse(model))
