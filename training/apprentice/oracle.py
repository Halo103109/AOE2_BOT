"""Pure-stdlib reference loss and gradient for a one-hidden-layer imitation MLP.

A small, slow numerical oracle for checking a fast (e.g. GPU) trainer on a handful of
rows: it is not a trainer, holds no optimizer, draws no randomness and touches no file.

Model (``schema`` ``apprentice.mlp.v1``; other keys are ignored):
  topic     non-empty str, equal to every row's topic.
  features  ordered list of F distinct non-empty str; must equal each row's x keys.
  actions   ordered list of A distinct non-empty str; must cover each row's legal list.
  mean      F numbers (training means); scale  F positive numbers (training scales).
  w1 [H][F], b1 [H], w2 [A][H], b2 [A]; H >= 1; all JSON numbers (int or float, finite).

Rows use the format of ``training.apprentice.metrics``. For each row
  z = (x - mean) / scale,  h = relu(w1 @ z + b1),  logits = w2 @ h + b2,
and the row loss is a stable logsumexp over the row's legal actions minus the logit of
the teacher label. Only legal logits are ever computed, so illegal actions cannot
affect the loss or gradient (their w2/b2 gradient rows are exactly 0). The returned
loss is the arithmetic mean over rows; the gradient of relu at 0 is taken as 0.
"""
from __future__ import annotations

from math import exp, fsum, isfinite, log

from .metrics import _check

SCHEMA = "apprentice.mlp.v1"


def _number(v) -> bool:
    return type(v) in (int, float) and isfinite(v)


def _names(model, key):
    v = model.get(key)
    if (not isinstance(v, list) or not v or len(set(v)) != len(v)
            or any(not isinstance(s, str) or not s for s in v)):
        raise ValueError(f"model {key} must be a non-empty list of distinct non-empty strings")
    return v


def _vector(model, key, n):
    v = model.get(key)
    if not isinstance(v, list) or len(v) != n or not all(_number(e) for e in v):
        raise ValueError(f"model {key} must be a list of {n} finite numbers")
    return [float(e) for e in v]


def _matrix(model, key, rows, cols):
    m = model.get(key)
    if not isinstance(m, list) or len(m) != rows or rows < 1:
        raise ValueError(f"model {key} must have shape [{rows or 'H>=1'}, {cols}]")
    return [_vector({key: r}, key, cols) for r in m]


def _model(model):
    if not isinstance(model, dict) or model.get("schema") != SCHEMA:
        raise ValueError(f"model must be a dict with schema {SCHEMA!r}")
    if not isinstance(model.get("topic"), str) or not model["topic"].strip():
        raise ValueError("model topic must be a non-empty string")
    features, actions = _names(model, "features"), _names(model, "actions")
    f, a = len(features), len(actions)
    scale = _vector(model, "scale", f)
    if any(s <= 0 for s in scale):
        raise ValueError("model scale must be positive")
    w1 = model.get("w1")
    h = len(w1) if isinstance(w1, list) else 0
    return dict(topic=model["topic"], features=features, actions=actions,
                mean=_vector(model, "mean", f), scale=scale,
                w1=_matrix(model, "w1", h, f), b1=_vector(model, "b1", h),
                w2=_matrix(model, "w2", a, h), b2=_vector(model, "b2", a))


def evaluate(model, rows) -> dict:
    """Return {"loss": float, "gradient": {"w1", "b1", "w2", "b2"}} in the model's shapes."""
    m = _model(model)
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list")
    blank = [""] * len(rows)
    topic, features = _check(rows, blank, blank, 0, 1)
    if topic != m["topic"] or features != sorted(m["features"]):
        raise ValueError("rows must share the model's topic and feature set")
    index = {a: j for j, a in enumerate(m["actions"])}
    if any(a not in index for row in rows for a in row["legal"]):
        raise ValueError("every legal action must be one of the model's actions")

    w1, b1, w2, b2 = m["w1"], m["b1"], m["w2"], m["b2"]
    hidden, inv = range(len(b1)), 1.0 / len(rows)
    g_w1 = [[0.0] * len(m["features"]) for _ in hidden]
    g_b1 = [0.0] * len(b1)
    g_w2 = [[0.0] * len(b1) for _ in b2]
    g_b2 = [0.0] * len(b2)
    losses = []
    for row in rows:
        z = [(row["x"][name] - mu) / s
             for name, mu, s in zip(m["features"], m["mean"], m["scale"])]
        pre = [fsum(w * v for w, v in zip(w1[k], z)) + b1[k] for k in hidden]
        h = [p if p > 0 else 0.0 for p in pre]
        legal = [index[a] for a in row["legal"]]
        logit = {j: fsum(w * v for w, v in zip(w2[j], h)) + b2[j] for j in legal}
        top = max(logit.values())
        weight = {j: exp(logit[j] - top) for j in legal}
        total = fsum(weight.values())
        label = index[row["label"]]
        losses.append((top - logit[label]) + log(total))
        d_h = [0.0] * len(b1)
        for j in legal:
            d = (weight[j] / total - (j == label)) * inv
            g_b2[j] += d
            for k in hidden:
                g_w2[j][k] += d * h[k]
                d_h[k] += d * w2[j][k]
        for k in hidden:
            if pre[k] > 0:
                g_b1[k] += d_h[k]
                for i, v in enumerate(z):
                    g_w1[k][i] += d_h[k] * v
    loss = fsum(losses) * inv
    grads = dict(w1=g_w1, b1=g_b1, w2=g_w2, b2=g_b2)
    flat = [loss, *g_b1, *g_b2] + [v for g in (g_w1, g_w2) for r in g for v in r]
    if not all(isfinite(v) for v in flat):
        raise ValueError("loss or gradient is not finite for these inputs")
    return dict(loss=loss, gradient=grads)
