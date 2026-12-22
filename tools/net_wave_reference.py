"""Pure-stdlib single-order reference for the 0.7.3 cooldown follow-up wave MLP.

Provides an independent scalar evaluator for per-order parity verification
against in-game PER + XS traces. Does not import ``net_decode``, ``net_emit``,
``training.net_wave``, or ``numpy``.

Contract:
- ``raw``: length-12 list or tuple of strict signed 32-bit ints
  ``[own_arch, own_skirm, enemy_arch, enemy_skirm, enemy_spear, enemy_scout,
    food, wood, gold, food_workers, wood_workers, gold_workers]``.
- ``x``: 12 integer bins ``max(0, min(15, n // d))`` using ``WAVE_DIV``.
- ``model``: dict with exact keys ``w1`` (32x12), ``b1`` (32), ``w2`` (4x32),
  ``b2`` (4) of nested Python lists of strict signed 32-bit ints. The first
  three output heads (indices 0, 1, 2) must be completely silent (all zero
  weights and biases). Every product and every running accumulation in the
  12-32 ReLU-4 forward pass must stay within signed 32-bit bounds.
- ``supported``: True iff ``raw`` satisfies every visible bound and joint
  constraint of the 0.7.3 wave training distribution. Negative values are
  accepted for diagnostic scoring only and are never supported.
- ``positive``: True iff ``scores[3] > 0``. This reports the fourth output
  head's sign alone and never implies permission to execute or override
  cooldown, reserve, permission, or queue gates.
"""

from __future__ import annotations

INPUT_DIM = 12
HIDDEN_DIM = 32
OUTPUT_DIM = 4
MIN_BIN = 0
MAX_BIN = 15

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1

WAVE_DIV = (2, 1, 2, 2, 1, 1, 50, 25, 25, 2, 2, 2)

# Inclusive raw bounds of the 0.7.3 wave training distribution
# (docs/net-wave.md, training/net_wave.py):
#   own archers, own skirmishers,
#   known enemy archers, skirmishers, spearmen, scouts,
#   food stock, wood stock, gold stock,
#   food gatherers, wood gatherers, gold gatherers
RAW_BOUNDS = (
    (4, 25),
    (0, 12),
    (0, 23),
    (2, 21),
    (0, 8),
    (0, 8),
    (125, 800),
    (52, 400),
    (45, 390),
    (2, 25),
    (4, 22),
    (1, 16),
)

_MODEL_KEYS = frozenset(("w1", "b1", "w2", "b2"))


def _check_int32(value: object, label: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{label} must be a strict int, got {type(value).__name__}")
    if value < INT32_MIN or value > INT32_MAX:
        raise ValueError(f"{label} overflows signed 32-bit int: {value}")
    return value


def _validate_raw(raw: object) -> list[int]:
    if not isinstance(raw, (list, tuple)) or len(raw) != INPUT_DIM:
        raise ValueError(f"raw must be a length-{INPUT_DIM} sequence of strict ints")
    return [_check_int32(val, f"raw[{j}]") for j, val in enumerate(raw)]


def _validate_model(
    model: object,
) -> tuple[list[list[int]], list[int], list[list[int]], list[int]]:
    if not isinstance(model, dict):
        raise ValueError("model must be a dict")
    if set(model.keys()) != _MODEL_KEYS:
        raise ValueError("model must contain exact keys w1, b1, w2, b2")

    w1 = model["w1"]
    b1 = model["b1"]
    w2 = model["w2"]
    b2 = model["b2"]

    if not isinstance(w1, list) or len(w1) != HIDDEN_DIM:
        raise ValueError(f"w1 must be a list of {HIDDEN_DIM} rows")
    if not isinstance(b1, list) or len(b1) != HIDDEN_DIM:
        raise ValueError(f"b1 must be a list of {HIDDEN_DIM} ints")
    if not isinstance(w2, list) or len(w2) != OUTPUT_DIM:
        raise ValueError(f"w2 must be a list of {OUTPUT_DIM} rows")
    if not isinstance(b2, list) or len(b2) != OUTPUT_DIM:
        raise ValueError(f"b2 must be a list of {OUTPUT_DIM} ints")

    for i, row in enumerate(w1):
        if not isinstance(row, list) or len(row) != INPUT_DIM:
            raise ValueError(f"w1[{i}] must be a list of {INPUT_DIM} ints")
        for j, weight in enumerate(row):
            _check_int32(weight, f"w1[{i}][{j}]")

    for i, bias in enumerate(b1):
        _check_int32(bias, f"b1[{i}]")

    for k, row in enumerate(w2):
        if not isinstance(row, list) or len(row) != HIDDEN_DIM:
            raise ValueError(f"w2[{k}] must be a list of {HIDDEN_DIM} ints")
        for i, weight in enumerate(row):
            val = _check_int32(weight, f"w2[{k}][{i}]")
            if k < OUTPUT_DIM - 1 and val != 0:
                raise ValueError(f"silent head w2[{k}][{i}] must be 0, got {val}")

    for k, bias in enumerate(b2):
        val = _check_int32(bias, f"b2[{k}]")
        if k < OUTPUT_DIM - 1 and val != 0:
            raise ValueError(f"silent head b2[{k}] must be 0, got {val}")

    return w1, b1, w2, b2


def _encode(values: list[int]) -> list[int]:
    return [
        max(MIN_BIN, min(MAX_BIN, n // d))
        for n, d in zip(values, WAVE_DIV, strict=True)
    ]


def _is_supported(values: list[int]) -> bool:
    for val, (lo, hi) in zip(values, RAW_BOUNDS, strict=True):
        if val < lo or val > hi:
            return False
    own_arch, own_skirm = values[0], values[1]
    if 2 * own_skirm >= own_arch:
        return False
    enemy_spear, enemy_scout = values[4], values[5]
    if enemy_spear != 0 and enemy_scout != 0:
        return False
    return True


def _forward(
    x: list[int],
    w1: list[list[int]],
    b1: list[int],
    w2: list[list[int]],
    b2: list[int],
) -> list[int]:
    hidden: list[int] = []
    for i in range(HIDDEN_DIM):
        acc = _check_int32(b1[i], f"h[{i}] bias")
        row = w1[i]
        for j in range(INPUT_DIM):
            term = _check_int32(x[j] * row[j], f"h[{i}] term[{j}]")
            acc = _check_int32(acc + term, f"h[{i}] acc[{j}]")
        hidden.append(acc if acc > 0 else 0)

    scores: list[int] = []
    for k in range(OUTPUT_DIM):
        acc = _check_int32(b2[k], f"y[{k}] bias")
        row = w2[k]
        for i in range(HIDDEN_DIM):
            term = _check_int32(hidden[i] * row[i], f"y[{k}] term[{i}]")
            acc = _check_int32(acc + term, f"y[{k}] acc[{i}]")
        scores.append(acc)

    return scores


def evaluate(raw: object, model: object) -> dict[str, object]:
    """Encode one raw 12-int observation and score it with a 12-32-4 wave MLP.

    Returns ``{"x": list[int], "scores": list[int], "supported": bool,
    "positive": bool}``. ``positive`` indicates ``scores[3] > 0`` alone and
    must never be treated as permission to execute an order.
    """
    values = _validate_raw(raw)
    w1, b1, w2, b2 = _validate_model(model)
    x = _encode(values)
    scores = _forward(x, w1, b1, w2, b2)
    supported = _is_supported(values)
    positive = scores[OUTPUT_DIM - 1] > 0
    return {
        "x": x,
        "scores": scores,
        "supported": supported,
        "positive": positive,
    }
