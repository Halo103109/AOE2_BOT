"""Validate, score, and render integer MLP models as AoE2 XS source.

Model contract:
- dict with exact keys ``w1``, ``b1``, ``w2``, ``b2`` (nested Python lists of strict int, not bool)
- ``w1``: H x D weights in [-127, 127], with 1 <= D, H <= 32
- ``b1``: length-H biases in [-32767, 32767]
- ``w2``: 4 x H weights in [-127, 127]
- ``b2``: length-4 biases in [-32767, 32767]
- ``x``: D integers in [0, 15]; h = relu(w1 * x + b1), y = w2 * h + b2

Signed 32-bit integer intermediate bounds (worst case D=32, H=32, x=15, |w|=127, |b|=32767):
- Layer 1 term: |x_j * w1_{i,j}| <= 15 * 127 = 1,905
- Layer 1 pre-ReLU accumulator: |h_i| <= 32,767 + 32 * 1,905 = 93,727 (post-ReLU in [0, 93,727])
- Layer 2 term: |h_i * w2_{k,i}| <= 93,727 * 127 = 11,903,329
- Layer 2 accumulator: |y_k| <= 32,767 + 32 * 11,903,329 = 380,939,295 < 2^31 - 1 (2,147,483,647)
"""

from __future__ import annotations

KEYS = frozenset(("w1", "b1", "w2", "b2"))
MIN_DIM = 1
MAX_DIM = 32
OUT_DIM = 4
MAX_WEIGHT = 127
MAX_BIAS = 32767
MIN_X = 0
MAX_X = 15

RECEIPT_GOAL = 12027
INPUT_BASE = 12100
OUTPUT_BASE = 12010


def _check_int(value: object, lo: int, hi: int, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be a strict int, got {type(value).__name__}")
    if value < lo or value > hi:
        raise ValueError(f"{name} out of range [{lo}, {hi}]: {value}")
    return value


def _check_vector(vec: object, length: int, lo: int, hi: int, name: str) -> None:
    if not isinstance(vec, list):
        raise ValueError(f"{name} must be a list")
    if len(vec) != length:
        raise ValueError(f"{name} must have length {length}, got {len(vec)}")
    for idx, value in enumerate(vec):
        _check_int(value, lo, hi, f"{name}[{idx}]")


def _check_matrix(
    mat: object,
    rows: int | None,
    cols: int | None,
    lo: int,
    hi: int,
    name: str,
) -> tuple[int, int]:
    if not isinstance(mat, list):
        raise ValueError(f"{name} must be a list of lists")
    r = len(mat)
    if rows is None:
        if r < MIN_DIM or r > MAX_DIM:
            raise ValueError(f"{name} row count out of range [{MIN_DIM}, {MAX_DIM}]: {r}")
    elif r != rows:
        raise ValueError(f"{name} must have {rows} rows, got {r}")

    c = cols
    for i, row in enumerate(mat):
        if not isinstance(row, list):
            raise ValueError(f"{name}[{i}] must be a list")
        if c is None:
            c = len(row)
            if c < MIN_DIM or c > MAX_DIM:
                raise ValueError(f"{name} column count out of range [{MIN_DIM}, {MAX_DIM}]: {c}")
        elif len(row) != c:
            raise ValueError(f"{name}[{i}] must have length {c}, got {len(row)}")
        for j, value in enumerate(row):
            _check_int(value, lo, hi, f"{name}[{i}][{j}]")

    assert c is not None
    return r, c


def validate(model: object) -> tuple[int, int]:
    """Validate an integer MLP model dict and return ``(D, H)``."""
    if not isinstance(model, dict):
        raise ValueError("model must be a dict")
    if set(model.keys()) != KEYS:
        raise ValueError(f"model keys must be exactly {sorted(KEYS)}")

    h, d = _check_matrix(model["w1"], None, None, -MAX_WEIGHT, MAX_WEIGHT, "w1")
    _check_vector(model["b1"], h, -MAX_BIAS, MAX_BIAS, "b1")
    _check_matrix(model["w2"], OUT_DIM, h, -MAX_WEIGHT, MAX_WEIGHT, "w2")
    _check_vector(model["b2"], OUT_DIM, -MAX_BIAS, MAX_BIAS, "b2")
    return d, h


def score(model: object, x: object) -> list[int]:
    """Compute exact integer forward pass: h = relu(w1 * x + b1), y = w2 * h + b2."""
    d, _ = validate(model)
    if not isinstance(x, (list, tuple)):
        raise ValueError("x must be a list or tuple of ints")
    if len(x) != d:
        raise ValueError(f"x must have length {d}, got {len(x)}")
    xs = [_check_int(value, MIN_X, MAX_X, f"x[{j}]") for j, value in enumerate(x)]

    w1 = model["w1"]
    b1 = model["b1"]
    w2 = model["w2"]
    b2 = model["b2"]

    hidden: list[int] = []
    for row, bias in zip(w1, b1):
        acc = bias
        for weight, val in zip(row, xs):
            acc += weight * val
        hidden.append(acc if acc > 0 else 0)

    out: list[int] = []
    for row, bias in zip(w2, b2):
        acc = bias
        for weight, val in zip(row, hidden):
            acc += weight * val
        out.append(acc)
    return out


def _bias_expr(value: int) -> str:
    if value < 0:
        return f"0 - {-value}"
    return f"{value}"


def render(model: object) -> str:
    """Render a validated integer MLP dict as strictly formatted AoE2 XS source."""
    d, h = validate(model)
    w1 = model["w1"]
    b1 = model["b1"]
    w2 = model["w2"]
    b2 = model["b2"]

    lines: list[str] = [
        "void abNet() {",
        f"    if (xsGetGoal({RECEIPT_GOAL}) == 1) {{",
    ]

    for j in range(d):
        lines.append(f"        int x{j} = xsGetGoal({INPUT_BASE + j});")

    for i in range(h):
        lines.append(f"        int h{i} = {_bias_expr(b1[i])};")
        for j, weight in enumerate(w1[i]):
            if weight > 0:
                lines.append(f"        h{i} = h{i} + x{j} * {weight};")
            elif weight < 0:
                lines.append(f"        h{i} = h{i} - x{j} * {-weight};")
        lines.append(f"        if (h{i} < 0) {{")
        lines.append(f"            h{i} = 0;")
        lines.append("        }")

    for k in range(OUT_DIM):
        lines.append(f"        int y{k} = {_bias_expr(b2[k])};")
        for i, weight in enumerate(w2[k]):
            if weight > 0:
                lines.append(f"        y{k} = y{k} + h{i} * {weight};")
            elif weight < 0:
                lines.append(f"        y{k} = y{k} - h{i} * {-weight};")
        lines.append(f"        xsSetGoal({OUTPUT_BASE + k}, y{k});")

    lines.append(f"        xsSetGoal({RECEIPT_GOAL}, 2);")
    lines.append("    }")
    lines.append("}")
    return "\n".join(lines) + "\n"
