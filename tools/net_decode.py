"""Independent strict decoder and integer evaluator for abNet XS files."""

from __future__ import annotations

import re

MIN_DIM = 1
MAX_DIM = 32
NUM_OUTPUTS = 4
MAX_WEIGHT = 127
MAX_BIAS = 32767
MIN_INPUT = 0
MAX_INPUT = 15

RECEIPT_GOAL = 12027
INPUT_GOAL_BASE = 12100
OUTPUT_GOAL_BASE = 12010

_MODEL_KEYS = frozenset(("w1", "b1", "w2", "b2"))

_HEADER_LINE = "void abNet() {"
_GUARD_LINE = f"    if (xsGetGoal({RECEIPT_GOAL}) == 1) {{"
_RECEIPT_LINE = f"        xsSetGoal({RECEIPT_GOAL}, 2);"
_IF_CLOSE_LINE = "    }"
_FN_CLOSE_LINE = "}"
_RELU_CLOSE_LINE = "        }"

_NONNEG_BIAS_RE = re.compile(r"0|[1-9][0-9]*", re.ASCII)
_NEG_BIAS_RE = re.compile(r"0 - ([1-9][0-9]*)", re.ASCII)
_HIDDEN_TERM_RE = re.compile(
    r"([+-]) x(0|[1-9][0-9]*) \* ([1-9][0-9]*);", re.ASCII
)
_OUTPUT_TERM_RE = re.compile(
    r"([+-]) h(0|[1-9][0-9]*) \* ([1-9][0-9]*);", re.ASCII
)


def _parse_bias(rhs: str, line_no: int) -> int:
    if _NONNEG_BIAS_RE.fullmatch(rhs) is not None:
        if len(rhs) > 5:
            raise ValueError(f"line {line_no}: bias out of range")
        value = int(rhs)
        if value > MAX_BIAS:
            raise ValueError(f"line {line_no}: bias {value} exceeds {MAX_BIAS}")
        return value

    neg = _NEG_BIAS_RE.fullmatch(rhs)
    if neg is not None:
        digits = neg.group(1)
        if len(digits) > 5:
            raise ValueError(f"line {line_no}: bias out of range")
        mag = int(digits)
        if mag > MAX_BIAS:
            raise ValueError(f"line {line_no}: bias -{mag} exceeds -{MAX_BIAS}")
        return -mag

    raise ValueError(f"line {line_no}: invalid bias literal {rhs!r}")


def _parse_term(
    rest: str,
    pattern: re.Pattern[str],
    prev_idx: int,
    limit: int,
    line_no: int,
) -> tuple[int, int]:
    match = pattern.fullmatch(rest)
    if match is None:
        raise ValueError(f"line {line_no}: invalid weight term")

    sign, idx_str, mag_str = match.group(1), match.group(2), match.group(3)
    if len(idx_str) > 2:
        raise ValueError(f"line {line_no}: term index out of range")
    idx = int(idx_str)
    if idx >= limit:
        raise ValueError(f"line {line_no}: term index {idx} out of range (limit {limit})")
    if idx <= prev_idx:
        raise ValueError(f"line {line_no}: duplicate or out-of-order term index {idx}")

    if len(mag_str) > 3:
        raise ValueError(f"line {line_no}: weight magnitude out of range")
    mag = int(mag_str)
    if mag < 1 or mag > MAX_WEIGHT:
        raise ValueError(f"line {line_no}: weight magnitude {mag} out of range")

    return idx, mag if sign == "+" else -mag


def decode(text: str) -> dict[str, list[int] | list[list[int]]]:
    """Strictly parse a canonical abNet XS script into a 4-key weight dictionary."""
    if not isinstance(text, str):
        raise ValueError("XS text must be a str")
    if not text.isascii():
        raise ValueError("XS text must contain only ASCII characters")
    if "\r" in text:
        raise ValueError("XS text must use LF line endings only")
    if not text.endswith("\n"):
        raise ValueError("XS text must end with a single LF newline")

    lines = text[:-1].split("\n")
    n_lines = len(lines)
    if n_lines < 2:
        raise ValueError("XS text is truncated")

    if lines[0] != _HEADER_LINE:
        raise ValueError("line 1: expected 'void abNet() {'")
    if lines[1] != _GUARD_LINE:
        raise ValueError(f"line 2: expected '{_GUARD_LINE}'")

    pos = 2

    # 1. Input declarations: x0 .. x{D-1}
    d = 0
    while pos < n_lines and lines[pos].startswith("        int x"):
        if d >= MAX_DIM:
            raise ValueError(f"line {pos + 1}: input dimension exceeds {MAX_DIM}")
        expected = f"        int x{d} = xsGetGoal({INPUT_GOAL_BASE + d});"
        if lines[pos] != expected:
            raise ValueError(f"line {pos + 1}: expected '{expected}'")
        d += 1
        pos += 1

    if d < MIN_DIM:
        raise ValueError(f"line {pos + 1}: expected at least one input declaration x0")

    # 2. Hidden unit blocks: h0 .. h{H-1}
    w1: list[list[int]] = []
    b1: list[int] = []
    h = 0
    while pos < n_lines and lines[pos].startswith("        int h"):
        if h >= MAX_DIM:
            raise ValueError(f"line {pos + 1}: hidden size exceeds {MAX_DIM}")

        decl_prefix = f"        int h{h} = "
        line = lines[pos]
        if not (line.startswith(decl_prefix) and line.endswith(";")):
            raise ValueError(f"line {pos + 1}: invalid hidden unit declaration for h{h}")
        bias = _parse_bias(line[len(decl_prefix) : -1], pos + 1)
        b1.append(bias)
        pos += 1

        row = [0] * d
        prev_j = -1
        term_prefix = f"        h{h} = h{h} "
        while pos < n_lines and lines[pos].startswith(term_prefix):
            j, weight = _parse_term(
                lines[pos][len(term_prefix) :],
                _HIDDEN_TERM_RE,
                prev_j,
                d,
                pos + 1,
            )
            row[j] = weight
            prev_j = j
            pos += 1

        if pos + 2 >= n_lines:
            raise ValueError(f"line {pos + 1}: truncated ReLU block for h{h}")
        if lines[pos] != f"        if (h{h} < 0) {{":
            raise ValueError(f"line {pos + 1}: expected ReLU guard for h{h}")
        if lines[pos + 1] != f"            h{h} = 0;":
            raise ValueError(f"line {pos + 2}: expected ReLU zero assignment for h{h}")
        if lines[pos + 2] != _RELU_CLOSE_LINE:
            raise ValueError(f"line {pos + 3}: expected ReLU closing brace for h{h}")
        pos += 3

        w1.append(row)
        h += 1

    if h < MIN_DIM:
        raise ValueError(f"line {pos + 1}: expected at least one hidden unit h0")

    # 3. Output unit blocks: y0 .. y3
    w2: list[list[int]] = []
    b2: list[int] = []
    for k in range(NUM_OUTPUTS):
        if pos >= n_lines:
            raise ValueError(f"truncated before output unit y{k}")

        decl_prefix = f"        int y{k} = "
        line = lines[pos]
        if not (line.startswith(decl_prefix) and line.endswith(";")):
            raise ValueError(f"line {pos + 1}: invalid output unit declaration for y{k}")
        bias = _parse_bias(line[len(decl_prefix) : -1], pos + 1)
        b2.append(bias)
        pos += 1

        row = [0] * h
        prev_i = -1
        term_prefix = f"        y{k} = y{k} "
        while pos < n_lines and lines[pos].startswith(term_prefix):
            i, weight = _parse_term(
                lines[pos][len(term_prefix) :],
                _OUTPUT_TERM_RE,
                prev_i,
                h,
                pos + 1,
            )
            row[i] = weight
            prev_i = i
            pos += 1

        if pos >= n_lines:
            raise ValueError(f"truncated before output goal write for y{k}")
        expected_set = f"        xsSetGoal({OUTPUT_GOAL_BASE + k}, y{k});"
        if lines[pos] != expected_set:
            raise ValueError(f"line {pos + 1}: expected '{expected_set}'")
        pos += 1

        w2.append(row)

    # 4. Receipt and closing braces
    if pos + 3 != n_lines:
        raise ValueError(
            f"line {pos + 1}: expected exactly 3 closing lines, found {n_lines - pos}"
        )
    if lines[pos] != _RECEIPT_LINE:
        raise ValueError(f"line {pos + 1}: expected receipt '{_RECEIPT_LINE}'")
    if lines[pos + 1] != _IF_CLOSE_LINE:
        raise ValueError(f"line {pos + 2}: expected '{_IF_CLOSE_LINE}'")
    if lines[pos + 2] != _FN_CLOSE_LINE:
        raise ValueError(f"line {pos + 3}: expected '{_FN_CLOSE_LINE}'")

    return {
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
    }


def _validate_int(value: object, low: int, high: int, label: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{label} must be a strict int (not bool)")
    if value < low or value > high:
        raise ValueError(f"{label} value {value} out of range [{low}, {high}]")
    return value


def _validate_model(
    model: object,
) -> tuple[list[list[int]], list[int], list[list[int]], list[int], int, int]:
    if not isinstance(model, dict):
        raise ValueError("model must be a dict")
    if set(model.keys()) != _MODEL_KEYS:
        raise ValueError("model must contain exact keys w1, b1, w2, b2")

    w1 = model["w1"]
    b1 = model["b1"]
    w2 = model["w2"]
    b2 = model["b2"]

    if not (
        isinstance(w1, list)
        and isinstance(b1, list)
        and isinstance(w2, list)
        and isinstance(b2, list)
    ):
        raise ValueError("model parameters must be Python lists")

    h = len(w1)
    if h < MIN_DIM or h > MAX_DIM:
        raise ValueError(f"hidden size H={h} out of range [{MIN_DIM}, {MAX_DIM}]")
    if len(b1) != h:
        raise ValueError(f"b1 length {len(b1)} does not match H={h}")

    if not isinstance(w1[0], list):
        raise ValueError("w1 rows must be Python lists")
    d = len(w1[0])
    if d < MIN_DIM or d > MAX_DIM:
        raise ValueError(f"input dimension D={d} out of range [{MIN_DIM}, {MAX_DIM}]")

    for i, row in enumerate(w1):
        if not isinstance(row, list) or len(row) != d:
            raise ValueError(f"w1[{i}] must be a list of length {d}")
        for j, weight in enumerate(row):
            _validate_int(weight, -MAX_WEIGHT, MAX_WEIGHT, f"w1[{i}][{j}]")

    for i, bias in enumerate(b1):
        _validate_int(bias, -MAX_BIAS, MAX_BIAS, f"b1[{i}]")

    if len(w2) != NUM_OUTPUTS:
        raise ValueError(f"w2 must have {NUM_OUTPUTS} rows, got {len(w2)}")
    if len(b2) != NUM_OUTPUTS:
        raise ValueError(f"b2 must have length {NUM_OUTPUTS}, got {len(b2)}")

    for k, row in enumerate(w2):
        if not isinstance(row, list) or len(row) != h:
            raise ValueError(f"w2[{k}] must be a list of length {h}")
        for i, weight in enumerate(row):
            _validate_int(weight, -MAX_WEIGHT, MAX_WEIGHT, f"w2[{k}][{i}]")

    for k, bias in enumerate(b2):
        _validate_int(bias, -MAX_BIAS, MAX_BIAS, f"b2[{k}]")

    return w1, b1, w2, b2, d, h


def score(model: object, x: object) -> list[int]:
    """Compute exact integer forward pass y = w2 * relu(w1 * x + b1) + b2."""
    w1, b1, w2, b2, d, h = _validate_model(model)

    if not isinstance(x, (list, tuple)):
        raise ValueError("x must be a list or tuple of integers")
    if len(x) != d:
        raise ValueError(f"x length {len(x)} does not match D={d}")

    inputs = [
        _validate_int(val, MIN_INPUT, MAX_INPUT, f"x[{j}]")
        for j, val in enumerate(x)
    ]

    hidden: list[int] = []
    for i in range(h):
        acc = b1[i]
        row = w1[i]
        for j in range(d):
            acc += row[j] * inputs[j]
        hidden.append(acc if acc > 0 else 0)

    outputs: list[int] = []
    for k in range(NUM_OUTPUTS):
        acc = b2[k]
        row = w2[k]
        for i in range(h):
            acc += row[i] * hidden[i]
        outputs.append(acc)

    return outputs
