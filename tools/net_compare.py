"""In-memory paired loss comparison for fixed four-line evaluation sets."""

from __future__ import annotations

import math

_SEQ = (list, tuple)


def _seq(val: object, name: str) -> list | tuple:
    if not isinstance(val, _SEQ):
        raise TypeError(f"{name} must be a list or tuple")
    return val


def _int(val: object, name: str) -> int:
    if type(val) is not int:
        raise TypeError(f"{name} must be an int")
    return val


def _real(val: object, name: str) -> int | float:
    if type(val) is int:
        return val
    if type(val) is float:
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
        return val
    raise TypeError(f"{name} must be an int or float")


def _loss(val: object, name: str) -> int | float:
    num = _real(val, name)
    if num < 0:
        raise ValueError(f"{name} must be non-negative")
    if type(num) is int:
        try:
            float(num)
        except OverflowError as exc:
            raise ValueError(f"{name} exceeds finite float range") from exc
    return num


def _mean(values: list[int | float]) -> float:
    n = len(values)
    try:
        avg = math.fsum(values) / n
    except OverflowError:
        avg = math.fsum(v / n for v in values)
    return 0.0 if avg == 0.0 else avg


def paired(prior: object, candidate: object, *, blocks: int = 32) -> dict[str, object]:
    """Compare aligned non-negative loss sequences by candidate minus prior delta."""
    p_seq, c_seq = _seq(prior, "prior"), _seq(candidate, "candidate")
    num_blocks = _int(blocks, "blocks")
    n = len(p_seq)
    if n == 0:
        raise ValueError("prior and candidate must be non-empty")
    if len(c_seq) != n:
        raise ValueError("prior and candidate must have the same length")
    if not 2 <= num_blocks <= n:
        raise ValueError(f"blocks must satisfy 2 <= blocks <= {n}")

    better = tied = worse = 0
    deltas: list[int | float] = []
    buckets: list[list[int | float]] = [[] for _ in range(num_blocks)]
    for i in range(n):
        pv = _loss(p_seq[i], f"prior[{i}]")
        cv = _loss(c_seq[i], f"candidate[{i}]")
        delta = cv - pv
        if cv < pv:
            better += 1
        elif cv > pv:
            worse += 1
        else:
            tied += 1
        deltas.append(delta)
        buckets[i % num_blocks].append(delta)

    block_means = [_mean(bucket) for bucket in buckets]
    return {
        "n": n,
        "better": better,
        "tied": tied,
        "worse": worse,
        "mean_delta": _mean(deltas),
        "block_means": block_means,
        "improving_blocks": sum(m < 0.0 for m in block_means),
    }


def pair_losses(scores: object, y: object, *, columns: object = (2, 3)) -> list[int]:
    """Compute per-row teacher loss (best minus chosen) on two ordered columns."""
    s_rows, y_rows = _seq(scores, "scores"), _seq(y, "y")
    cols = _seq(columns, "columns")
    if len(cols) != 2:
        raise ValueError("columns must have length 2")
    c0, c1 = _int(cols[0], "columns[0]"), _int(cols[1], "columns[1]")
    if not (0 <= c0 < 4 and 0 <= c1 < 4) or c0 == c1:
        raise ValueError("columns must contain two distinct indices in 0..3")
    n = len(s_rows)
    if len(y_rows) != n:
        raise ValueError("scores and y must have the same length")

    out: list[int] = []
    for i in range(n):
        s_row = _seq(s_rows[i], f"scores[{i}]")
        if len(s_row) != 4:
            raise ValueError(f"scores[{i}] must have length 4")
        for j in range(4):
            _real(s_row[j], f"scores[{i}][{j}]")
        y_row = _seq(y_rows[i], f"y[{i}]")
        if len(y_row) != 4:
            raise ValueError(f"y[{i}] must have length 4")
        for j in range(4):
            _int(y_row[j], f"y[{i}][{j}]")
        chosen = c0 if s_row[c0] >= s_row[c1] else c1
        best_y = y_row[c0] if y_row[c0] >= y_row[c1] else y_row[c1]
        out.append(best_y - y_row[chosen])
    return out
