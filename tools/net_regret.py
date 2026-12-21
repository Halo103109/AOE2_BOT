"""In-memory subgroup regret breakdown for four-line production scores."""

from __future__ import annotations

_SEQ = (list, tuple)


def _seq(val: object, name: str) -> list | tuple:
    if not isinstance(val, _SEQ):
        raise TypeError(f"{name} must be a list or tuple")
    return val


def _int(val: object, name: str) -> int:
    if type(val) is not int:
        raise TypeError(f"{name} must be an int")
    return val


def _check_x(row: object, idx: int) -> int:
    seq = _seq(row, f"xs[{idx}]")
    if len(seq) != 12:
        raise ValueError(f"xs[{idx}] must have length 12")
    for j in range(8):
        if not 0 <= _int(seq[j], f"xs[{idx}][{j}]") <= 15:
            raise ValueError(f"xs[{idx}][{j}] out of range 0..15")
    for j in range(8, 12):
        if _int(seq[j], f"xs[{idx}][{j}]") not in (0, 8):
            raise ValueError(f"xs[{idx}][{j}] must be 0 or 8")
    return seq[11]


def _check_row4(row: object, name: str, idx: int) -> list | tuple:
    seq = _seq(row, f"{name}[{idx}]")
    if len(seq) != 4:
        raise ValueError(f"{name}[{idx}] must have length 4")
    for j in range(4):
        _int(seq[j], f"{name}[{idx}][{j}]")
    return seq


def _pick(row: list | tuple, start: int) -> int:
    best = start
    for j in range(start + 1, 4):
        if row[j] > row[best]:
            best = j
    return best


def _bucket() -> dict[str, int]:
    return {"n": 0, "exact": 0, "optimal": 0, "regret_sum": 0, "regret_max": 0}


def breakdown(xs: object, teacher: object, scores: object) -> dict[str, object]:
    """Compute exact integer regret, confusion, and per-teacher-class metrics."""
    x_rows, t_rows, s_rows = _seq(xs, "xs"), _seq(teacher, "teacher"), _seq(scores, "scores")
    n = len(x_rows)
    if len(t_rows) != n or len(s_rows) != n:
        raise ValueError("xs, teacher, and scores must have the same length")
    total = _bucket()
    confusion = [[0, 0, 0, 0] for _ in range(4)]
    per_class = [_bucket() for _ in range(4)]
    for i in range(n):
        start = 0 if _check_x(x_rows[i], i) == 8 else 1
        t_row = _check_row4(t_rows[i], "teacher", i)
        s_row = _check_row4(s_rows[i], "scores", i)
        best, pred = _pick(t_row, start), _pick(s_row, start)
        regret = t_row[best] - t_row[pred]
        confusion[best][pred] += 1
        for bucket in (total, per_class[best]):
            bucket["n"] += 1
            bucket["exact"] += pred == best
            bucket["optimal"] += regret == 0
            bucket["regret_sum"] += regret
            if regret > bucket["regret_max"]:
                bucket["regret_max"] = regret
    return {**total, "confusion": confusion, "per_class": per_class}
