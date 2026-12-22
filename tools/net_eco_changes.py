"""Compare labor policy preferences on a fixed dev state set; not for model selection."""
from __future__ import annotations

from collections.abc import Mapping
import math

from training.economy import policy

ACTIONS, PHASES, DIM = 5, len(policy.MENU), len(policy.FEATURES)


def _num(value: object, label: str) -> float:
    try:
        if type(value) not in (int, float) or not math.isfinite(out := float(value)):
            raise ValueError(f"{label} must be finite")
    except OverflowError:
        raise ValueError(f"{label} must be finite") from None
    return out


def _vec(value: object, size: int, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{label} must have length {size}")
    return [_num(v, label) for v in value]


def _check_model(model: object, label: str) -> None:
    if not isinstance(model, Mapping) or any(k not in model for k in ("w1", "b1", "w2", "b2")):
        raise ValueError(f"{label} must be a policy model")
    w1, b1, w2, b2 = model["w1"], model["b1"], model["w2"], model["b2"]
    if not isinstance(b1, (list, tuple)) or not b1 or not isinstance(w1, (list, tuple)) or len(w1) != len(b1):
        raise ValueError(f"{label} invalid layer 1")
    if not isinstance(w2, (list, tuple)) or len(w2) != ACTIONS:
        raise ValueError(f"{label} invalid layer 2")
    _vec(b1, len(b1), f"{label}.b1")
    _vec(b2, ACTIONS, f"{label}.b2")
    for rows, width, name in ((w1, DIM, "w1"), (w2, len(b1), "w2")):
        for row in rows:
            _vec(row, width, f"{label}.{name}")


def _summarize(rows: list[tuple[int, int, float, float, float]]) -> dict[str, object]:
    n = len(rows)
    return {"n": n, "changed": sum(a != b for a, b, _, _, _ in rows),
            "mean_tv": math.fsum(r[2] for r in rows) / n, "entropy_before": math.fsum(r[3] for r in rows) / n,
            "entropy_after": math.fsum(r[4] for r in rows) / n,
            "before": [sum(r[0] == i for r in rows) for i in range(ACTIONS)],
            "after": [sum(r[1] == i for r in rows) for i in range(ACTIONS)]}


def _dist(value: object, label: str) -> list[float]:
    d = _vec(value, ACTIONS, label)
    if min(d) < 0.0 or abs(math.fsum(d) - 1.0) > 1e-6:
        raise ValueError(f"{label} must be a probability distribution")
    return d


def _state_vec(value: object, label: str) -> list[float]:
    x = _vec(value, DIM, label)
    head = x[:PHASES]
    if any(v not in (0.0, 1.0) for v in head) or sum(v == 1.0 for v in head) != 1:
        raise ValueError(f"{label} invalid phase one-hot")
    return x


def compare(before: Mapping[str, object], after: Mapping[str, object], states: list[list[float]]) -> dict[str, object]:
    """Quantify preference changes on fixed dev states via policy.forward (not for model selection)."""
    _check_model(before, "before")
    _check_model(after, "after")
    if not isinstance(states, (list, tuple)) or not states:
        raise ValueError("states must be a non-empty list")
    all_rows, by_phase = [], {}
    for i, raw in enumerate(states):
        x = _state_vec(raw, f"states[{i}]")
        p, q = (_vec(policy.forward(m, x), ACTIONS, k) for k, m in (("before", before), ("after", after)))
        if any(min(d) < 0.0 or abs(math.fsum(d) - 1.0) > 1e-6 for d in (p, q)):
            raise ValueError("policy.forward returned invalid distribution")
        a, b = max(range(ACTIONS), key=p.__getitem__), max(range(ACTIONS), key=q.__getitem__)
        tv = 0.5 * math.fsum(abs(pi - qi) for pi, qi in zip(p, q))
        hb, ha = (-math.fsum(v * math.log(v) for v in d if v > 0.0) for d in (p, q))
        row = (a, b, tv, 0.0 if hb == 0.0 else hb, 0.0 if ha == 0.0 else ha)
        all_rows.append(row)
        by_phase.setdefault(x[:PHASES].index(1.0), []).append(row)
    return {"all": _summarize(all_rows), "by_phase": {str(k): _summarize(by_phase[k]) for k in sorted(by_phase)}}


def historical_support(model: Mapping[str, object], valid: list[list[object]]) -> dict[str, object]:
    """Measure model probability mass and top-1 hits on historically boosted actions."""
    _check_model(model, "model")
    if not isinstance(valid, (list, tuple)) or not valid:
        raise ValueError("valid must be a non-empty list")
    top, masses = 0, []
    for i, row in enumerate(valid):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(f"valid[{i}] must be [x, mix, control]")
        x = _state_vec(row[0], f"valid[{i}][0]")
        mix, control = _dist(row[1], f"valid[{i}][1]"), _dist(row[2], f"valid[{i}][2]")
        boosted = [a for a, (m, c) in enumerate(zip(mix, control)) if m > c + 1e-12]
        if not boosted:
            continue
        p = _dist(policy.forward(model, x), "policy.forward")
        masses.append(math.fsum(p[a] for a in boosted))
        top += int(max(range(ACTIONS), key=p.__getitem__) in boosted)
    n = len(masses)
    return {"total": len(valid), "n": n, "top": top, "mass": math.fsum(masses) / n if n else None}
