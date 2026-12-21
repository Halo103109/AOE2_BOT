"""Independent holdout-set paired evaluator for archer (4) vs skirmisher (7) policies."""

from __future__ import annotations

from collections.abc import Sequence
import math

ARCHER = 4
SKIRMISHER = 7
UNITS = (ARCHER, SKIRMISHER)


def _sequence(value: object, name: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray, memoryview)
    ):
        raise TypeError(f"{name} must be a sequence")
    return value


def _delta(value: object, name: str) -> int | float:
    if type(value) is int:
        try:
            float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} exceeds finite float range") from exc
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return 0.0 if value == 0.0 else value
    raise TypeError(f"{name} must be an int or float")


def _unit(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int")
    if value not in UNITS:
        raise ValueError(f"{name} must be 4 or 7, got {value}")
    return value


def _int_to_floats(value: int) -> list[float]:
    parts: list[float] = []
    rem = value
    while rem:
        hi = float(rem)
        parts.append(hi)
        rem -= int(hi)
    return parts


def _mean(values: Sequence[int | float], n: int) -> float:
    if not values:
        return 0.0
    int_sum = 0
    floats: list[float] = []
    for v in values:
        if type(v) is int:
            int_sum += v
        else:
            floats.append(v)
    if not floats:
        avg = int_sum / n
    elif int_sum == 0:
        try:
            avg = math.fsum(floats) / n
        except OverflowError:
            avg = math.fsum(v / n for v in floats)
    else:
        try:
            avg = math.fsum((*floats, *_int_to_floats(int_sum))) / n
        except OverflowError:
            avg = math.fsum((*(v / n for v in floats), int_sum / n))
    return 0.0 if avg == 0.0 else avg


def _policy_metrics(
    deltas: list[int | float], choices: list[int]
) -> tuple[dict[str, int | float], list[int | float]]:
    regrets: list[int | float] = []
    skirms = 0
    mistakes = 0
    worst: int | float = 0.0
    for delta, unit in zip(deltas, choices):
        if unit == SKIRMISHER:
            skirms += 1
        if (delta > 0 and unit == ARCHER) or (delta < 0 and unit == SKIRMISHER):
            reg = abs(delta)
            regrets.append(reg)
            mistakes += 1
            if reg > worst:
                worst = reg
        else:
            regrets.append(0)
    worst_f = float(worst)
    return (
        {
            "regret": _mean(regrets, len(deltas)),
            "skirms": skirms,
            "mistakes": mistakes,
            "worst": 0.0 if worst_f == 0.0 else worst_f,
        },
        regrets,
    )


def evaluate(
    deltas: object,
    predicted: object,
    baseline: object,
) -> dict[str, object]:
    """Evaluate paired holdout regret of predicted vs baseline archer/skirmisher choices.

    Compares paired samples only and makes no statistical significance claim.
    Positive delta favors skirmisher (7); negative favors archer (4); zero is a tie.
    """
    d_seq = _sequence(deltas, "deltas")
    p_seq = _sequence(predicted, "predicted")
    b_seq = _sequence(baseline, "baseline")

    n = len(d_seq)
    if n == 0:
        raise ValueError("inputs must be non-empty")
    if len(p_seq) != n or len(b_seq) != n:
        raise ValueError("deltas, predicted, and baseline must have the same length")

    clean_deltas = [_delta(d_seq[i], f"deltas[{i}]") for i in range(n)]
    clean_pred = [_unit(p_seq[i], f"predicted[{i}]") for i in range(n)]
    clean_base = [_unit(b_seq[i], f"baseline[{i}]") for i in range(n)]

    ties = sum(delta == 0 for delta in clean_deltas)
    cand_metrics, cand_regrets = _policy_metrics(clean_deltas, clean_pred)
    base_metrics, base_regrets = _policy_metrics(clean_deltas, clean_base)
    archer_metrics, _ = _policy_metrics(clean_deltas, [ARCHER] * n)
    skirm_metrics, _ = _policy_metrics(clean_deltas, [SKIRMISHER] * n)

    diff_count = 0
    better = 0
    worse = 0
    paired_gains: list[int | float] = []
    for pred_u, base_u, c_reg, b_reg in zip(
        clean_pred, clean_base, cand_regrets, base_regrets
    ):
        if pred_u != base_u:
            diff_count += 1
        if c_reg < b_reg:
            better += 1
            paired_gains.append(b_reg)
        elif c_reg > b_reg:
            worse += 1
            paired_gains.append(-c_reg)

    return {
        "n": n,
        "ties": ties,
        "candidate": cand_metrics,
        "baseline": base_metrics,
        "archer": archer_metrics,
        "skirmisher": skirm_metrics,
        "change": {
            "count": diff_count,
            "better": better,
            "worse": worse,
            "gain": _mean(paired_gains, n),
        },
    }
