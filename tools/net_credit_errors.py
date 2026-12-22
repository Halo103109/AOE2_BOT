"""Separate bootstrap-target misses from first-round network fit differences.

Pure standard-library, in-memory helper. Each row maps the same commands to an
``observed`` return, a ``bootstrap`` target and a ``trained`` prediction, higher
being better. Descriptive only: the counts and means show where choices differ.
They are not causal and do not prove why a policy produces too much or too little.
"""

from __future__ import annotations

from fractions import Fraction
import math

FIELDS = ("observed", "bootstrap", "trained")


def _values(row: dict, field: str, label: str) -> dict[str, Fraction]:
    values = row.get(field)
    if type(values) is not dict or not values:
        raise ValueError(f"{label}.{field} must be a non-empty dict")
    parsed: dict[str, Fraction] = {}
    for command, value in values.items():
        if type(command) is not str or not command.strip():
            raise ValueError(f"{label}.{field} command names must be non-empty strings")
        if type(value) is not int and not (type(value) is float and math.isfinite(value)):
            raise ValueError(f"{label}.{field}[{command!r}] must be a finite int or float")
        parsed[command] = Fraction(value)
    return parsed


def _pick(values: dict[str, Fraction]) -> str:
    """Highest value; ties go to the lexicographically smallest command."""
    return min(values, key=lambda command: (-values[command], command))


def _mean(total: Fraction, count: int, label: str) -> float:
    try:
        return float(total / count)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc


def summarize(rows: list[dict[str, object]]) -> dict[str, int | float]:
    """Compare the commands chosen by each table, always scored on ``observed``.

    Per row, A, B and C are the observed returns of the commands ranked first by
    ``observed``, ``bootstrap`` and ``trained``. Counts: ``target_miss`` B < A,
    ``model_miss`` C < A, ``helped`` C > B, ``hurt`` C < B. Means over all rows:
    ``target_regret`` A - B, ``fit_delta`` B - C (positive: worse after fitting)
    and ``policy_regret`` A - C, which is the exact sum of the other two before
    rounding to float.

    This is an accounting split, not a causal attribution. Row and key order do
    not matter, extra row keys are ignored, inputs are not mutated, and malformed
    input raises ``ValueError``.
    """
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    counts = dict.fromkeys(("target_miss", "model_miss", "helped", "hurt"), 0)
    target_total = fit_total = Fraction(0)
    for idx, row in enumerate(rows):
        label = f"rows[{idx}]"
        if type(row) is not dict:
            raise ValueError(f"{label} must be a dict")
        observed, bootstrap, trained = (_values(row, field, label) for field in FIELDS)
        if not observed.keys() == bootstrap.keys() == trained.keys():
            raise ValueError(f"{label} fields must have the same commands")
        best = max(observed.values())
        target, model = observed[_pick(bootstrap)], observed[_pick(trained)]
        counts["target_miss"] += target < best
        counts["model_miss"] += model < best
        counts["helped"] += model > target
        counts["hurt"] += model < target
        target_total += best - target
        fit_total += target - model
    return {
        "rows": len(rows),
        **counts,
        "target_regret": _mean(target_total, len(rows), "target_regret"),
        "fit_delta": _mean(fit_total, len(rows), "fit_delta"),
        "policy_regret": _mean(target_total + fit_total, len(rows), "policy_regret"),
    }
