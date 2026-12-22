"""Separate picks that miss the score's top from scores whose top misses the reference.

Pure standard-library, in-memory helper. Each row is one opening whose legal
actions carry a ``score``, a longer-run ``reference`` and the ``picked`` action.
Descriptive counts only: no release decision and no model prediction.
"""

from __future__ import annotations

from fractions import Fraction
import math


def _values(row: dict, field: str, label: str) -> dict[str, Fraction]:
    values = row.get(field)
    if type(values) is not dict or not values:
        raise ValueError(f"{label}.{field} must be a non-empty dict")
    parsed: dict[str, Fraction] = {}
    for action, value in values.items():
        if type(action) is not str or not action.strip():
            raise ValueError(f"{label}.{field} action names must be non-empty strings")
        if type(value) is not int and not (type(value) is float and math.isfinite(value)):
            raise ValueError(f"{label}.{field}[{action!r}] must be a finite int or float")
        parsed[action] = Fraction(value)
    return parsed


def _top(values: dict[str, Fraction]) -> set[str]:
    high = max(values.values())
    return {action for action, value in values.items() if value == high}


def _mean(total: Fraction, count: int, label: str) -> float:
    try:
        return float(total / count)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc


def summarize(rows: list[dict[str, object]]) -> dict[str, int | float]:
    """Count where picks sit relative to the score's and the reference's top sets.

    With S and R the full sets of actions tied for the highest ``score`` and
    ``reference``, every row is exactly one of ``agree`` (picked in both),
    ``proxy_only`` (S only), ``future_only`` (R only) or ``neither``.
    Independently of the pick, ``unavoidable`` counts rows where S and R are
    disjoint, and ``ambiguous`` rows where they overlap but S also holds actions
    outside R. ``proxy_gap`` and ``future_gap`` are row means of the picked
    action's shortfall from the best score and best reference; each stays in its
    own unit, so the two must not be compared or combined.

    Extra row keys are ignored, inputs are not mutated, and malformed input
    raises ``ValueError``.
    """
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    counts = dict.fromkeys(
        ("agree", "proxy_only", "future_only", "neither", "unavoidable", "ambiguous"), 0)
    proxy_total = future_total = Fraction(0)
    for idx, row in enumerate(rows):
        label = f"rows[{idx}]"
        if type(row) is not dict:
            raise ValueError(f"{label} must be a dict")
        score = _values(row, "score", label)
        reference = _values(row, "reference", label)
        if score.keys() != reference.keys():
            raise ValueError(f"{label} score and reference must have the same actions")
        picked = row.get("picked")
        if type(picked) is not str or picked not in score:
            raise ValueError(f"{label}.picked must be one of the row's actions")

        proxy_top, future_top = _top(score), _top(reference)
        if picked in proxy_top:
            counts["agree" if picked in future_top else "proxy_only"] += 1
        else:
            counts["future_only" if picked in future_top else "neither"] += 1
        if proxy_top.isdisjoint(future_top):
            counts["unavoidable"] += 1
        elif not proxy_top <= future_top:
            counts["ambiguous"] += 1
        proxy_total += max(score.values()) - score[picked]
        future_total += max(reference.values()) - reference[picked]
    return {
        "rows": len(rows),
        **counts,
        "proxy_gap": _mean(proxy_total, len(rows), "proxy_gap"),
        "future_gap": _mean(future_total, len(rows), "future_gap"),
    }
