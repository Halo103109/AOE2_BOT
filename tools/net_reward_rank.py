"""Audit how much longer-horizon reference value top-scored actions lose.

Pure Python 3.11+ standard-library helper, in-memory only. Evaluates each
decision point by weighting all actions tied for the highest reward score
equally (no arbitrary tie-breaking, no reranking, no file I/O), averages row
metrics within each map group, and averages group means with equal weight.
"""

from __future__ import annotations

from fractions import Fraction
import math


def _parse_number(value: object, label: str) -> Fraction:
    if type(value) is int:
        return Fraction(value)
    if type(value) is float and math.isfinite(value):
        return Fraction(value)
    raise ValueError(f"{label} must be a finite int or float")


def _parse_mapping(mapping: object, label: str) -> dict[str, Fraction]:
    if type(mapping) is not dict:
        raise ValueError(f"{label} must be a dict")
    if len(mapping) < 2:
        raise ValueError(f"{label} must have at least 2 actions")
    parsed: dict[str, Fraction] = {}
    for action, value in mapping.items():
        if type(action) is not str or not action.strip():
            raise ValueError(f"{label} action names must be non-empty strings")
        parsed[action] = _parse_number(value, f"{label}[{action!r}]")
    return parsed


def _parse_row(
    row: object, idx: int
) -> tuple[str, dict[str, Fraction], dict[str, Fraction]]:
    label = f"rows[{idx}]"
    if type(row) is not dict:
        raise ValueError(f"{label} must be a dict")
    for field in ("group", "score", "reference"):
        if field not in row:
            raise ValueError(f"{label} missing required field {field!r}")

    group = row["group"]
    if type(group) is not str or not group.strip():
        raise ValueError(f"{label}.group must be a non-empty string")

    score = _parse_mapping(row["score"], f"{label}.score")
    reference = _parse_mapping(row["reference"], f"{label}.reference")
    if score.keys() != reference.keys():
        raise ValueError(
            f"{label}.score and {label}.reference must share identical action keys"
        )
    return group, score, reference


def _mean(values: list[Fraction]) -> Fraction:
    return sum(values, Fraction(0)) / len(values)


def _to_float(value: Fraction, label: str) -> float:
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc
    if not math.isfinite(out):
        raise ValueError(f"{label} exceeds finite float range")
    return 0.0 if out == 0.0 else out


def summarize(rows: list[dict[str, object]]) -> dict[str, int | float]:
    """Summarize reward-top regret against longer-horizon reference values.

    Each row in ``rows`` must contain ``group`` (non-empty string), ``score``,
    and ``reference`` (dicts sharing at least two non-empty action keys with
    finite int/float values, excluding ``bool``). Extra keys are ignored and
    inputs are never mutated.

    Per row, all actions achieving the maximum ``score`` receive equal weight:
    ``regret = max_ref - mean(top_refs)``, ``optimistic = max_ref - max(top_refs)``,
    and ``pessimistic = max_ref - min(top_refs)``. Each metric is averaged within
    its ``group`` and then averaged with equal weight across groups.
    """
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")

    ties = 0
    misses = 0
    ambiguous = 0
    by_group: dict[str, list[tuple[Fraction, Fraction, Fraction]]] = {}

    for idx, raw in enumerate(rows):
        group, score, reference = _parse_row(raw, idx)
        best_score = max(score.values())
        top_refs = [
            reference[action] for action, val in score.items() if val == best_score
        ]
        best_ref = max(reference.values())
        max_top_ref = max(top_refs)
        min_top_ref = min(top_refs)

        if len(top_refs) > 1:
            ties += 1
        if max_top_ref < best_ref:
            misses += 1
        if max_top_ref > min_top_ref:
            ambiguous += 1

        by_group.setdefault(group, []).append(
            (
                best_ref - _mean(top_refs),
                best_ref - max_top_ref,
                best_ref - min_top_ref,
            )
        )

    group_regrets = [_mean([m[0] for m in items]) for items in by_group.values()]
    group_optimistics = [_mean([m[1] for m in items]) for items in by_group.values()]
    group_pessimistics = [_mean([m[2] for m in items]) for items in by_group.values()]

    return {
        "rows": len(rows),
        "groups": len(by_group),
        "ties": ties,
        "misses": misses,
        "ambiguous": ambiguous,
        "regret": _to_float(_mean(group_regrets), "regret"),
        "optimistic": _to_float(_mean(group_optimistics), "optimistic"),
        "pessimistic": _to_float(_mean(group_pessimistics), "pessimistic"),
    }
