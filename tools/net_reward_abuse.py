"""Count, per action, how often a score ranks it top against the long-run reference.

Pure standard-library, in-memory helper. Each row is one decision point of the
same scenario. Actions are opaque names: holding, retreating and attacking get
no prior preference, so only the supplied reference decides whether a top score
was earned. Descriptive counts only, not win rates or proof of an exploit.
"""

from __future__ import annotations

import math


def _values(row: dict, field: str, label: str) -> dict[str, int | float]:
    values = row.get(field)
    if type(values) is not dict or len(values) < 2:
        raise ValueError(f"{label}.{field} must be a dict with at least two actions")
    for action, value in values.items():
        if type(action) is not str or not action.strip():
            raise ValueError(f"{label}.{field} action names must be non-empty strings")
        try:
            valid = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"{label}.{field}[{action!r}] must be a finite int or float")
    return values


def summarize(rows: list[dict[str, object]]) -> dict[str, dict[str, int | float]]:
    """Return per-action counts, sorted by action name; ties share the top.

    ``false_top`` counts rows where the action scores highest (alone or tied)
    while its reference is strictly below the row's best; ``sole_false_top`` is
    the untied subset, ``worst_miss`` the largest such reference loss (else 0)
    and ``miss_groups`` the number of distinct groups involved. Extra row keys
    are ignored, inputs are not mutated, malformed input raises ``ValueError``.
    """
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    stats: dict[str, dict[str, int | float]] = {}
    groups: dict[str, set[str]] = {}
    for idx, row in enumerate(rows):
        label = f"rows[{idx}]"
        if type(row) is not dict:
            raise ValueError(f"{label} must be a dict")
        group = row.get("group")
        if type(group) is not str or not group.strip():
            raise ValueError(f"{label}.group must be a non-empty string")
        score = _values(row, "score", label)
        reference = _values(row, "reference", label)
        if score.keys() != reference.keys():
            raise ValueError(f"{label} score and reference must have the same actions")

        high, ideal = max(score.values()), max(reference.values())
        sole = sum(value == high for value in score.values()) == 1
        for action, value in score.items():
            out = stats.setdefault(action, dict.fromkeys(
                ("available", "top", "best", "false_top", "sole_false_top", "worst_miss"), 0))
            missed = groups.setdefault(action, set())
            is_top, is_best = value == high, reference[action] == ideal
            out["available"] += 1
            out["top"] += is_top
            out["best"] += is_best
            if is_top and not is_best:
                miss = ideal - reference[action]
                if not math.isfinite(miss):
                    raise ValueError(f"{label}.reference range overflows a finite float")
                out["false_top"] += 1
                out["sole_false_top"] += sole
                out["worst_miss"] = max(out["worst_miss"], miss)
                missed.add(group)
    return {action: {**stats[action], "miss_groups": len(groups[action])}
            for action in sorted(stats)}
