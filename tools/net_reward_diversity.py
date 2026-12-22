"""Summarize policy action diversity and paired control scores by scenario family.

Pure Python 3.11+ standard-library helper, in-memory only. Reports per-family
and pooled action counts, distinct ``(production, first, second)`` path counts,
mean reference scores, and paired comparisons against at least two controls.

Descriptive post-training check only: applies no diversity bonus or penalty,
draws no significance conclusions, invents no missing actions or family
weights, and performs no I/O.
"""

from __future__ import annotations

import math

STRING_FIELDS = ("family", "production", "first", "second")
REQUIRED_FIELDS = (*STRING_FIELDS, "reference", "controls")


def _parse_text(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _parse_finite(value: object, label: str) -> int | float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite int or float")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{label} must be finite")
    return value


def _parse_controls(
    value: object,
    label: str,
    expected: frozenset[str] | None,
) -> dict[str, int | float]:
    if type(value) is not dict:
        raise ValueError(f"{label} must be a dict")
    if len(value) < 2:
        raise ValueError(f"{label} must contain at least 2 controls")
    parsed: dict[str, int | float] = {}
    for name, score in value.items():
        key = _parse_text(name, f"{label} key")
        parsed[key] = _parse_finite(score, f"{label}[{key!r}]")
    if expected is not None and parsed.keys() != expected:
        raise ValueError(f"{label} keys must match rows[0].controls")
    return parsed


def _parse_row(
    row: object,
    idx: int,
    expected_controls: frozenset[str] | None,
) -> tuple[str, str, str, str, int | float, dict[str, int | float]]:
    label = f"rows[{idx}]"
    if type(row) is not dict:
        raise ValueError(f"{label} must be a dict")
    missing = [field for field in REQUIRED_FIELDS if field not in row]
    if missing:
        raise ValueError(f"{label} missing required fields: {', '.join(missing)}")
    family = _parse_text(row["family"], f"{label}.family")
    production = _parse_text(row["production"], f"{label}.production")
    first = _parse_text(row["first"], f"{label}.first")
    second = _parse_text(row["second"], f"{label}.second")
    reference = _parse_finite(row["reference"], f"{label}.reference")
    controls = _parse_controls(row["controls"], f"{label}.controls", expected_controls)
    return family, production, first, second, reference, controls


def _counts(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return {key: counts[key] for key in sorted(counts)}


def _mean(values: list[int | float]) -> float:
    return (math.fsum(values) / len(values)) + 0.0


def _aggregate(
    group: list[tuple[str, str, str, str, int | float, dict[str, int | float]]],
    control_names: tuple[str, ...],
) -> dict[str, object]:
    controls: dict[str, dict[str, int | float]] = {}
    for name in control_names:
        scores: list[int | float] = []
        diffs: list[int | float] = []
        better = 0
        same = 0
        worse = 0
        for _, _, _, _, ref, row_controls in group:
            score = row_controls[name]
            scores.append(score)
            diffs.append(ref - score)
            if ref > score:
                better += 1
            elif ref < score:
                worse += 1
            else:
                same += 1
        controls[name] = {
            "mean": _mean(scores),
            "delta": _mean(diffs),
            "better": better,
            "same": same,
            "worse": worse,
        }
    return {
        "rows": len(group),
        "production": _counts([item[1] for item in group]),
        "first": _counts([item[2] for item in group]),
        "second": _counts([item[3] for item in group]),
        "paths": len({(item[1], item[2], item[3]) for item in group}),
        "reference": _mean([item[4] for item in group]),
        "controls": controls,
    }


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    """Summarize action diversity and paired control outcomes overall and by family.

    Each entry in ``rows`` is one independent opening evaluation containing
    non-empty string fields ``family``, ``production``, ``first``, and
    ``second``, a finite numeric ``reference`` score (higher is better), and a
    ``controls`` mapping of at least two control names to finite numeric scores
    on the same opening. All rows must share the exact same ``controls`` keys;
    extra row keys are ignored and inputs are never mutated.
    """
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    parsed = []
    expected_controls: frozenset[str] | None = None
    for idx, row in enumerate(rows):
        item = _parse_row(row, idx, expected_controls)
        if expected_controls is None:
            expected_controls = frozenset(item[5])
        parsed.append(item)

    control_names = tuple(sorted(expected_controls))
    by_family: dict[str, list[tuple[str, str, str, str, int | float, dict[str, int | float]]]] = {}
    for item in parsed:
        by_family.setdefault(item[0], []).append(item)

    return {
        "all": _aggregate(parsed, control_names),
        "families": {
            family: _aggregate(by_family[family], control_names)
            for family in sorted(by_family)
        },
    }
