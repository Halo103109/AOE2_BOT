"""Paired, family-stratified bootstrap intervals for a policy against controls.

Pure Python 3.11+ standard-library helper, in-memory only. Each row must be one
independent opening: aggregate multiple trajectories of the same opening before
calling, because repeated ``group`` values are rejected rather than resampled.

Statistics only: performs no I/O and makes no release decision.
"""

from __future__ import annotations

import math
import random

REQUIRED_FIELDS = ("group", "family", "reference", "controls")


def _text(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _finite(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite int or float")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _parse(rows: object) -> tuple[list[str], list[tuple[str, str, list[float]]]]:
    """Return sorted control names and (family, group, per-control deltas) rows."""
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    names: list[str] = []
    seen: set[str] = set()
    parsed = []
    for idx, row in enumerate(rows):
        label = f"rows[{idx}]"
        if type(row) is not dict:
            raise ValueError(f"{label} must be a dict")
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            raise ValueError(f"{label} missing required fields: {', '.join(missing)}")
        group = _text(row["group"], f"{label}.group")
        if group in seen:
            raise ValueError(f"{label}.group {group!r} is duplicated; one row per opening")
        seen.add(group)
        family = _text(row["family"], f"{label}.family")
        reference = _finite(row["reference"], f"{label}.reference")
        controls = row["controls"]
        if type(controls) is not dict or not controls:
            raise ValueError(f"{label}.controls must be a non-empty dict")
        for name in controls:
            _text(name, f"{label}.controls key")
        if idx == 0:
            names = sorted(controls)
        elif controls.keys() != set(names):
            raise ValueError(f"{label}.controls keys must match rows[0].controls")
        deltas = [
            _finite(
                reference - _finite(controls[name], f"{label}.controls[{name!r}]"),
                f"{label} delta against {name!r}",
            )
            for name in names
        ]
        parsed.append((family, group, deltas))
    parsed.sort(key=lambda item: item[:2])
    return names, parsed


def _mean(values: list[float]) -> float:
    try:
        return math.fsum(values) / len(values) + 0.0
    except OverflowError:
        raise ValueError("reward differences are too large to average") from None


def _quantile(ordered: list[float], p: float) -> float:
    """Linearly interpolate sorted values at position ``(len - 1) * p``."""
    position = (len(ordered) - 1) * p
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    value = ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return _finite(value, "interval bound")


def intervals(
    rows: list[dict[str, object]], *, draws: int = 2000, seed: int = 76
) -> dict[str, dict[str, object]]:
    """Return the mean paired delta and 95% bootstrap interval per control.

    Deltas are ``reference - control`` on the same opening, so positive favours
    the new policy. Every draw resamples openings with replacement inside each
    family at its original row count, shares that sample across all controls,
    and averages over all sampled openings, keeping original family weights.
    Extra row keys are ignored, inputs are not mutated, and row order does not
    affect the result.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("draws must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    names, parsed = _parse(rows)

    strata: dict[str, list[int]] = {}
    for idx, (family, _, _) in enumerate(parsed):
        strata.setdefault(family, []).append(idx)
    columns = [[deltas[col] for _, _, deltas in parsed] for col in range(len(names))]

    rng = random.Random(seed)
    means: list[list[float]] = [[] for _ in names]
    for _ in range(draws):
        sample = [
            idx for members in strata.values() for idx in rng.choices(members, k=len(members))
        ]
        for column, collected in zip(columns, means):
            collected.append(_mean([column[idx] for idx in sample]))

    result: dict[str, dict[str, object]] = {}
    for name, column, collected in zip(names, columns, means):
        collected.sort()
        result[name] = {
            "mean": _mean(column),
            "ci95": [_quantile(collected, 0.025), _quantile(collected, 0.975)],
        }
    return result
