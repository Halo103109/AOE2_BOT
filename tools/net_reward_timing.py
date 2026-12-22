"""Estimate the value of waiting for raid information on paired openings.

Pure standard-library, in-memory helper. Each row is one independent seed with
quiet (no raid) and raid rewards for five fixed timings plus an externally
chosen ``respond`` policy. Fixed timings are selected from cross-seed means,
never per row, and ``respond`` is never replaced by a hindsight maximum.
"""

from __future__ import annotations

from fractions import Fraction
import math

FIXED = ("now_worker", "now_army", "hold", "later_worker", "later_army")
POLICIES = (*FIXED, "respond")
_POLICY_SET = frozenset(POLICIES)
PROBS = (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1))


def _number(value: object, label: str) -> Fraction:
    try:
        valid = type(value) in (int, float) and math.isfinite(float(value))
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{label} must be a finite int or float")
    return Fraction(value)


def _branch(row: dict[str, object], field: str, label: str) -> dict[str, Fraction]:
    branch = row.get(field)
    if type(branch) is not dict or branch.keys() != _POLICY_SET:
        raise ValueError(f"{label}.{field} must be a dict with exact timing keys")
    return {k: _number(branch[k], f"{label}.{field}[{k!r}]") for k in POLICIES}


def _to_float(value: Fraction, label: str) -> float:
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc
    if not math.isfinite(out):
        raise ValueError(f"{label} exceeds finite float range")
    return 0.0 if out == 0.0 else out


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    """Return equal-weight quiet/raid means and mixed-probability timing gains."""
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    seen: set[str] = set()
    quiet_sum = {k: Fraction(0) for k in POLICIES}
    raid_sum = {k: Fraction(0) for k in POLICIES}
    for idx, row in enumerate(rows):
        label = f"rows[{idx}]"
        if type(row) is not dict:
            raise ValueError(f"{label} must be a dict")
        group = row.get("group")
        if type(group) is not str or not group.strip() or group in seen:
            raise ValueError(f"{label}.group must be a unique non-empty string")
        seen.add(group)
        quiet, raid = _branch(row, "quiet", label), _branch(row, "raid", label)
        for k in POLICIES:
            quiet_sum[k] += quiet[k]
            raid_sum[k] += raid[k]

    n = len(rows)
    quiet_mean = {k: quiet_sum[k] / n for k in POLICIES}
    raid_mean = {k: raid_sum[k] / n for k in POLICIES}
    mix: list[dict[str, object]] = []
    for p in PROBS:
        mixed = {k: quiet_mean[k] * (1 - p) + raid_mean[k] * p for k in POLICIES}
        fixed = max(FIXED, key=mixed.__getitem__)
        response = mixed["respond"]
        mix.append({
            "p": float(p),
            "fixed": fixed,
            "response": _to_float(response, "response"),
            "gain": _to_float(response - mixed[fixed], "gain"),
        })
    return {
        "quiet": {k: _to_float(quiet_mean[k], f"quiet.{k}") for k in POLICIES},
        "raid": {k: _to_float(raid_mean[k], f"raid.{k}") for k in POLICIES},
        "mix": mix,
    }
