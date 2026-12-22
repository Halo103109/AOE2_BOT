"""Threshold-stratum coverage summary for same-split, same-mode simulated orders.

Diagnostic coverage report only: never use this summary for model selection or
sample filtering. Orders are partitioned into mutually exclusive strata using
three threshold bits in mass/wood/food order: ``raw[0] < 4``, ``budget[1] < 35``,
and ``budget[0] < 75`` (keys ``"000"``..``"111"``). One map opening (``group`` /
seed) may emit orders across states and therefore appear in multiple strata;
per-stratum ``groups`` counts overlap and cannot be summed as unique seeds.
Empty strata are omitted rather than estimated.
"""

from __future__ import annotations

from fractions import Fraction
import math

FIELDS = ("group", "raw", "budget", "take", "base", "gain")
STRATA = tuple(f"{i:03b}" for i in range(8))
NOTE = "Diagnostic coverage only (no model selection); one group/seed may appear in multiple strata."


def _parse(row: object, idx: int) -> tuple[str, str, bool, bool, Fraction]:
    label = f"rows[{idx}]"
    if not isinstance(row, dict):
        raise ValueError(f"{label} must be a dict")
    missing = [k for k in FIELDS if k not in row]
    if missing:
        raise ValueError(f"{label} missing fields: {', '.join(missing)}")
    group, raw, budget = row["group"], row["raw"], row["budget"]
    take, base, gain = row["take"], row["base"], row["gain"]
    if type(group) is not str or not group.strip():
        raise ValueError(f"{label}.group must be a non-empty string")
    if (not isinstance(raw, list) or len(raw) != 12
            or any(type(v) is not int or (i != 9 and v < 0) for i, v in enumerate(raw))):
        raise ValueError(f"{label}.raw must be a 12-int list (only index 9 may be negative)")
    if not isinstance(budget, list) or len(budget) != 4 or any(type(v) is not int or v < 0 for v in budget):
        raise ValueError(f"{label}.budget must be a 4-int non-negative list")
    if type(take) is not bool or type(base) is not bool:
        raise ValueError(f"{label}.take and {label}.base must be bools")
    if type(gain) not in (int, float):
        raise ValueError(f"{label}.gain must be a finite int or float")
    try:
        finite = math.isfinite(gain)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{label}.gain must be finite")
    key = f"{int(raw[0] < 4)}{int(budget[1] < 35)}{int(budget[0] < 75)}"
    return key, group, take, base, Fraction(gain)


def summarize(rows: list[dict]) -> dict[str, dict[str, int | float]]:
    """Summarize observed mass/wood/food strata for one split and mode (diagnostic only).

    Omits empty strata, performs no model selection, and allows the same
    ``group`` (map seed) to appear in multiple strata.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    buckets: dict[str, list[tuple[str, bool, bool, Fraction]]] = {}
    for idx, row in enumerate(rows):
        key, group, take, base, gain = _parse(row, idx)
        buckets.setdefault(key, []).append((group, take, base, gain))
    out: dict[str, dict[str, int | float]] = {}
    for key in STRATA:
        items = buckets.get(key)
        if not items:
            continue
        by_group: dict[str, list[Fraction]] = {}
        for group, take, base, gain in items:
            by_group.setdefault(group, []).append((take - base) * gain)
        means = [sum(vals) / len(vals) for vals in by_group.values()]
        mean = float(sum(means) / len(means))
        out[key] = {
            "orders": len(items), "groups": len(by_group),
            "changes": sum(take for _, take, _, _ in items),
            "disagreements": sum(take != base for _, take, base, _ in items),
            "mean_gain_vs_base": 0.0 if mean == 0.0 else mean,
        }
    return out
