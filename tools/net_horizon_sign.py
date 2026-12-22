"""Descriptive sign agreement between early exchange and late reward deltas.

Summarizes whether short-horizon combat-exchange changes (``early``) and
long-horizon reward changes (``late``) for the same simulated choice move in
the same direction. Rows are grouped by map seed (``group``).

Purely descriptive: ``agreement`` averages within-group ``agree`` shares over
double-non-zero rows only, weighted equally across informative groups (groups
with at least one double-non-zero row). Never read it as a share of all orders
or as a win rate, and do not use this summary for model selection or confidence
judgments.
"""

from __future__ import annotations

from fractions import Fraction
import math

FIELDS = ("group", "early", "late")
CATEGORIES = ("agree", "reverse", "early_zero", "late_zero", "both_zero", "missing")


def _parse_metric(value: object, label: str) -> int | float | None:
    if value is None:
        return None
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite int, float, or None")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{label} must be finite")
    return value


def _classify(row: object, idx: int) -> tuple[str, str]:
    label = f"rows[{idx}]"
    if not isinstance(row, dict):
        raise ValueError(f"{label} must be a dict")
    missing = [key for key in FIELDS if key not in row]
    if missing:
        raise ValueError(f"{label} missing fields: {', '.join(missing)}")
    group = row["group"]
    if type(group) is not str or not group.strip():
        raise ValueError(f"{label}.group must be a non-empty string")
    early = _parse_metric(row["early"], f"{label}.early")
    late = _parse_metric(row["late"], f"{label}.late")
    if early is None or late is None:
        return group, "missing"
    if early == 0 and late == 0:
        return group, "both_zero"
    if early == 0:
        return group, "early_zero"
    if late == 0:
        return group, "late_zero"
    return group, "agree" if (early > 0) == (late > 0) else "reverse"


def summarize(rows: list[dict]) -> dict[str, int | float | None]:
    """Summarize sign agreement between ``early`` and ``late`` deltas.

    Classifies every row into one of six mutually exclusive categories:
    ``missing`` (either metric is ``None``), ``both_zero``, ``early_zero``,
    ``late_zero``, ``agree`` (both non-zero with the same sign), or ``reverse``
    (both non-zero with opposite signs).

    ``agreement`` is the equal-weighted mean over ``informative_groups`` of each
    group's ``agree / (agree + reverse)`` share, or ``None`` if no row has both
    metrics non-zero. Extra keys on row dicts are ignored; input is not mutated.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    counts = {name: 0 for name in CATEGORIES}
    all_groups: set[str] = set()
    informative: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        group, category = _classify(row, idx)
        counts[category] += 1
        all_groups.add(group)
        if category in ("agree", "reverse"):
            pair = informative.setdefault(group, [0, 0])
            pair[0] += category == "agree"
            pair[1] += 1
    agreement: float | None = None
    if informative:
        shares = (Fraction(agree, total) for agree, total in informative.values())
        agreement = float(sum(shares) / len(informative))
    return {
        "orders": len(rows),
        "groups": len(all_groups),
        "informative_groups": len(informative),
        **counts,
        "agreement": agreement,
    }
