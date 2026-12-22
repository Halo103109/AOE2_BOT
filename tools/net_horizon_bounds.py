"""Descriptive terminal-score bounds for paired original/switched branches.

Every row is one order. Three situations are kept apart:

* untouched: no intervention happened, so there is no second branch. Both
  outcomes must be ``None``; the row stays in the denominator with difference 0
  and is counted neither as a draw nor as a natural finish.
* resolved: the intervention happened and both branches finished naturally.
* unresolved: the intervention happened and at least one branch timed out. The
  timed-out score is only known to lie in [0, 1], so the row contributes a
  range instead of being dropped or scored as a win.

``lower`` and ``upper`` are the extreme means compatible with the unknown
timeout scores. They are not a statistical confidence interval and say nothing
about sampling error.
"""

from __future__ import annotations

from fractions import Fraction

FIELDS = ("group", "original", "switched", "intervened")
# Score range (low, high) of each outcome, relative to the tested seat.
SCORES = {
    "win": (Fraction(1), Fraction(1)),
    "draw": (Fraction(1, 2), Fraction(1, 2)),
    "loss": (Fraction(0), Fraction(0)),
    "timeout": (Fraction(0), Fraction(1)),
}


def _parse(row: object, idx: int) -> tuple[str, str | None, str | None]:
    """Validate one row; both outcomes are ``None`` exactly when untouched."""
    label = f"rows[{idx}]"
    if not isinstance(row, dict):
        raise ValueError(f"{label} must be a dict")
    missing = [key for key in FIELDS if key not in row]
    if missing:
        raise ValueError(f"{label} missing fields: {', '.join(missing)}")
    group, intervened = row["group"], row["intervened"]
    if type(group) is not str or not group.strip():
        raise ValueError(f"{label}.group must be a non-empty string")
    if type(intervened) is not bool:
        raise ValueError(f"{label}.intervened must be a bool")
    for key in ("original", "switched"):
        value = row[key]
        if not intervened:
            if value is not None:
                raise ValueError(f"{label}.{key} must be None without an intervention")
        elif type(value) is not str or value not in SCORES:
            raise ValueError(f"{label}.{key} must be one of {', '.join(SCORES)} after an intervention")
    return group, row["original"], row["switched"]


def summarize(rows: list[dict]) -> dict[str, int | float]:
    """Bound the mean switched-minus-original score, weighting groups equally.

    Differences are averaged within each group first, then across groups, and
    all rows are included. ``better``/``equal``/``worse`` only count orders with
    an intervention whose two branches both finished naturally, so
    ``orders == untouched + unresolved + better + equal + worse``.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    by_group: dict[str, list[tuple[Fraction, Fraction]]] = {}
    counts = dict.fromkeys(("untouched", "unresolved", "better", "equal", "worse"), 0)
    for idx, row in enumerate(rows):
        group, original, switched = _parse(row, idx)
        if original is None or switched is None:
            low = high = Fraction(0)
            kind = "untouched"
        else:
            original_low, original_high = SCORES[original]
            switched_low, switched_high = SCORES[switched]
            low = switched_low - original_high
            high = switched_high - original_low
            if "timeout" in (original, switched):
                kind = "unresolved"
            else:
                kind = "better" if low > 0 else "worse" if low < 0 else "equal"
        counts[kind] += 1
        by_group.setdefault(group, []).append((low, high))

    def grouped_mean(side: int) -> float:
        means = [sum(pair[side] for pair in pairs) / len(pairs) for pairs in by_group.values()]
        return float(sum(means) / len(means))

    return {
        "lower": grouped_mean(0), "upper": grouped_mean(1),
        "orders": len(rows), "groups": len(by_group), **counts,
    }
