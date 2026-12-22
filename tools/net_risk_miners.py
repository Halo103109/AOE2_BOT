"""Paired villager-survival risk summary for old vs. new strategy comparisons.

Pure deterministic statistics over caller-supplied paired openings; descriptive
only and must not be used to pick a policy from the same batch of openings.
"""

from __future__ import annotations


def _count(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative int")
    return value


def summarize(rows: list[dict[str, object]]) -> dict[str, int | float]:
    """Summarize paired miner survival, wipeouts, and worst-quarter deltas."""
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")

    seen: set[str] = set()
    diffs: list[int] = []
    before_zero = after_zero = new_zero = saved = worse = better = 0

    for idx, row in enumerate(rows):
        label = f"rows[{idx}]"
        if type(row) is not dict:
            raise ValueError(f"{label} must be a dict")
        group = row.get("group")
        if type(group) is not str or not group.strip():
            raise ValueError(f"{label}.group must be a non-empty string")
        if group in seen:
            raise ValueError(f"duplicate group: {group!r}")
        seen.add(group)

        before = _count(row.get("before"), f"{label}.before")
        after = _count(row.get("after"), f"{label}.after")
        before_zero += before == 0
        after_zero += after == 0
        new_zero += before > 0 and after == 0
        saved += before == 0 and after > 0
        worse += after < before
        better += after > before
        diffs.append(after - before)

    diffs.sort()
    n = len(diffs)
    full, rem = divmod(n, 4)
    return {
        "pairs": n,
        "before_zero": before_zero,
        "after_zero": after_zero,
        "new_zero": new_zero,
        "saved": saved,
        "worse": worse,
        "better": better,
        "delta": sum(diffs) / n,
        "worst": diffs[0],
        "bottom_quarter": (4 * sum(diffs[:full]) + rem * diffs[full]) / n,
    }
