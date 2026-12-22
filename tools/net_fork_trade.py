"""Count how often exchange gain coincides with lower stock or fewer villagers.

Pure standard-library helper, in-memory only. Descriptive counts, no optimization.
"""
from __future__ import annotations

import math


def _finite(val: object) -> bool:
    return type(val) is int or (type(val) is float and math.isfinite(val))


def _check(row: object, label: str) -> dict:
    if type(row) is not dict:
        raise ValueError(f"{label} must be a dict")
    if row.get("split") != "train":
        raise ValueError(f"{label}.split must be 'train'")
    if type(row.get("group")) is not str or not row["group"].strip():
        raise ValueError(f"{label}.group must be a non-empty string")
    for key in ("gain", "balance"):
        if not _finite(row.get(key)):
            raise ValueError(f"{label}.{key} must be a finite number")
    for key in ("villagers", "produced_villagers"):
        if type(row.get(key)) is not int:
            raise ValueError(f"{label}.{key} must be an int")
    return row


def _bucket(rows: list[dict]) -> dict[str, int]:
    workers = [(r["villagers"] < 0, r["produced_villagers"] < 0) for r in rows]
    return {
        "rows": len(rows),
        "groups": len({r["group"] for r in rows}),
        "lower_balance": sum(r["balance"] < 0 for r in rows),
        "lower_alive": sum(alive for alive, _ in workers),
        "lower_produced": sum(produced for _, produced in workers),
        "lower_either_worker": sum(alive or produced for alive, produced in workers),
        "lower_both_workers": sum(alive and produced for alive, produced in workers),
        "higher_balance": sum(r["balance"] > 0 for r in rows),
    }


def summarize(rows: list[dict]) -> dict[str, int | dict[str, int]]:
    """Return raw counts split by the sign of ``gain`` for one match format.

    Each training row is one order: switching to skirmishers minus keeping bows.
    ``gain`` is the net exchange improvement, ``balance`` the final net asset
    difference, ``villagers`` the surviving and ``produced_villagers`` the
    cumulative recruited villager difference. A group may appear in several
    buckets, so bucket ``groups`` need not add up to the total.
    The caller must not mix match formats; extra keys are ignored.
    """
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    rows = [_check(row, f"rows[{i}]") for i, row in enumerate(rows)]
    return {
        "rows": len(rows),
        "groups": len({r["group"] for r in rows}),
        "positive": _bucket([r for r in rows if r["gain"] > 0]),
        "negative": _bucket([r for r in rows if r["gain"] < 0]),
        "flat": _bucket([r for r in rows if r["gain"] == 0]),
    }
