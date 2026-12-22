"""Measure the smallest loss forced by sharing one command per visible state.

Pure Python 3.11+ standard-library helper, in-memory only. Descriptive for the
given rows: it never reports which command is best, must not be used to select
a policy, and is not a lower bound on loss for unseen openings.
"""

from __future__ import annotations

from fractions import Fraction
import math


def _number(value: object, label: str) -> Fraction:
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return Fraction(value)
    raise ValueError(f"{label} must be a finite int or float")


def _parse_row(
    row: object, label: str
) -> tuple[tuple[Fraction, ...], dict[str, Fraction]]:
    if type(row) is not dict:
        raise ValueError(f"{label} must be a dict")
    view, values = row.get("view"), row.get("values")
    if type(view) is not list or not view:
        raise ValueError(f"{label}.view must be a non-empty list")
    if type(values) is not dict or not values:
        raise ValueError(f"{label}.values must be a non-empty dict")
    if any(type(name) is not str or not name.strip() for name in values):
        raise ValueError(f"{label}.values keys must be non-empty strings")
    return (
        tuple(_number(item, f"{label}.view") for item in view),
        {name: _number(item, f"{label}.values") for name, item in values.items()},
    )


def summarize(rows: list[dict[str, object]]) -> dict[str, int | float]:
    """Summarize unavoidable loss from giving identical views the same command.

    Each row is one independent opening: ``view`` is a non-empty list of finite
    numbers (equal length across rows) and ``values`` maps each legal first
    command to its finite reference return with the second step chosen in
    hindsight (higher is better). Rows with equal views must share the same
    legal commands. Any other key (scenario, seed, ...) is ignored.

    Per view, A sums each row's own best value and B is the best total under
    one shared command. ``floor`` is ``sum(A - B) / rows``; a view conflicts
    when A > B. Arithmetic is exact until ``floor`` is converted to float.
    """
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")

    groups: dict[tuple[Fraction, ...], list[dict[str, Fraction]]] = {}
    width = None
    for idx, row in enumerate(rows):
        label = f"rows[{idx}]"
        view, values = _parse_row(row, label)
        if width is None:
            width = len(view)
        if len(view) != width:
            raise ValueError(f"{label}.view must have the same length as rows[0].view")
        group = groups.setdefault(view, [])
        if group and values.keys() != group[0].keys():
            raise ValueError(f"{label}.values keys must match rows with the same view")
        group.append(values)

    repeated_rows = conflicts = conflict_rows = 0
    loss = Fraction(0)
    for group in groups.values():
        separate = sum(max(values.values()) for values in group)
        shared = max(sum(values[name] for values in group) for name in group[0])
        if len(group) > 1:
            repeated_rows += len(group)
        if separate > shared:
            conflicts += 1
            conflict_rows += len(group)
            loss += separate - shared

    try:
        floor = float(loss / len(rows))
    except OverflowError as exc:
        raise ValueError("floor exceeds finite float range") from exc
    return {
        "rows": len(rows),
        "states": len(groups),
        "repeated_rows": repeated_rows,
        "conflicts": conflicts,
        "conflict_rows": conflict_rows,
        "floor": floor,
    }
