"""Economic side effects of single offline unit swaps, policy versus fixed baseline.

Each row is one replayed order. Its deltas are "swap to skirmisher minus keep the
foot archer"; ``take`` and ``base`` say whether the policy and the baseline swap.
An order therefore changes by ``(take - base) * delta``: it can move either way,
and is zero when both agree. ``villagers`` (still alive) and ``produced_villagers``
(ever created) are separate metrics, so losses are not mistaken for production.
Means weight every group (map seed) equally and keep unswapped and agreeing rows.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from fractions import Fraction
import math

METRICS = ("villagers", "produced_villagers", "balance")
FIELDS = ("group", "take", "base", *METRICS)


def _parse(raw: object, idx: int) -> tuple[str, int, dict]:
    """Return (group, take - base, signed change per metric) for one valid row."""
    label = f"rows[{idx}]"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a mapping")
    missing = [key for key in FIELDS if key not in raw]
    if missing:
        raise ValueError(f"{label} missing fields: {', '.join(missing)}")
    group = raw["group"]
    if not isinstance(group, str) or not group.strip():
        raise ValueError(f"{label}.group must be a non-empty string")
    for key in ("take", "base"):
        if not isinstance(raw[key], bool):
            raise ValueError(f"{label}.{key} must be a bool")
    for key in METRICS:
        value, kinds = raw[key], (int, float) if key == "balance" else (int,)
        if isinstance(value, bool) or not isinstance(value, kinds):
            raise ValueError(f"{label}.{key} must be {' or '.join(k.__name__ for k in kinds)}")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"{label}.{key} must be finite")
    sign = raw["take"] - raw["base"]
    return group, sign, {key: sign * raw[key] for key in METRICS}


def summarize(rows: Iterable[Mapping]) -> dict:
    """Summarize policy-minus-baseline changes; raise ValueError on bad input.

    ``below``/``above`` count orders under/over the baseline and ``worst`` is the
    most negative single-order change (0 if none). Sums are exact, so row order
    cannot alter the result. Fields outside ``FIELDS`` are ignored.
    """
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise ValueError("rows must be an iterable of row mappings")
    parsed = [_parse(raw, idx) for idx, raw in enumerate(rows)]
    if not parsed:
        raise ValueError("rows must not be empty")
    groups: dict[str, list[dict]] = {}
    for group, _, change in parsed:
        groups.setdefault(group, []).append(change)
    result = {"rows": len(parsed), "groups": len(groups),
              "disagreements": sum(sign != 0 for _, sign, _ in parsed)}
    for key in METRICS:
        values = [change[key] for _, _, change in parsed]
        means = [sum(Fraction(c[key]) for c in members) / len(members) for members in groups.values()]
        result[key] = {"mean": float(sum(means) / len(means)), "below": sum(v < 0 for v in values),
                       "above": sum(v > 0 for v in values), "worst": min(0, *values)}
    return result
