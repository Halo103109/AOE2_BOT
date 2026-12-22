"""Map which simulated production plans have the best mean at each raid chance.

Pure standard-library helper, in-memory only. The raid probability p is a free
axis: nothing here estimates how often raids really happen or issues commands.
"""

from __future__ import annotations

from fractions import Fraction
import math


def _means(values: object, label: str) -> dict[str, Fraction]:
    if type(values) is not dict or not values:
        raise ValueError(f"{label} must be a non-empty dict")
    for name, value in values.items():
        if type(name) is not str or not name.strip():
            raise ValueError(f"{label} keys must be non-empty strings")
        if type(value) is not int and not (type(value) is float and math.isfinite(value)):
            raise ValueError(f"{label}[{name!r}] must be a finite int or float")
    return {name: Fraction(value) for name, value in values.items()}


def segments(quiet: dict[str, int | float], raid: dict[str, int | float]) -> list[dict[str, object]]:
    """Split p in [0, 1] by which plans maximize (1-p)*quiet[name] + p*raid[name].

    Returns ascending, touching ``{'low', 'high', 'best'}`` segments. ``best``
    lists, sorted, every plan whose line is the maximum across the whole segment;
    ties at a single p are not listed. Crossings are exact and only converted to
    float on output; a segment too narrow for distinct float ends is omitted.
    """
    start, end = _means(quiet, "quiet"), _means(raid, "raid")
    if start.keys() != end.keys():
        raise ValueError("quiet and raid must have the same plan names")

    result: list[dict[str, object]] = []
    low = Fraction(0)
    while low < 1:
        # (value at low, slope): the steepest of the tied leaders wins just after low.
        lines = {name: (start[name] + low * (end[name] - start[name]), end[name] - start[name])
                 for name in start}
        value, slope = top = max(lines.values())
        # Only steeper lines, all strictly below at low, can overtake the leader.
        high = min([Fraction(1)] + [low + (value - v) / (s - slope)
                                    for v, s in lines.values() if s > slope])
        if float(low) < float(high):
            result.append({"low": float(low), "high": float(high),
                           "best": sorted(name for name in lines if lines[name] == top)})
        low = high
    return result
