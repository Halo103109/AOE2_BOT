"""Offline one-threshold baseline for single-step order-change gain.

fit(rows) picks one rule "x[index] >= cut" or "x[index] < cut" on the training
partition only; take(rule, x) applies it to held-out states.  A rule's value is
the within-group mean of take * gain, averaged with equal weight per group.  It
measures one changed order offline and says nothing about match outcomes.
"""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction

FEATURES, LEVELS = 12, 16


def _x(x: object) -> list[int]:
    if type(x) is not list or len(x) != FEATURES:
        raise ValueError(f"x must be a list of {FEATURES} integers")
    if any(type(v) is not int or not 0 <= v < LEVELS for v in x):
        raise ValueError(f"x values must be integers in 0..{LEVELS - 1}")
    return x


def _row(row: object) -> tuple[list[int], str, int | float]:
    if not isinstance(row, dict) or any(key not in row for key in ("x", "group", "gain")):
        raise ValueError("row must be a mapping with x, group and gain")
    x, group, gain = _x(row["x"]), row["group"], row["gain"]
    if type(group) is not str or not group:
        raise ValueError("group must be a non-empty string")
    if type(gain) is not int and (type(gain) is not float or not math.isfinite(gain)):
        raise ValueError("gain must be a finite int or float")
    return x, group, gain


def fit(rows: object) -> dict[str, int | bool]:
    """Return the best rule; exact ties prefer fewer changes, then (index, cut, ge)."""
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("rows must be a non-empty list")
    clean = [_row(row) for row in rows]
    sizes = Counter(group for _, group, _ in clean)
    shares = [Fraction(gain) / sizes[group] for _, group, gain in clean]
    # One common denominator turns every share into an integer: sums stay exact, so ties
    # and row order are too.  The constant 1 / group-count factor cannot change the argmax.
    scale = math.lcm(*(share.denominator for share in shares))
    weights = [share.numerator * (scale // share.denominator) for share in shares]
    total, best = sum(weights), None
    for index in range(FEATURES):
        value, count = [0] * (LEVELS + 1), [0] * (LEVELS + 1)
        for (x, _, _), weight in zip(clean, weights):
            value[x[index]] += weight
            count[x[index]] += 1
        below, changed = 0, 0  # value and number of rows with x[index] < cut
        for cut in range(LEVELS + 1):
            for key in ((-below, changed, index, cut, False),
                        (below - total, len(clean) - changed, index, cut, True)):
                if best is None or key < best:
                    best = key
            below += value[cut]
            changed += count[cut]
    return {"index": best[2], "cut": best[3], "ge": best[4]}


def take(rule: object, x: object) -> bool:
    """Return whether the rule changes the order in state x."""
    if not isinstance(rule, dict) or set(rule) != {"index", "cut", "ge"}:
        raise ValueError("rule must hold exactly index, cut and ge")
    index, cut, ge = rule["index"], rule["cut"], rule["ge"]
    if type(index) is not int or not 0 <= index < FEATURES:
        raise ValueError(f"index must be an integer in 0..{FEATURES - 1}")
    if type(cut) is not int or not 0 <= cut <= LEVELS or type(ge) is not bool:
        raise ValueError(f"cut must be an integer in 0..{LEVELS} and ge a bool")
    return (_x(x)[index] >= cut) is ge
