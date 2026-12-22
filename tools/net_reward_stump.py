"""Offline one-threshold baseline that picks an action from observed state.

fit(rows) compares every constant action with every split "x[index] < cut" (left)
versus the rest (right), on training rows only and with equal row weights.
choose(model, x) applies the result to one state and never sees any reward.  It is
a reference point for learned policies and says nothing about match outcomes.
"""

from __future__ import annotations

import math

TRAIN_SPLIT = "train"
MODEL_KEYS = {"dims", "actions", "index", "cut", "left", "right"}


def _numbers(values: object, label: str) -> list[int | float]:
    if type(values) is not list or not values:
        raise ValueError(f"{label} must be a non-empty list of numbers")
    for value in values:
        if not _finite(value):
            raise ValueError(f"{label} must hold finite ints or floats")
    return values


def _finite(value: object) -> bool:
    """Accept real numbers within float range; bool is not a number here."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # int beyond the float range
        return False


def _row(row: object, at: int) -> tuple[list[int | float], list[int | float]]:
    label = f"rows[{at}]"
    if type(row) is not dict or any(key not in row for key in ("split", "x", "values")):
        raise ValueError(f"{label} must be a dict with split, x and values")
    if type(row["split"]) is not str or row["split"] != TRAIN_SPLIT:
        raise ValueError(f"{label}.split must be {TRAIN_SPLIT!r}")
    x, values = _numbers(row["x"], f"{label}.x"), _numbers(row["values"], f"{label}.values")
    if len(values) < 2:
        raise ValueError(f"{label}.values must cover at least 2 actions")
    return x, values


def _exact(table: list[list[int | float]]) -> list[list[int]]:
    """Scale all rewards by one common denominator so sums and ties are exact."""
    ratios = [[value.as_integer_ratio() for value in values] for values in table]
    scale = math.lcm(*{bottom for values in ratios for _, bottom in values})
    return [[top * (scale // bottom) for top, bottom in values] for values in ratios]


def fit(rows: object) -> dict[str, int | float | None]:
    """Return the best model; ties prefer constants, then lower (index, cut, action)."""
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    clean = [_row(row, at) for at, row in enumerate(rows)]
    dims, actions = len(clean[0][0]), len(clean[0][1])
    if any(len(x) != dims or len(values) != actions for x, values in clean):
        raise ValueError("all rows must share the same x and values lengths")

    states = [x for x, _ in clean]
    rewards = _exact([values for _, values in clean])
    total = [sum(column) for column in zip(*rewards)]
    best = max(total)
    index = cut = None
    left = right = total.index(best)
    for j in range(dims):
        order = sorted(range(len(states)), key=lambda at: states[at][j])
        below = [0] * actions  # reward sums of the rows with x[j] < value
        previous = states[order[0]][j]
        for at in order:
            value = states[at][j]
            if value != previous:
                above = [whole - part for whole, part in zip(total, below)]
                low, high = max(below), max(above)
                if low + high > best:  # strict: the earlier candidate keeps a tie
                    best, index, cut = low + high, j, value
                    left, right = below.index(low), above.index(high)
                previous = value
            below = [part + reward for part, reward in zip(below, rewards[at])]
    if type(cut) is float and cut.is_integer():
        cut = int(cut)  # 1, 1.0 (and 0, -0.0) serialize alike whichever row came first
    return {"dims": dims, "actions": actions, "index": index, "cut": cut,
            "left": left, "right": right}


def choose(model: object, x: object) -> int:
    """Return the action index the model picks in state x."""
    if type(model) is not dict or set(model) != MODEL_KEYS:
        raise ValueError(f"model must hold exactly {', '.join(sorted(MODEL_KEYS))}")
    dims, actions, index, cut = (model[key] for key in ("dims", "actions", "index", "cut"))
    left, right = model["left"], model["right"]
    if type(dims) is not int or dims < 1 or type(actions) is not int or actions < 2:
        raise ValueError("model needs dims >= 1 and actions >= 2")
    if any(type(action) is not int or not 0 <= action < actions for action in (left, right)):
        raise ValueError("model left and right must be action indices")
    if index is None or cut is None:
        if index is not None or cut is not None or left != right:
            raise ValueError("a constant model needs index and cut None and left == right")
    elif type(index) is not int or not 0 <= index < dims or not _finite(cut):
        raise ValueError("a split model needs a valid index and a finite cut")
    if len(_numbers(x, "x")) != dims:
        raise ValueError(f"x must have {dims} values")
    return left if index is None or x[index] < cut else right
