"""Scalar standard-library reference to cross-check vectorised two-step credit targets."""

import math

WEIGHT = 0.25
MIN_SPREAD = 0.25 * math.tanh(25 / 300)


def _numbers(row: object, size: int, label: str) -> list[float]:
    if type(row) is not list or len(row) != size:
        raise ValueError(f"{label} must be a list of length {size}")
    if any(type(value) not in (int, float) for value in row):
        raise ValueError(f"{label} must contain only int or float")
    try:
        return [_finite(float(value), label) for value in row]
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc


def _mask(row: object, size: int, label: str) -> list[bool]:
    if type(row) is not list or len(row) != size:
        raise ValueError(f"{label} must be a list of length {size}")
    if any(type(value) is not bool for value in row) or not any(row):
        raise ValueError(f"{label} must be bools with at least one True")
    return row


def _finite(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def build(
    r0: list[float],
    later: list[list[float]],
    prediction: list[list[float]],
    legal: list[bool],
    mobile: list[list[bool]],
) -> dict[str, list[int] | list[float]]:
    """Build targets for n first actions with k follow-ups each (n, k >= 2).

    The follow-up is the ``mobile`` action with the highest ``prediction``
    (lowest index on ties); ``later`` never influences that choice. Illegal
    first actions still get ``actions``, ``bootstrap`` and ``observed``, but are
    left out of the mean, max and min and have ``relative`` 0.
    """
    if type(r0) is not list or len(r0) < 2:
        raise ValueError("r0 must be a list of length >= 2")
    n = len(r0)
    first = _numbers(r0, n, "r0")
    legal = _mask(legal, n, "legal")
    for name, table in (("later", later), ("prediction", prediction), ("mobile", mobile)):
        if type(table) is not list or len(table) != n:
            raise ValueError(f"{name} must be a list of {n} rows")
    if type(later[0]) is not list or len(later[0]) < 2:
        raise ValueError("later rows must be lists of length >= 2")
    k = len(later[0])

    actions, bootstrap, observed = [], [], []
    for i in range(n):
        actual = _numbers(later[i], k, f"later[{i}]")
        guess = _numbers(prediction[i], k, f"prediction[{i}]")
        allowed = _mask(mobile[i], k, f"mobile[{i}]")
        # max() keeps the first maximum, so ties go to the lowest index.
        pick = max((j for j in range(k) if allowed[j]), key=guess.__getitem__)
        actions.append(pick)
        bootstrap.append(_finite(first[i] + guess[pick], f"bootstrap[{i}]"))
        observed.append(_finite(first[i] + actual[pick], f"observed[{i}]"))

    scores = [value for value, ok in zip(observed, legal) if ok]
    try:
        mean = math.fsum(scores) / len(scores)
    except OverflowError as exc:
        raise ValueError("mean exceeds finite float range") from exc
    spread = max(MIN_SPREAD, _finite(max(scores) - min(scores), "spread"))
    relative = [
        _finite(WEIGHT * (value - mean) / spread, "relative") if ok else 0.0
        for value, ok in zip(observed, legal)
    ]
    return {"actions": actions, "bootstrap": bootstrap, "observed": observed, "relative": relative}
