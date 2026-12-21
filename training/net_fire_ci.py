"""Paired scenario-bootstrap 95% confidence interval for defense-fire gains."""

from __future__ import annotations

from collections.abc import Sequence
import math
import numbers
import random

DEFAULT_SEED = 680321
DEFAULT_REPEATS = 2000
LOW_QUANTILE = 0.025
HIGH_QUANTILE = 0.975


def _exact_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int")
    return value


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds finite float range") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite")
    return 0.0 if num == 0.0 else num


def _mean(values: Sequence[float]) -> float:
    n = len(values)
    try:
        avg = math.fsum(values) / n
    except OverflowError:
        avg = math.fsum(v / n for v in values)
    return 0.0 if avg == 0.0 else avg


def _quantile(sorted_values: Sequence[float], p: float) -> float:
    pos = (len(sorted_values) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    a = sorted_values[lo]
    if lo == hi:
        return 0.0 if a == 0.0 else a
    b = sorted_values[hi]
    if a == b:
        return 0.0 if a == 0.0 else a
    frac = pos - lo
    diff = b - a
    val = a + frac * diff if math.isfinite(diff) else (1.0 - frac) * a + frac * b
    return 0.0 if val == 0.0 else val


def interval(
    gains: Sequence[numbers.Real],
    *,
    seed: int = DEFAULT_SEED,
    repeats: int = DEFAULT_REPEATS,
) -> dict[str, int | float]:
    """Compute a paired bootstrap 95% confidence interval over scenario gains."""
    if not isinstance(gains, Sequence) or isinstance(
        gains, (str, bytes, bytearray, memoryview)
    ):
        raise TypeError("gains must be a 1D sequence")
    rng_seed = _exact_int(seed, "seed")
    reps = _exact_int(repeats, "repeats")
    if reps <= 0:
        raise ValueError("repeats must be positive")
    n = len(gains)
    if n == 0:
        raise ValueError("gains must be non-empty")

    clean = [_finite_real(gains[i], f"gains[{i}]") for i in range(n)]
    randrange = random.Random(rng_seed).randrange
    boot = [
        _mean([clean[randrange(n)] for _ in range(n)])
        for _ in range(reps)
    ]
    boot.sort()

    return {
        "n": n,
        "mean": _mean(clean),
        "low": _quantile(boot, LOW_QUANTILE),
        "high": _quantile(boot, HIGH_QUANTILE),
        "repeats": reps,
        "seed": rng_seed,
    }
