"""Cluster-bootstrap confidence interval for paired holdout gains (see docs/net-choice.md)."""

from __future__ import annotations

from collections.abc import Sequence
import math
import numbers
import random

DEFAULT_GROUP_SIZE = 32
DEFAULT_REPEATS = 2000
DEFAULT_SEED = 670041
LOW_QUANTILE = 0.025
HIGH_QUANTILE = 0.975


def _sequence(value: object, name: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray, memoryview)
    ):
        raise TypeError(f"{name} must be an ordered sequence")
    return value


def _exact_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int")
    return value


def _positive_int(value: object, name: str) -> int:
    num = _exact_int(value, name)
    if num <= 0:
        raise ValueError(f"{name} must be positive")
    return num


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
    if math.isfinite(diff):
        val = a + frac * diff
    else:
        val = (1.0 - frac) * a + frac * b
    return 0.0 if val == 0.0 else val


def interval(
    gains: Sequence[numbers.Real],
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    repeats: int = DEFAULT_REPEATS,
    seed: int = DEFAULT_SEED,
) -> dict[str, int | float]:
    """Compute a cluster-bootstrap 95% interval over contiguous equal-sized roster groups."""
    seq = _sequence(gains, "gains")
    size = _positive_int(group_size, "group_size")
    reps = _positive_int(repeats, "repeats")
    rng_seed = _exact_int(seed, "seed")

    n = len(seq)
    if n == 0:
        raise ValueError("gains must be non-empty")
    if n % size != 0:
        raise ValueError(
            f"gains length ({n}) must be an exact multiple of group_size ({size})"
        )

    clean = [_finite_real(seq[i], f"gains[{i}]") for i in range(n)]
    n_groups = n // size
    group_means = [_mean(clean[i : i + size]) for i in range(0, n, size)]

    rng = random.Random(rng_seed)
    randrange = rng.randrange
    boot = [
        _mean([group_means[randrange(n_groups)] for _ in range(n_groups)])
        for _ in range(reps)
    ]
    boot.sort()

    return {
        "groups": n_groups,
        "group_size": size,
        "mean": _mean(clean),
        "low": _quantile(boot, LOW_QUANTILE),
        "high": _quantile(boot, HIGH_QUANTILE),
        "repeats": reps,
        "seed": rng_seed,
    }
