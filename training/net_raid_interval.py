"""Paired whole-context bootstrap 95% intervals for raid value, workers, and survival."""

from __future__ import annotations

from collections.abc import Sequence
import math
import numbers
import random

DEFAULT_SEED = 69023
DEFAULT_DRAWS = 2000
LOW_QUANTILE = 0.025
HIGH_QUANTILE = 0.975
METRICS = ("value", "workers", "survival")


def _is_seq(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray, memoryview)
    )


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
    lo, hi = math.floor(pos), math.ceil(pos)
    a, b = sorted_values[lo], sorted_values[hi]
    if lo == hi or a == b:
        return 0.0 if a == 0.0 else a
    frac = pos - lo
    diff = b - a
    val = a + frac * diff if math.isfinite(diff) else (1.0 - frac) * a + frac * b
    return 0.0 if val == 0.0 else val


def paired(
    rows: Sequence[Sequence[numbers.Real]],
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, int | dict[str, float]]:
    """Resample whole context (value, workers, survival) triples with shared indices."""
    if not _is_seq(rows):
        raise TypeError("rows must be a sequence of 3-item sequences")
    rng_seed = _exact_int(seed, "seed")
    n_draws = _exact_int(draws, "draws")
    if n_draws <= 0:
        raise ValueError("draws must be positive")
    n = len(rows)
    if n == 0:
        raise ValueError("rows must be non-empty")

    vals, wrks, srvs = [], [], []
    for idx, row in enumerate(rows):
        if not _is_seq(row):
            raise TypeError(f"rows[{idx}] must be a 3-item sequence")
        if len(row) != 3:
            raise ValueError(f"rows[{idx}] must have 3 items, got {len(row)}")
        vals.append(_finite_real(row[0], f"rows[{idx}][0]"))
        wrks.append(_finite_real(row[1], f"rows[{idx}][1]"))
        srvs.append(_finite_real(row[2], f"rows[{idx}][2]"))

    randrange = random.Random(rng_seed).randrange
    boots: tuple[list[float], list[float], list[float]] = ([], [], [])
    for _ in range(n_draws):
        picked = [randrange(n) for _ in range(n)]
        boots[0].append(_mean([vals[i] for i in picked]))
        boots[1].append(_mean([wrks[i] for i in picked]))
        boots[2].append(_mean([srvs[i] for i in picked]))

    out: dict[str, int | dict[str, float]] = {"contexts": n}
    for name, raw, boot in zip(METRICS, (vals, wrks, srvs), boots):
        boot.sort()
        out[name] = {
            "mean": _mean(raw),
            "low": _quantile(boot, LOW_QUANTILE),
            "high": _quantile(boot, HIGH_QUANTILE),
        }
    return out
