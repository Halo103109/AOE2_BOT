"""Paired seed-cluster bootstrap intervals for economy training evaluations.

Pure Python 3.11+ standard-library helper, in-memory only. Pairs ``baseline``
and ``treatment`` rows on ``(seed, slot)``, averages all slots within each
seed, weights seeds equally, and resamples whole seeds with replacement for
two-sided 95% percentile intervals shared across all metrics.
"""

from __future__ import annotations

import math
import random


def _text(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _finite(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite int or float")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return 0.0 if number == 0.0 else number


def _mean(values: list[float], label: str) -> float:
    try:
        return _finite(math.fsum(values) / len(values), label)
    except OverflowError:
        raise ValueError(f"{label} exceeds finite float range") from None


def _quantile(ordered: list[float], p: float) -> float:
    pos = (len(ordered) - 1) * p
    low = math.floor(pos)
    high = min(low + 1, len(ordered) - 1)
    return _finite(ordered[low] + (ordered[high] - ordered[low]) * (pos - low), "bound")


def summarize(
    rows: list[dict[str, object]],
    *,
    baseline: str = "B",
    treatment: str = "D",
    draws: int = 2000,
    seed: int = 80,
) -> dict[str, object]:
    """Summarize paired baseline/treatment metrics with whole-seed bootstrap 95% CIs."""
    baseline, treatment = _text(baseline, "baseline"), _text(treatment, "treatment")
    if baseline == treatment:
        raise ValueError("baseline and treatment must differ")
    if type(draws) is not int or draws < 1:
        raise ValueError("draws must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")

    arms: dict[str, dict[tuple[int, int], dict[str, float]]] = {baseline: {}, treatment: {}}
    names: list[str] = []
    for idx, row in enumerate(rows):
        label = f"rows[{idx}]"
        if type(row) is not dict:
            raise ValueError(f"{label} must be a dict")
        arm = _text(row.get("arm"), f"{label}.arm")
        if arm not in arms:
            continue
        row_seed, slot, raw_metrics = row.get("seed"), row.get("slot"), row.get("metrics")
        if type(row_seed) is not int:
            raise ValueError(f"{label}.seed must be an int")
        if type(slot) is not int or slot < 1:
            raise ValueError(f"{label}.slot must be a positive int")
        if type(raw_metrics) is not dict or not raw_metrics:
            raise ValueError(f"{label}.metrics must be a non-empty dict")
        metrics = {
            _text(k, f"{label}.metrics key"): _finite(v, f"{label}.metrics[{k!r}]")
            for k, v in raw_metrics.items()
        }
        if not names:
            names = sorted(metrics)
        elif metrics.keys() != set(names):
            raise ValueError(f"{label}.metrics keys must match across rows")
        key = (row_seed, slot)
        if key in arms[arm]:
            raise ValueError(f"duplicate ({row_seed}, {slot}) for arm {arm!r}")
        arms[arm][key] = metrics

    base_rows, treat_rows = arms[baseline], arms[treatment]
    if not base_rows and not treat_rows:
        raise ValueError(f"no rows found for arms {baseline!r} and {treatment!r}")
    if base_rows.keys() != treat_rows.keys():
        raise ValueError("baseline and treatment must have matching (seed, slot) pairs")

    by_seed: dict[int, list[int]] = {}
    for row_seed, slot in sorted(base_rows):
        by_seed.setdefault(row_seed, []).append(slot)
    seeds = list(by_seed)
    if len(seeds) < 2:
        raise ValueError("at least 2 distinct seeds are required")

    ctrl_by_seed = {name: [] for name in names}
    mean_by_seed = {name: [] for name in names}
    delta_by_seed = {name: [] for name in names}
    for row_seed in seeds:
        slots = by_seed[row_seed]
        for name in names:
            ctrls = [base_rows[(row_seed, slot)][name] for slot in slots]
            trts = [treat_rows[(row_seed, slot)][name] for slot in slots]
            diffs = [_finite(t - c, f"delta[{name!r}]") for c, t in zip(ctrls, trts)]
            ctrl_by_seed[name].append(_mean(ctrls, f"control[{name!r}]"))
            mean_by_seed[name].append(_mean(trts, f"mean[{name!r}]"))
            delta_by_seed[name].append(_mean(diffs, f"delta[{name!r}]"))

    n_seeds = len(seeds)
    rng = random.Random(seed)
    boot: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(draws):
        picked = rng.choices(range(n_seeds), k=n_seeds)
        for name in names:
            series = delta_by_seed[name]
            boot[name].append(_mean([series[i] for i in picked], f"boot[{name!r}]"))

    return {
        "n_seeds": n_seeds,
        "n_pairs": len(base_rows),
        "baseline": baseline,
        "treatment": treatment,
        "metrics": {
            name: {
                "control": _mean(ctrl_by_seed[name], f"control[{name!r}]"),
                "mean": _mean(mean_by_seed[name], f"mean[{name!r}]"),
                "delta": _mean(delta_by_seed[name], f"delta[{name!r}]"),
                "lo": _quantile(samples, 0.025),
                "hi": _quantile(samples, 0.975),
            }
            for name in names
            for samples in (sorted(boot[name]),)
        },
    }
