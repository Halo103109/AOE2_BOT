"""Paired, layout-weighted comparison of candidate and baseline end-of-game metrics.

Descriptive statistics only: reports means, the candidate - baseline delta, a
paired group-bootstrap 95% interval and per-group sign counts for every metric.
It never decides a winner, applies thresholds or certifies real-game strength;
pre-registered gates live in ``training.apprentice.weakness``.
"""
from __future__ import annotations

from math import fsum, isfinite
from operator import itemgetter
from random import Random


def _percentile(ordered: list[float], q: float) -> float:
    """Linearly interpolated percentile of an ascending list (q in [0, 1])."""
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _int(value, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _row(raw, name: str, fields: frozenset[str] | None) -> dict[str, float]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{name} must be a non-empty dict of metrics")
    out = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{name} has a metric name that is not a non-empty string")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name}[{key!r}] must be a number, not {type(value).__name__}")
        try:
            num = float(value)
        except OverflowError:
            num = float("inf")
        if not isfinite(num):
            raise ValueError(f"{name}[{key!r}] must be finite")
        out[key] = num
    if fields is not None and frozenset(out) != fields:
        raise ValueError(f"{name} metric names differ from candidate[0]: {sorted(out)} vs {sorted(fields)}")
    return out


def compare(groups, candidate, baseline, *, seed: int = 17, draws: int = 2000) -> dict:
    """Compare candidate against baseline on paired rows, weighting layouts equally.

    Args:
        groups: list/tuple with one non-empty string group (layout) id per row.
            Ids may repeat; every row of a group (mirrors, seeds and other
            variants of one layout) is averaged into a single group value and
            resampled together.
        candidate, baseline: list/tuple aligned one-to-one with ``groups``.
            Each item is a non-empty ``dict[str, finite int|float]`` of static
            end-of-game metrics (negative values allowed, ``bool`` rejected);
            every row on both sides must carry exactly the same metric names.
        seed: integer seed of a private ``random.Random``; the global random
            state is neither read nor advanced.
        draws: number of bootstrap resamples (>= 1).

    Returns:
        ``{"groups": n_groups, "rows": n_rows, "seed": seed, "draws": draws,
        "metrics": {name: {"candidate", "baseline", "delta", "lo", "hi",
        "positive", "negative", "tied"}}}``. For each group the per-row values
        and per-row ``candidate - baseline`` differences are averaged first;
        ``candidate``/``baseline``/``delta`` are then plain means over groups.
        ``lo``/``hi`` are the 2.5%/97.5% percentiles (linear interpolation) of
        the mean group delta over ``draws`` resamples of ``n_groups`` groups
        with replacement; every metric uses the same resamples. ``positive``,
        ``negative`` and ``tied`` count groups whose mean delta is > 0, < 0 or
        exactly 0. Direction is always candidate - baseline: whether larger is
        better is left to the researcher.

    Results are reproducible for a given seed and do not depend on row order
    (groups are processed in sorted id order and group means use exact
    ``math.fsum``).

    Raises:
        ValueError: on malformed input, or fewer than 2 distinct groups (a
        group bootstrap cannot estimate spread from a single layout).
    """
    seed = _int(seed, "seed")
    draws = _int(draws, "draws", minimum=1)
    for name, seq in (("groups", groups), ("candidate", candidate), ("baseline", baseline)):
        if not isinstance(seq, (list, tuple)):
            raise ValueError(f"{name} must be a list or tuple")
    rows = len(groups)
    if rows == 0:
        raise ValueError("groups must not be empty")
    if len(candidate) != rows or len(baseline) != rows:
        raise ValueError(
            f"groups, candidate and baseline must have equal length: "
            f"{rows}, {len(candidate)}, {len(baseline)}"
        )

    first = _row(candidate[0], "candidate[0]", None)
    fields = frozenset(first)
    by_group: dict[str, list[tuple[dict, dict]]] = {}
    for i, gid in enumerate(groups):
        if not isinstance(gid, str) or not gid.strip():
            raise ValueError(f"groups[{i}] must be a non-empty string")
        c_row = first if i == 0 else _row(candidate[i], f"candidate[{i}]", fields)
        b_row = _row(baseline[i], f"baseline[{i}]", fields)
        by_group.setdefault(gid, []).append((c_row, b_row))

    n = len(by_group)
    if n < 2:
        raise ValueError(
            f"need at least 2 distinct groups for a group bootstrap interval, got {n}"
        )

    names = sorted(fields)
    ordered = [by_group[g] for g in sorted(by_group)]
    per_metric = {}
    for m in names:
        c_means, b_means, d_means = [], [], []
        for pairs in ordered:
            k = len(pairs)
            c_means.append(fsum(c[m] for c, _ in pairs) / k)
            b_means.append(fsum(b[m] for _, b in pairs) / k)
            d_means.append(fsum(c[m] - b[m] for c, b in pairs) / k)
        per_metric[m] = (c_means, b_means, d_means)

    rng = Random(seed)
    boots: dict[str, list[float]] = {m: [] for m in names}
    population = range(n)
    for _ in range(draws):
        pick = itemgetter(*rng.choices(population, k=n))
        for m in names:
            boots[m].append(fsum(pick(per_metric[m][2])) / n)

    metrics = {}
    for m in names:
        c_means, b_means, d_means = per_metric[m]
        boot = sorted(boots[m])
        positive = sum(d > 0 for d in d_means)
        negative = sum(d < 0 for d in d_means)
        metrics[m] = dict(
            candidate=fsum(c_means) / n,
            baseline=fsum(b_means) / n,
            delta=fsum(d_means) / n,
            lo=_percentile(boot, 0.025),
            hi=_percentile(boot, 0.975),
            positive=positive,
            negative=negative,
            tied=n - positive - negative,
        )
    return dict(groups=n, rows=rows, seed=seed, draws=draws, metrics=metrics)
