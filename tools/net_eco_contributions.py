"""Within-group variance decomposition for 20m/25m economic reward reviews.

Decomposes equal-weight 20m/25m within-group score variation across matched
4-sample trajectories using ``tools.net_eco_reward.components``. Descriptive
only: explains score variance, never infers causality or network gradients.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
import math

from tools.net_eco_reward import FIELDS, components

REPEATS, HORIZONS = 4, ("1200.0", "1500.0")
_REQUIRED = ("arm", "seed", "slot", "sample", "start", "checkpoints")


def _extract(row: object) -> tuple[tuple[str, int, int], Hashable, str, Mapping[str, object]]:
    if not isinstance(row, Mapping) or any(k not in row for k in _REQUIRED):
        raise ValueError("row must be a mapping with arm, seed, slot, sample, start, checkpoints")
    arm, seed, slot, sample, start, cps = (row[k] for k in _REQUIRED)
    if type(arm) is not str or not arm.strip() or type(start) is not str or not start.strip():
        raise ValueError("arm and start must be non-empty strings")
    if type(seed) is not int or type(slot) is not int or slot < 1:
        raise ValueError("seed must be an int and slot a positive int")
    if sample is None or type(sample) is bool or not isinstance(sample, Hashable):
        raise ValueError("sample must be a hashable non-None value")
    if not isinstance(cps, Mapping) or any(h not in cps for h in HORIZONS):
        raise ValueError("checkpoints must include both '1200.0' and '1500.0'")
    if "seconds" in row:
        sec = row["seconds"]
        if type(sec) not in (int, float) or (type(sec) is float and not math.isfinite(sec)) or sec < 1500:
            raise ValueError("seconds must be finite and at least 1500")
    return (arm, seed, slot), sample, start, cps


def decompose(rows: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Decompose 20m/25m within-group score variation across 4-sample groups."""
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise ValueError("rows must be an iterable of trajectory mappings")
    grouped: dict[tuple[str, int, int], list[tuple[Hashable, str, Mapping[str, object]]]] = {}
    for row in rows:
        key, sample, start, cps = _extract(row)
        grouped.setdefault(key, []).append((sample, start, cps))

    ss_terms: list[float] = []
    cov_terms: dict[str, list[float]] = {k: [] for k in FIELDS}
    for group in grouped.values():
        if len(group) != REPEATS or len({s for s, _, _ in group}) != REPEATS or len({st for _, st, _ in group}) != 1:
            raise ValueError("each (arm, seed, slot) group requires 4 distinct samples with the same start")
        avgs = [{k: p20[k] / 2.0 + p25[k] / 2.0 for k in FIELDS}
                for _, _, cps in group for p20, p25 in ((components(cps["1200.0"]), components(cps["1500.0"])),)]
        means = {k: math.fsum(a[k] for a in avgs) / REPEATS for k in FIELDS}
        for avg in avgs:
            c = {k: avg[k] - means[k] for k in FIELDS}
            s = math.fsum(c.values())
            ss_terms.append(s * s)
            for k in FIELDS:
                cov_terms[k].append(c[k] * s)

    within_ss = math.fsum(ss_terms)
    if not math.isfinite(within_ss):
        raise ValueError("within_ss exceeds finite float range")
    within_ss = 0.0 if within_ss == 0.0 else within_ss
    shares = None if within_ss == 0.0 else {
        k: (0.0 if (v := math.fsum(cov_terms[k]) / within_ss) == 0.0 else v) for k in FIELDS
    }
    if shares is not None and not all(math.isfinite(v) for v in shares.values()):
        raise ValueError("component share exceeds finite float range")
    return {"groups": len(grouped), "within_ss": within_ss, "shares": shares}
