"""Descriptive pairwise reward-preference audit for 25-minute economy PPO rollouts.

Pure Python 3.11+ stdlib helper, in-memory only. Groups complete 1500 s rows by
``(arm, seed, slot)`` and compares all six unordered pairs per 4-sample block
using the mean of ``tools.net_eco_reward.score`` at 1200.0 s and 1500.0 s.
Pairs within a group are dependent; counts are descriptive statistics only.
"""
from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
import math

from tools.net_eco_reward import score

_FIELDS = ("arm", "seed", "slot", "sample", "start", "seconds", "checkpoints")


def summarize(rows: object) -> dict[str, object]:
    """Summarize pairwise reward vs. outcome inversions across 4-sample rollout groups."""
    if isinstance(rows, (str, bytes, Mapping)):
        raise ValueError("rows must be a non-empty sequence of row mappings")
    try:
        items = list(rows)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("rows must be a non-empty sequence of row mappings") from exc
    if not items:
        raise ValueError("rows must be non-empty")

    grouped: dict[tuple[str, int, int], list[tuple[int, str, float, float, float, float]]] = {}
    for idx, row in enumerate(items):
        if not isinstance(row, Mapping) or any(k not in row for k in _FIELDS):
            raise ValueError(f"rows[{idx}] missing required rollout fields")
        arm, seed, slot = row["arm"], row["seed"], row["slot"]
        sample, start, sec, cp = row["sample"], row["start"], row["seconds"], row["checkpoints"]
        if type(arm) is not str or not arm.strip() or type(start) is not str or not start.strip():
            raise ValueError(f"rows[{idx}] arm and start must be non-empty strings")
        if type(seed) is not int or type(slot) is not int or slot < 1 or type(sample) is not int:
            raise ValueError(f"rows[{idx}] invalid seed, slot, or sample")
        if type(sec) not in (int, float) or sec != 1500:
            raise ValueError(f"rows[{idx}] must be a complete 1500 s rollout")
        if not isinstance(cp, Mapping) or "1200.0" not in cp or "1500.0" not in cp:
            raise ValueError(f"rows[{idx}] missing 1200.0 or 1500.0 checkpoint")
        m20, m25 = cp["1200.0"], cp["1500.0"]
        reward = score(m20) / 2.0 + score(m25) / 2.0
        grouped.setdefault((arm, seed, slot), []).append(
            (sample, start, reward, float(m20["military"]), float(m25["delivered"]), float(m25["villagers"]))
        )

    ties = strict = less_del = no_army = fewer_troops = fewer_workers = dominated = 0
    worst: dict[str, object] | None = None
    best_drop = best_rdiff = -1.0
    for key in sorted(grouped):
        group = sorted(grouped[key], key=lambda entry: entry[0])
        if len(group) != 4 or len({e[0] for e in group}) != 4 or len({e[1] for e in group}) != 1:
            raise ValueError(f"group {key} must have 4 distinct samples sharing one start")
        arm, seed, slot = key
        for a, b in combinations(group, 2):
            if math.isclose(a[2], b[2], rel_tol=1e-12, abs_tol=1e-12):
                ties += 1
                continue
            strict += 1
            hi, lo = (a, b) if a[2] > b[2] else (b, a)
            hi_s, _, hi_r, hi_mil, hi_del, hi_vil = hi
            lo_s, _, lo_r, lo_mil, lo_del, lo_vil = lo
            if hi_del < lo_del:
                less_del += 1
                drop, rdiff = lo_del - hi_del, hi_r - lo_r
                if not math.isfinite(rdiff):
                    raise ValueError("reward difference exceeds finite float range")
                if drop > best_drop or (drop == best_drop and rdiff > best_rdiff):
                    best_drop, best_rdiff = drop, rdiff
                    worst = {"arm": arm, "seed": seed, "slot": slot, "better_sample": hi_s,
                             "worse_sample": lo_s, "reward_diff": rdiff, "delivered_diff": hi_del - lo_del}
            no_army += int(hi_mil == 0.0 and lo_mil > 0.0)
            fewer_troops += int(hi_mil < lo_mil)
            fewer_workers += int(hi_vil < lo_vil)
            dominated += int(hi_del <= lo_del and hi_vil <= lo_vil and hi_mil <= lo_mil
                             and (hi_del < lo_del or hi_vil < lo_vil or hi_mil < lo_mil))
    return {"groups": len(grouped), "pairs": 6 * len(grouped), "ties": ties, "strict": strict,
            "better_less_delivered": less_del, "better_no_army": no_army,
            "better_fewer_troops": fewer_troops, "better_fewer_workers": fewer_workers,
            "better_dominated": dominated, "worst_delivered_drop": worst}
