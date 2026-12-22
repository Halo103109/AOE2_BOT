"""Descriptive paired economy gains grouped by simulated opponent strategy.

Stdlib-only helper for holdout/development review; never decides promotion,
drops incomplete episodes, or imputes missing checkpoints/metrics.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from tools.net_eco_pairs import summarize

_FIELDS = (("1500.0", "delivered", "delivered"), ("1500.0", "villagers", "villagers"),
           ("1500.0", "military", "military"), ("1200.0", "military", "military20"))


def _text(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _seq(value: object, label: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"{label} must be a non-empty sequence")
    return value


def _id(item: object, label: str) -> tuple[int, int, str]:
    if not isinstance(item, Mapping):
        raise ValueError(f"{label} must be a mapping")
    seed, slot, arm = item.get("seed"), item.get("slot"), _text(item.get("arm"), f"{label}.arm")
    if type(seed) is not int or type(slot) is not int or slot < 1:
        raise ValueError(f"{label} requires int seed and positive int slot")
    return seed, slot, arm


def _rival(job: Mapping[str, object], slot: int, label: str) -> tuple[tuple[int, ...], tuple[str, ...], str]:
    teams = tuple(_seq(job.get("teams"), f"{label}.teams"))
    strats = tuple(_text(s, f"{label}.strategies") for s in _seq(job.get("strategies"), f"{label}.strategies"))
    if len(teams) != len(strats) or slot > len(teams) or any(type(t) is not int for t in teams):
        raise ValueError(f"{label} invalid teams/strategies")
    rivals = sorted({s for t, s in zip(teams, strats) if t != teams[slot - 1]})
    if not rivals:
        raise ValueError(f"{label} has no opposing team")
    return teams, strats, "+".join(rivals)


def report(jobs: Sequence[Mapping[str, object]], rows: Sequence[Mapping[str, object]],
           *, treatment: str = "D", baseline: str = "C") -> dict[str, dict[str, object]]:
    """Summarize paired treatment-vs-baseline metrics grouped by opponent strategy."""
    treatment, baseline = _text(treatment, "treatment"), _text(baseline, "baseline")
    if treatment == baseline:
        raise ValueError("treatment and baseline must differ")
    jobs, rows = _seq(jobs, "jobs"), _seq(rows, "rows")
    if len(jobs) != len(rows):
        raise ValueError("jobs and rows must have equal length")
    by_arm: dict[str, dict[tuple[int, int], tuple[tuple[int, ...], tuple[str, ...], str, str, dict[str, object]]]] = {
        treatment: {}, baseline: {}}
    for idx, (job, row) in enumerate(zip(jobs, rows)):
        seed, slot, arm = _id(job, f"jobs[{idx}]")
        if _id(row, f"rows[{idx}]") != (seed, slot, arm):
            raise ValueError(f"jobs[{idx}] and rows[{idx}] seed/slot/arm mismatch")
        if arm not in by_arm:
            continue
        teams, strats, rival = _rival(job, slot, f"jobs[{idx}]")
        start, cps = _text(row.get("start"), f"rows[{idx}].start"), row.get("checkpoints")
        if not isinstance(cps, Mapping) or (seed, slot) in by_arm[arm]:
            raise ValueError(f"invalid checkpoints or duplicate ({seed}, {slot}) for {arm!r}")
        metrics: dict[str, object] = {}
        for h, src, dst in _FIELDS:
            cp = cps.get(h)
            if not isinstance(cp, Mapping) or src not in cp:
                raise ValueError(f"rows[{idx}] missing {h!r}.{src}")
            metrics[dst] = cp[src]
        by_arm[arm][(seed, slot)] = (teams, strats, rival, start, metrics)
    t_map, b_map = by_arm[treatment], by_arm[baseline]
    if not t_map or t_map.keys() != b_map.keys():
        raise ValueError("incomplete or missing paired rows")
    grouped: dict[str, list[dict[str, object]]] = {}
    for seed, slot in sorted(t_map):
        t_teams, t_strats, rival, t_start, t_m = t_map[(seed, slot)]
        b_teams, b_strats, _, b_start, b_m = b_map[(seed, slot)]
        if (t_teams, t_strats, t_start) != (b_teams, b_strats, b_start):
            raise ValueError(f"mismatched teams/strategies/start for ({seed}, {slot})")
        grouped.setdefault(rival, []).extend((
            {"seed": seed, "slot": slot, "arm": baseline, "metrics": b_m},
            {"seed": seed, "slot": slot, "arm": treatment, "metrics": t_m}))
    return {rival: summarize(grouped[rival], baseline=baseline, treatment=treatment) for rival in sorted(grouped)}
