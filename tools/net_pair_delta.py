"""Paired evaluation delta statistics with cluster bootstrap and zero-coverage guards.

Pure Python 3.11 standard library, in-memory only. Summarizes paired A/B match
records comparing a reference base policy against a candidate switch-on policy
on identical map-seed blocks, grouped by mode (``1v1`` / ``2v2``).

Statistical and reporting invariants:
- Every ``block`` must contain exactly one ``reference`` row and one
  ``candidate`` row sharing the same ``cluster`` and ``mode``; ``reference``
  rows must have ``changes == 0``.
- All paired blocks—including zero-opportunity (zero-coverage) and zero-change
  blocks—remain in the main analysis; no subset cherry-picking is performed.
- Two-sided 95% confidence intervals resample whole ``cluster`` groups with
  replacement (never treating mirrored seats or same-seed blocks as independent
  samples). Single-cluster groups omit confidence intervals (``None``).
- When no candidate order changes occurred (``candidate_changes == 0``), the
  summary marks ``no_intervention`` and sets ``attribution_allowed = False``:
  raw deltas are still reported for diagnostics, but attribution to the
  candidate model is forbidden.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import random

SCHEMA = "aoe2.net_pair_delta.v1"
DEFAULT_DRAWS = 2000
DEFAULT_SEED = 74023
CI_LEVEL = 0.95
CI_METHOD = "cluster_percentile_bootstrap"
DELTA_CONVENTION = "candidate - reference"
MAIN_ANALYSIS_SCOPE = "all_paired_blocks_including_zero_coverage"

VALID_ARMS: tuple[str, ...] = ("reference", "candidate")
VALID_MODES: tuple[str, ...] = ("1v1", "2v2")
VALID_OUTCOMES: tuple[float, ...] = (0.0, 0.5, 1.0)
REQUIRED_FIELDS: tuple[str, ...] = (
    "block",
    "arm",
    "cluster",
    "mode",
    "outcome",
    "utility",
    "opportunities",
    "changes",
)


@dataclass(frozen=True, slots=True)
class _Row:
    block: str
    arm: str
    cluster: str
    mode: str
    outcome: float
    utility_raw: int | float
    utility: float
    opportunities: int
    changes: int


@dataclass(frozen=True, slots=True)
class _Pair:
    block: str
    cluster: str
    mode: str
    ref_outcome: float
    cand_outcome: float
    outcome_delta: float
    ref_utility: float
    cand_utility: float
    utility_delta: float
    utility_cmp: int
    ref_opportunities: int
    cand_opportunities: int
    cand_changes: int


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _non_empty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _non_neg_int(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative int")
    return value


def _finite_real(value: object, label: str) -> tuple[int | float, float]:
    if type(value) is int:
        try:
            as_float = float(value)
        except OverflowError as exc:
            raise ValueError(f"{label} exceeds finite float range") from exc
        if not math.isfinite(as_float):
            raise ValueError(f"{label} must be finite")
        return value, _clean_zero(as_float)
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite")
        return value, _clean_zero(value)
    raise ValueError(f"{label} must be a finite real number")


def _outcome(value: object, label: str) -> float:
    _, as_float = _finite_real(value, label)
    if as_float not in VALID_OUTCOMES:
        raise ValueError(f"{label} must be one of 0, 0.5, 1, got {value!r}")
    return as_float


def _parse_row(raw: object, idx: int) -> _Row:
    label = f"rows[{idx}]"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a dict or mapping")
    missing = [field for field in REQUIRED_FIELDS if field not in raw]
    if missing:
        raise ValueError(f"{label} missing required fields: {', '.join(missing)}")

    block = _non_empty_str(raw["block"], f"{label}.block")
    arm = raw["arm"]
    if not isinstance(arm, str) or arm not in VALID_ARMS:
        raise ValueError(f"{label}.arm must be 'reference' or 'candidate', got {arm!r}")
    cluster = _non_empty_str(raw["cluster"], f"{label}.cluster")
    mode = raw["mode"]
    if not isinstance(mode, str) or mode not in VALID_MODES:
        raise ValueError(f"{label}.mode must be '1v1' or '2v2', got {mode!r}")

    outcome = _outcome(raw["outcome"], f"{label}.outcome")
    utility_raw, utility = _finite_real(raw["utility"], f"{label}.utility")
    opportunities = _non_neg_int(raw["opportunities"], f"{label}.opportunities")
    changes = _non_neg_int(raw["changes"], f"{label}.changes")

    if changes > opportunities:
        raise ValueError(
            f"{label}.changes ({changes}) cannot exceed opportunities ({opportunities})"
        )
    if arm == "reference" and changes != 0:
        raise ValueError(f"{label}: reference arm must have changes == 0, got {changes}")

    return _Row(
        block=block,
        arm=arm,
        cluster=cluster,
        mode=mode,
        outcome=outcome,
        utility_raw=utility_raw,
        utility=utility,
        opportunities=opportunities,
        changes=changes,
    )


def _pair_rows(rows: object) -> list[_Pair]:
    if (
        isinstance(rows, (str, bytes, bytearray, memoryview, Mapping, set, frozenset))
        or not isinstance(rows, Iterable)
    ):
        raise ValueError("rows must be a non-empty list or iterable of row dicts")

    by_block: dict[str, dict[str, _Row]] = {}
    count = 0
    for idx, raw in enumerate(rows):
        count += 1
        parsed = _parse_row(raw, idx)
        arms = by_block.setdefault(parsed.block, {})
        if parsed.arm in arms:
            raise ValueError(
                f"block {parsed.block!r} has duplicate arm {parsed.arm!r}"
            )
        arms[parsed.arm] = parsed

    if count == 0:
        raise ValueError("rows must not be empty")

    pairs: list[_Pair] = []
    for block in sorted(by_block):
        arms = by_block[block]
        if set(arms) != set(VALID_ARMS):
            missing_arms = sorted(set(VALID_ARMS) - set(arms))
            raise ValueError(
                f"block {block!r} is unpaired; missing arm(s): {', '.join(missing_arms)}"
            )
        ref = arms["reference"]
        cand = arms["candidate"]
        if ref.cluster != cand.cluster:
            raise ValueError(
                f"block {block!r} has mismatched clusters: "
                f"reference={ref.cluster!r}, candidate={cand.cluster!r}"
            )
        if ref.mode != cand.mode:
            raise ValueError(
                f"block {block!r} has mismatched modes: "
                f"reference={ref.mode!r}, candidate={cand.mode!r}"
            )

        outcome_delta = _clean_zero(cand.outcome - ref.outcome)
        try:
            raw_util_delta = cand.utility_raw - ref.utility_raw
            utility_delta = float(raw_util_delta)
        except OverflowError as exc:
            raise ValueError(
                f"block {block!r} utility delta exceeds finite float range"
            ) from exc
        if not math.isfinite(utility_delta):
            raise ValueError(f"block {block!r} utility delta is not finite")
        utility_delta = _clean_zero(utility_delta)

        if cand.utility_raw > ref.utility_raw:
            utility_cmp = 1
        elif cand.utility_raw < ref.utility_raw:
            utility_cmp = -1
        else:
            utility_cmp = 0

        pairs.append(
            _Pair(
                block=block,
                cluster=ref.cluster,
                mode=ref.mode,
                ref_outcome=ref.outcome,
                cand_outcome=cand.outcome,
                outcome_delta=outcome_delta,
                ref_utility=ref.utility,
                cand_utility=cand.utility,
                utility_delta=utility_delta,
                utility_cmp=utility_cmp,
                ref_opportunities=ref.opportunities,
                cand_opportunities=cand.opportunities,
                cand_changes=cand.changes,
            )
        )

    return pairs


def _mean(values: list[float]) -> float:
    n = len(values)
    try:
        avg = math.fsum(values) / n
    except OverflowError:
        avg = math.fsum(v / n for v in values)
    if not math.isfinite(avg):
        raise ValueError("mean exceeds finite float range")
    return _clean_zero(avg)


def _try_fsum(values: list[float]) -> float | None:
    try:
        total = math.fsum(values)
    except OverflowError:
        return None
    return _clean_zero(total) if math.isfinite(total) else None


def _percentile(ordered: list[float], q: float) -> float:
    n = len(ordered)
    if n == 1:
        return _clean_zero(ordered[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    val = ordered[lo] + (ordered[hi] - ordered[lo]) * frac
    return _clean_zero(val)


def _cluster_bootstrap_ci(
    sizes: list[int],
    outcome_sums: list[float],
    utility_sums: list[float | None],
    utility_means: list[float],
    *,
    draws: int,
    rng_seed: str,
) -> tuple[list[float], list[float]]:
    n_clusters = len(sizes)
    rng = random.Random(rng_seed)
    all_util_sums_ok = all(s is not None for s in utility_sums)

    outcome_boots: list[float] = []
    utility_boots: list[float] = []
    indices = range(n_clusters)

    for _ in range(draws):
        picked = rng.choices(indices, k=n_clusters)
        total_blocks = sum(sizes[i] for i in picked)

        out_val = math.fsum(outcome_sums[i] for i in picked) / total_blocks
        outcome_boots.append(_clean_zero(out_val))

        util_val: float | None = None
        if all_util_sums_ok:
            try:
                candidate_sum = math.fsum(
                    utility_sums[i] for i in picked  # type: ignore[misc]
                )
                util_val = candidate_sum / total_blocks
            except OverflowError:
                util_val = None
        if util_val is None or not math.isfinite(util_val):
            util_val = math.fsum(
                utility_means[i] * (sizes[i] / total_blocks) for i in picked
            )
        if not math.isfinite(util_val):
            raise ValueError("bootstrap utility mean exceeds finite float range")
        utility_boots.append(_clean_zero(util_val))

    outcome_boots.sort()
    utility_boots.sort()
    return (
        [_percentile(outcome_boots, 0.025), _percentile(outcome_boots, 0.975)],
        [_percentile(utility_boots, 0.025), _percentile(utility_boots, 0.975)],
    )


def _outcome_counts(values: list[float]) -> dict[str, int]:
    wins = sum(1 for v in values if v == 1.0)
    draws = sum(1 for v in values if v == 0.5)
    losses = sum(1 for v in values if v == 0.0)
    return {"win": wins, "draw": draws, "loss": losses}


def _build_note(no_intervention: bool, single_cluster: bool) -> str:
    if no_intervention and single_cluster:
        return (
            "No candidate order changes occurred (no_intervention) and only one "
            "cluster is present; raw point deltas across all paired blocks are "
            "reported for diagnostics only, without confidence intervals, and "
            "must not be attributed to the candidate model."
        )
    if no_intervention:
        return (
            "No candidate order changes occurred (no_intervention); raw deltas "
            "and cluster-bootstrap intervals across all paired blocks are "
            "reported for diagnostics only and must not be attributed to the "
            "candidate model."
        )
    if single_cluster:
        return (
            "Single cluster only; paired deltas are reported across all blocks "
            "(including zero-coverage blocks) without confidence intervals."
        )
    return (
        "All paired blocks (including zero-coverage blocks) are retained in "
        "the main analysis; 95% intervals reflect whole-cluster resampling."
    )


def _summarize_group(
    pairs: list[_Pair],
    *,
    mode_label: str,
    draws: int,
    rng_seed: str,
) -> dict[str, object]:
    blocks_sorted = sorted(pairs, key=lambda p: p.block)
    block_count = len(blocks_sorted)

    by_cluster: dict[str, list[_Pair]] = defaultdict(list)
    for pair in blocks_sorted:
        by_cluster[pair.cluster].append(pair)
    cluster_ids = sorted(by_cluster)
    cluster_count = len(cluster_ids)

    ref_outcomes = [p.ref_outcome for p in blocks_sorted]
    cand_outcomes = [p.cand_outcome for p in blocks_sorted]
    outcome_deltas = [p.outcome_delta for p in blocks_sorted]

    ref_utilities = [p.ref_utility for p in blocks_sorted]
    cand_utilities = [p.cand_utility for p in blocks_sorted]
    utility_deltas = [p.utility_delta for p in blocks_sorted]

    ref_mean_outcome = _mean(ref_outcomes)
    cand_mean_outcome = _mean(cand_outcomes)
    mean_outcome_delta = _mean(outcome_deltas)

    ref_mean_utility = _mean(ref_utilities)
    cand_mean_utility = _mean(cand_utilities)
    mean_utility_delta = _mean(utility_deltas)

    outcome_wins = sum(1 for d in outcome_deltas if d > 0.0)
    outcome_ties = sum(1 for d in outcome_deltas if d == 0.0)
    outcome_losses = sum(1 for d in outcome_deltas if d < 0.0)

    utility_wins = sum(1 for p in blocks_sorted if p.utility_cmp > 0)
    utility_ties = sum(1 for p in blocks_sorted if p.utility_cmp == 0)
    utility_losses = sum(1 for p in blocks_sorted if p.utility_cmp < 0)

    ref_opp_total = sum(p.ref_opportunities for p in blocks_sorted)
    cand_opp_total = sum(p.cand_opportunities for p in blocks_sorted)
    cand_chg_total = sum(p.cand_changes for p in blocks_sorted)
    cand_change_rate = (
        _clean_zero(cand_chg_total / cand_opp_total) if cand_opp_total > 0 else None
    )
    blocks_with_opp = sum(1 for p in blocks_sorted if p.cand_opportunities > 0)
    blocks_with_chg = sum(1 for p in blocks_sorted if p.cand_changes > 0)

    sizes: list[int] = []
    cluster_out_sums: list[float] = []
    cluster_util_sums: list[float | None] = []
    cluster_util_means: list[float] = []
    cluster_deltas: list[dict[str, object]] = []

    for cid in cluster_ids:
        group = by_cluster[cid]
        c_out_deltas = [p.outcome_delta for p in group]
        c_util_deltas = [p.utility_delta for p in group]
        c_util_mean = _mean(c_util_deltas)
        c_cand_changes = sum(p.cand_changes for p in group)

        sizes.append(len(group))
        cluster_out_sums.append(_clean_zero(math.fsum(c_out_deltas)))
        cluster_util_sums.append(_try_fsum(c_util_deltas))
        cluster_util_means.append(c_util_mean)

        cluster_deltas.append(
            {
                "cluster": cid,
                "blocks": len(group),
                "reference_mean_outcome": _mean([p.ref_outcome for p in group]),
                "candidate_mean_outcome": _mean([p.cand_outcome for p in group]),
                "outcome_delta": _mean(c_out_deltas),
                "reference_mean_utility": _mean([p.ref_utility for p in group]),
                "candidate_mean_utility": _mean([p.cand_utility for p in group]),
                "utility_delta": c_util_mean,
                "reference_opportunities": sum(p.ref_opportunities for p in group),
                "candidate_opportunities": sum(p.cand_opportunities for p in group),
                "candidate_changes": c_cand_changes,
                "no_intervention": c_cand_changes == 0,
            }
        )

    single_cluster = cluster_count < 2
    if single_cluster:
        outcome_ci95: list[float] | None = None
        utility_ci95: list[float] | None = None
        ci_method: str | None = None
    else:
        outcome_ci95, utility_ci95 = _cluster_bootstrap_ci(
            sizes,
            cluster_out_sums,
            cluster_util_sums,
            cluster_util_means,
            draws=draws,
            rng_seed=rng_seed,
        )
        ci_method = CI_METHOD

    no_intervention = cand_chg_total == 0
    flags: list[str] = []
    if no_intervention:
        flags.append("no_intervention")
    if cand_opp_total == 0:
        flags.append("zero_opportunities")
    if single_cluster:
        flags.append("single_cluster")

    if no_intervention:
        status = "no_intervention"
    elif single_cluster:
        status = "single_cluster"
    else:
        status = "ok"

    block_deltas = [
        {
            "block": p.block,
            "cluster": p.cluster,
            "mode": p.mode,
            "reference_outcome": p.ref_outcome,
            "candidate_outcome": p.cand_outcome,
            "outcome_delta": p.outcome_delta,
            "reference_utility": p.ref_utility,
            "candidate_utility": p.cand_utility,
            "utility_delta": p.utility_delta,
            "reference_opportunities": p.ref_opportunities,
            "candidate_opportunities": p.cand_opportunities,
            "candidate_changes": p.cand_changes,
            "no_intervention": p.cand_changes == 0,
        }
        for p in blocks_sorted
    ]

    return {
        "mode": mode_label,
        "blocks": block_count,
        "matches": 2 * block_count,
        "clusters": cluster_count,
        "cluster_ids": cluster_ids,
        "ci_method": ci_method,
        "status": status,
        "no_intervention": no_intervention,
        "attribution_allowed": not no_intervention,
        "single_cluster": single_cluster,
        "flags": flags,
        "note": _build_note(no_intervention, single_cluster),
        "reference": {
            "mean_outcome": ref_mean_outcome,
            "mean_utility": ref_mean_utility,
            "opportunities": ref_opp_total,
            "changes": 0,
            "outcomes": _outcome_counts(ref_outcomes),
        },
        "candidate": {
            "mean_outcome": cand_mean_outcome,
            "mean_utility": cand_mean_utility,
            "opportunities": cand_opp_total,
            "changes": cand_chg_total,
            "change_rate": cand_change_rate,
            "outcomes": _outcome_counts(cand_outcomes),
        },
        "outcome": {
            "reference_mean": ref_mean_outcome,
            "candidate_mean": cand_mean_outcome,
            "delta": mean_outcome_delta,
            "ci95": outcome_ci95,
            "wins": outcome_wins,
            "ties": outcome_ties,
            "losses": outcome_losses,
        },
        "utility": {
            "reference_mean": ref_mean_utility,
            "candidate_mean": cand_mean_utility,
            "delta": mean_utility_delta,
            "ci95": utility_ci95,
            "wins": utility_wins,
            "ties": utility_ties,
            "losses": utility_losses,
        },
        "coverage": {
            "reference_opportunities": ref_opp_total,
            "candidate_opportunities": cand_opp_total,
            "reference_changes": 0,
            "candidate_changes": cand_chg_total,
            "candidate_change_rate": cand_change_rate,
            "blocks_with_opportunities": blocks_with_opp,
            "blocks_with_zero_opportunities": block_count - blocks_with_opp,
            "blocks_with_changes": blocks_with_chg,
            "blocks_with_zero_changes": block_count - blocks_with_chg,
            "all_blocks_retained": True,
        },
        "block_deltas": block_deltas,
        "cluster_deltas": cluster_deltas,
    }


def summarize(
    rows: object,
    *,
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Summarize paired reference-vs-candidate match rows by mode and overall.

    Args:
        rows: Non-empty sequence/iterable of match dicts containing ``block``,
            ``arm`` (``'reference'``/``'candidate'``), ``cluster``, ``mode``
            (``'1v1'``/``'2v2'``), ``outcome`` (``1``/``0.5``/``0``), finite
            ``utility``, non-negative int ``opportunities``, and non-negative
            int ``changes`` (``<= opportunities``; must be ``0`` on reference).
        draws: Positive integer number of cluster-bootstrap resamples.
        seed: Integer RNG seed for deterministic cluster-bootstrap intervals.

    Returns:
        Deterministic, JSON-serializable summary dict keyed by ``modes`` and
        ``overall`` with paired deltas, win/tie/loss counts, opportunity and
        change totals, whole-cluster 95% confidence intervals, and explicit
        ``no_intervention`` attribution guards.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("draws must be a positive int")
    if type(seed) is not int:
        raise ValueError("seed must be an int")

    pairs = _pair_rows(rows)

    by_mode: dict[str, list[_Pair]] = defaultdict(list)
    for pair in pairs:
        by_mode[pair.mode].append(pair)

    present_modes = [m for m in VALID_MODES if m in by_mode]
    modes_out: dict[str, dict[str, object]] = {}
    for mode in present_modes:
        modes_out[mode] = _summarize_group(
            by_mode[mode],
            mode_label=mode,
            draws=draws,
            rng_seed=f"{seed}\0mode\0{mode}",
        )

    overall_seed = (
        f"{seed}\0mode\0{present_modes[0]}"
        if len(present_modes) == 1
        else f"{seed}\0overall"
    )
    overall_out = _summarize_group(
        pairs,
        mode_label="overall",
        draws=draws,
        rng_seed=overall_seed,
    )

    return {
        "schema": SCHEMA,
        "draws": draws,
        "seed": seed,
        "ci_level": CI_LEVEL,
        "ci_method": CI_METHOD,
        "delta_convention": DELTA_CONVENTION,
        "main_analysis_scope": MAIN_ANALYSIS_SCOPE,
        "modes": modes_out,
        "overall": overall_out,
    }
