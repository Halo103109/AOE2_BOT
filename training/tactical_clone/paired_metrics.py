"""Layout-grouped paired evaluation statistics for offline knight rollouts.

Pairs candidate and baseline on identical (layout, riders, variant, reverse)
keys, collapses mirrored directions before averaging within each layout family,
and weights every layout family equally. Bootstrap intervals resample layout
families only and never certify real-game strength.
"""
from __future__ import annotations

from collections import defaultdict
from math import fsum, isfinite
from random import Random

SCHEMA = "tactical-clone.paired-metrics.v1"
EPS = 1e-12
NOTE = (
    "Offline paired simulator statistics weighted equally by layout family; "
    "bootstrap intervals reflect layout-level variation here and do not "
    "certify real-game strength."
)
BETTER = dict(
    utility="higher", rider_hp="lower", worker_kills="higher",
    spear_damage="lower", tc_received="lower", never_fired="lower",
    all_withdraw="lower", orders="lower",
)
SIGNED = ("utility",)
NONNEG = ("own_loss", "enemy_loss", "rider_hp", "worker_damage",
          "spear_damage", "tc_received", "tc_inflicted")
INTS = ("rider_deaths", "worker_kills", "swings",
        "orders", "decisions", "withdrawals", "final_tick")
FLAGS = ("never_fired", "all_withdraw")
ALL_METRICS = SIGNED + NONNEG + INTS + FLAGS
REQUIRED_ROW = ("layout", "riders", "variant", "reverse", "policy", "metrics")


def _r(value: float) -> float:
    return round(float(value), 6) + 0.0


def _text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _metrics(raw) -> dict[str, float | int]:
    if not isinstance(raw, dict):
        raise ValueError("metrics must be a dict")
    missing = [k for k in ALL_METRICS if k not in raw]
    if missing:
        raise ValueError("missing metrics fields: " + ", ".join(missing))
    out: dict[str, float | int] = {}
    for k in SIGNED + NONNEG:
        v = raw[k]
        if type(v) not in (int, float) or not isfinite(v) or (k in NONNEG and v < 0):
            raise ValueError(f"invalid numeric metric {k}: {v!r}")
        out[k] = float(v)
    for k in INTS:
        v = raw[k]
        if type(v) is not int or v < 0:
            raise ValueError(f"metric {k} must be a non-negative integer")
        out[k] = v
    for k in FLAGS:
        v = raw[k]
        if type(v) is bool or (type(v) is int and v in (0, 1)):
            out[k] = int(v)
        else:
            raise ValueError(f"metric {k} must be a bool or 0/1 integer")
    if out["withdrawals"] > out["decisions"]:
        raise ValueError("withdrawals cannot exceed decisions")
    return out


def _parse_row(row):
    if not isinstance(row, dict):
        raise ValueError("each row must be a dict")
    missing = [k for k in REQUIRED_ROW if k not in row]
    if missing:
        raise ValueError("missing row fields: " + ", ".join(missing))
    layout = _text(row["layout"], "layout")
    riders, reverse = row["riders"], row["reverse"]
    if type(riders) is not int or riders < 1:
        raise ValueError("riders must be a positive integer")
    variant = _text(row["variant"], "variant")
    if type(reverse) is not bool:
        raise ValueError("reverse must be a bool")
    policy = _text(row["policy"], "policy")
    return policy, (layout, riders, variant, reverse), _metrics(row["metrics"])


def _percentile(ordered: list[float], q: float) -> float:
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _summarize(cases, seed, draws: int) -> dict:
    by_layout = defaultdict(list)
    for layout, riders, variant, cand_pair, base_pair in cases:
        by_layout[layout].append((riders, variant, cand_pair, base_pair))
    layouts = sorted(by_layout)
    n = len(layouts)
    per_layout = {m: ([], [], []) for m in BETTER}
    for layout in layouts:
        group = sorted(by_layout[layout], key=lambda item: (item[0], item[1]))
        size = len(group)
        for m in BETTER:
            per_layout[m][0].append(fsum((c0[m] + c1[m]) / 2.0 for _, _, (c0, c1), _ in group) / size)
            per_layout[m][1].append(fsum((b0[m] + b1[m]) / 2.0 for _, _, _, (b0, b1) in group) / size)
            per_layout[m][2].append(fsum(
                ((c0[m] - b0[m]) + (c1[m] - b1[m])) / 2.0
                for _, _, (c0, c1), (b0, b1) in group
            ) / size)
    rng = Random(seed)
    samples = [rng.choices(range(n), k=n) for _ in range(draws)] if n >= 2 else None
    metrics = {}
    for m, direction in BETTER.items():
        c_means, b_means, d_means = per_layout[m]
        sign = 1.0 if direction == "higher" else -1.0
        better_n = sum(sign * d > EPS for d in d_means)
        worse_n = sum(sign * d < -EPS for d in d_means)
        ci95 = None
        if samples is not None:
            boot = sorted(fsum(d_means[i] for i in idx) / n for idx in samples)
            ci95 = [_r(_percentile(boot, 0.025)), _r(_percentile(boot, 0.975))]
        metrics[m] = dict(
            better=direction, candidate=_r(fsum(c_means) / n),
            baseline=_r(fsum(b_means) / n), delta=_r(fsum(d_means) / n), ci95=ci95,
            layouts_better=better_n, layouts_tied=n - better_n - worse_n, layouts_worse=worse_n,
        )
    return dict(
        layouts=layouts, layout_count=n, cases=len(cases), paired_runs=2 * len(cases),
        ci_method="layout_cluster_percentile_bootstrap" if n >= 2 else None, metrics=metrics,
    )


def compare(rows, candidate: str, baseline: str, *, seed: int = 17, draws: int = 2000) -> dict:
    """Compare candidate vs baseline on paired, mirrored, layout-grouped records."""
    candidate, baseline = _text(candidate, "candidate"), _text(baseline, "baseline")
    if candidate == baseline:
        raise ValueError("candidate and baseline must differ")
    if type(seed) is not int or type(draws) is not int or draws < 1:
        raise ValueError("seed must be an int and draws a positive int")
    if isinstance(rows, (str, bytes, dict)):
        raise ValueError("rows must be an iterable of record dicts")
    try:
        iterator = iter(rows)
    except TypeError as exc:
        raise ValueError("rows must be an iterable of record dicts") from exc

    seen: dict[str, dict[tuple, dict]] = defaultdict(dict)
    for row in iterator:
        policy, key, metrics = _parse_row(row)
        if key in seen[policy]:
            raise ValueError(f"duplicate record for policy={policy!r}, key={key!r}")
        seen[policy][key] = metrics

    cand_rows, base_rows = seen.get(candidate, {}), seen.get(baseline, {})
    if not cand_rows or not base_rows:
        raise ValueError("rows must include paired records for both candidate and baseline")
    if set(cand_rows) != set(base_rows):
        only_c = sorted(set(cand_rows) - set(base_rows))[:3]
        only_b = sorted(set(base_rows) - set(cand_rows))[:3]
        raise ValueError(f"unpaired records: candidate_only={only_c}, baseline_only={only_b}")

    case_dirs = defaultdict(set)
    for layout, riders, variant, reverse in cand_rows:
        case_dirs[(layout, riders, variant)].add(reverse)
    cases, cand_asym, base_asym = [], 0, 0
    for case in sorted(case_dirs):
        if case_dirs[case] != {False, True}:
            raise ValueError(f"missing mirror direction for case={case!r}")
        layout, riders, variant = case
        c_pair = (cand_rows[(*case, False)], cand_rows[(*case, True)])
        b_pair = (base_rows[(*case, False)], base_rows[(*case, True)])
        cand_asym += int(any(abs(c_pair[0][k] - c_pair[1][k]) > EPS for k in ALL_METRICS))
        base_asym += int(any(abs(b_pair[0][k] - b_pair[1][k]) > EPS for k in ALL_METRICS))
        cases.append((layout, riders, variant, c_pair, b_pair))

    overall = _summarize(cases, seed, draws)
    by_variant_cases = defaultdict(list)
    for item in cases:
        by_variant_cases[item[2]].append(item)
    by_variant = {
        v: _summarize(by_variant_cases[v], f"{seed}\0{v}", draws)
        for v in sorted(by_variant_cases)
    }
    flags = [
        name for name, active in (
            ("single_layout_point_estimate_only", overall["layout_count"] == 1),
            ("candidate_all_withdraw", all(m["all_withdraw"] == 1 for m in cand_rows.values())),
            ("baseline_all_withdraw", all(m["all_withdraw"] == 1 for m in base_rows.values())),
            ("mirror_asymmetry_observed", bool(cand_asym or base_asym)),
        ) if active
    ]
    return dict(
        schema=SCHEMA, candidate=candidate, baseline=baseline, seed=seed, draws=draws,
        ci_level=0.95, certified_real_game=False, note=NOTE, directions=dict(BETTER),
        counts=dict(layouts=overall["layout_count"], cases=len(cases),
                    paired_runs=2 * len(cases), variants=len(by_variant),
                    mirror_mismatches=dict(candidate=cand_asym, baseline=base_asym)),
        flags=flags, overall=overall, by_variant=by_variant,
    )
