"""Offline counterfactual gain summary: policy vs. never-switch and always-switch.

Pure Python 3.11 standard library, in-memory only. Evaluates a candidate policy
within one training split from simulated counterfactual order rows: ``group``
(non-empty map-seed key covering all mirrored/team seats), ``gain`` (finite
real switch-to-skirmisher minus keep-archer resource-loss improvement), and
``take`` (bool, whether the policy switches). Evaluation only: never feed
``gain`` or ``lookahead_upper_bound`` into policy prediction.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
import numbers
import random

SCHEMA = "aoe2.net_branch_gain.v1"
DEFAULT_SEED = 75
DEFAULT_DRAWS = 2000
CI_METHOD = "group_paired_percentile_bootstrap_95"
EVALUATION_NOTE = (
    "Offline counterfactual evaluation only; never feed gain or lookahead "
    "upper bound into policy prediction."
)


def _int(value: object, name: str, minimum: int | None = None) -> int:
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"{name} must be an int" + (f" >= {minimum}" if minimum is not None else ""))
    return value


def _gain(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{label}.gain must be a finite real number")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label}.gain exceeds finite float range") from exc
    if not math.isfinite(num):
        raise ValueError(f"{label}.gain must be a finite real number")
    return 0.0 if num == 0.0 else num


def _mean(values: list[float]) -> float:
    n = len(values)
    try:
        avg = math.fsum(values) / n
    except OverflowError:
        avg = math.fsum(v / n for v in sorted(values))
    if not math.isfinite(avg):
        raise ValueError("mean exceeds finite float range")
    return 0.0 if avg == 0.0 else avg


def _percentile(ordered: list[float], q: float) -> float:
    pos = q * (len(ordered) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    a, b = ordered[lo], ordered[hi]
    if lo == hi or a == b:
        return 0.0 if a == 0.0 else a
    frac = pos - lo
    diff = b - a
    val = a + frac * diff if math.isfinite(diff) else (1.0 - frac) * a + frac * b
    return 0.0 if val == 0.0 else val


def summarize(
    rows: Iterable[Mapping[str, object]],
    *,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, object]:
    """Summarize equal-group-weighted policy gain vs. never/always switching."""
    rng_seed, n_draws = _int(seed, "seed"), _int(draws, "draws", 1)
    if isinstance(rows, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(rows, Iterable):
        raise ValueError("rows must be an iterable of row mappings")

    by_group: dict[str, list[tuple[float, bool]]] = {}
    orders = changes = 0
    for idx, raw in enumerate(rows):
        label = f"rows[{idx}]"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{label} must be a mapping")
        for key in ("group", "gain", "take"):
            if key not in raw:
                raise ValueError(f"{label} missing required field {key!r}")
        grp, take = raw["group"], raw["take"]
        if not isinstance(grp, str) or not grp.strip():
            raise ValueError(f"{label}.group must be a non-empty string")
        if type(take) is not bool:
            raise ValueError(f"{label}.take must be a bool")
        by_group.setdefault(grp, []).append((_gain(raw["gain"], label), take))
        orders += 1
        changes += take
    if not by_group:
        raise ValueError("rows must not be empty")

    keys = sorted(by_group)
    g_never = [_mean([g if t else 0.0 for g, t in by_group[k]]) for k in keys]
    g_always = [_mean([0.0 if t else -g for g, t in by_group[k]]) for k in keys]
    g_oracle = [_mean([g if g > 0.0 else 0.0 for g, _ in by_group[k]]) for k in keys]

    m = len(keys)
    never_ci = always_ci = None
    if m > 1:
        randrange = random.Random(rng_seed).randrange
        boot_never, boot_always = [], []
        for _ in range(n_draws):
            picked = [randrange(m) for _ in range(m)]
            boot_never.append(_mean([g_never[i] for i in picked]))
            boot_always.append(_mean([g_always[i] for i in picked]))
        boot_never.sort()
        boot_always.sort()
        never_ci = [_percentile(boot_never, 0.025), _percentile(boot_never, 0.975)]
        always_ci = [_percentile(boot_always, 0.025), _percentile(boot_always, 0.975)]

    return {
        "schema": SCHEMA,
        "evaluation_only": True,
        "ci_method": CI_METHOD,
        "note": EVALUATION_NOTE,
        "seed": rng_seed,
        "draws": n_draws,
        "orders": orders,
        "groups": m,
        "changes": changes,
        "vs_never": {"mean": _mean(g_never), "ci95": never_ci},
        "vs_always": {"mean": _mean(g_always), "ci95": always_ci},
        "lookahead_upper_bound": _mean(g_oracle),
    }
