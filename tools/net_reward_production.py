"""Summarize production-plan trade-offs under frozen two-point tactical orders.

Pure Python 3.11+ standard-library helper, in-memory only. Each row compares
the three production plans (``save``, ``worker``, ``army``) under the same
already-frozen pair of unit commands at the two decision points.

Descriptive diagnostic only: does not infer optimal tactics, does not feed
results back to a policy, applies no proportional bonus or penalty to force
army production, and performs no I/O.
"""

from __future__ import annotations

from fractions import Fraction
import math

PLANS = frozenset(("save", "worker", "army"))


def _parse_finite(value: object, label: str) -> Fraction:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite int or float")
    try:
        finite = math.isfinite(value)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc
    if not finite:
        raise ValueError(f"{label} must be finite")
    return Fraction(value)


def _parse_row(row: object, idx: int) -> tuple[str, Fraction, Fraction, Fraction]:
    label = f"rows[{idx}]"
    if type(row) is not dict:
        raise ValueError(f"{label} must be a dict")
    if "chosen" not in row:
        raise ValueError(f"{label} missing required field 'chosen'")
    if "values" not in row:
        raise ValueError(f"{label} missing required field 'values'")

    chosen = row["chosen"]
    if type(chosen) is not str or chosen not in PLANS:
        raise ValueError(
            f"{label}.chosen must be one of 'save', 'worker', or 'army'"
        )

    values = row["values"]
    if type(values) is not dict:
        raise ValueError(f"{label}.values must be a dict")
    if (
        len(values) != len(PLANS)
        or not all(type(k) is str for k in values)
        or values.keys() != PLANS
    ):
        raise ValueError(
            f"{label}.values must have exact keys 'save', 'worker', and 'army'"
        )

    save = _parse_finite(values["save"], f"{label}.values['save']")
    worker = _parse_finite(values["worker"], f"{label}.values['worker']")
    army = _parse_finite(values["army"], f"{label}.values['army']")
    return chosen, save, worker, army


def _mean_float(total: Fraction, count: int, label: str) -> float:
    try:
        out = float(total / count)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc
    if not math.isfinite(out):
        raise ValueError(f"{label} exceeds finite float range")
    return 0.0 if out == 0.0 else out


def summarize(rows: list[dict[str, object]]) -> dict[str, int | float]:
    """Summarize army vs. economic production trade-offs across rows.

    Each item in ``rows`` must be a dict with ``chosen`` in
    ``{'save', 'worker', 'army'}`` and ``values`` mapping exactly those three
    keys to finite ``int`` or ``float`` (excluding ``bool``) long-horizon
    reference returns (higher is better) under the same frozen pair of
    tactical orders. Extra row keys are ignored and inputs are never mutated.
    """
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")

    selected_army = 0
    army_best = 0
    army_skipped = 0
    army_excess = 0
    army_equal = 0
    missed_gain_total = Fraction(0)
    excess_cost_total = Fraction(0)
    regret_total = Fraction(0)

    for idx, raw in enumerate(rows):
        chosen, save, worker, army = _parse_row(raw, idx)
        other_best = save if save >= worker else worker
        best_all = army if army >= other_best else other_best
        chosen_value = (
            army if chosen == "army" else (save if chosen == "save" else worker)
        )

        if army > other_best:
            army_best += 1
        elif army == other_best:
            army_equal += 1

        if chosen == "army":
            selected_army += 1
            if army < other_best:
                army_excess += 1
                excess_cost_total += other_best - army
        else:
            if army > other_best:
                army_skipped += 1
                missed_gain_total += army - other_best

        regret_total += best_all - chosen_value

    count = len(rows)
    return {
        "rows": count,
        "selected_army": selected_army,
        "army_best": army_best,
        "army_skipped": army_skipped,
        "army_excess": army_excess,
        "army_equal": army_equal,
        "missed_gain": _mean_float(missed_gain_total, count, "missed_gain"),
        "excess_cost": _mean_float(excess_cost_total, count, "excess_cost"),
        "regret": _mean_float(regret_total, count, "regret"),
    }
