"""Compare state distributions seen by reference (teacher) vs independent rollout.

This module uses only the Python standard library to measure whether a policy
running independently (``rollout``) visits states outside the distribution of
teacher training decisions (``reference``) for a single skill topic.

Input contract (same row semantics as ``training.apprentice.tree``)
------------------------------------------------------------------
``reference`` and ``rollout`` must each be a non-empty plain ``list`` of plain
``dict`` rows for the same topic.  Every row must contain:

- ``topic``: non-empty trimmed ``str``; all rows on both sides share one topic.
- ``group``: non-empty trimmed ``str`` identifying the independent match/game
  unit on that side (groups on the two sides may overlap or be disjoint).
- ``x``: non-empty plain ``dict`` mapping feature names (non-empty trimmed
  ``str``, excluding reserved row keys ``topic``/``group``/``x``/``legal``/
  ``label``) to plain ``int`` values (no ``bool``, ``float``, or ``int``
  subclasses).  Every row on both sides must share the exact same feature set.
- ``legal``: non-empty plain ``list`` of distinct non-empty trimmed action
  strings.
- ``label`` (optional): accepted for compatibility with teacher rows, but
  completely ignored and excluded from every statistic.

Natural duplicate states are allowed and kept as observed.  All outputs are
deterministic, JSON-safe (``allow_nan=False``), and independent of row order,
dict key order, and action order within ``legal``.

Weighting and metric definitions
--------------------------------
Every statistic across decisions uses **group-equal weighting**: each distinct
``group`` on a side has total weight ``1 / G`` (so each of its ``n`` decisions
carries weight ``1 / (G * n)``).  Duplicating every row of a group changes
decision counts while leaving all rates, means, standard deviations, and
standardized shifts unchanged.

Output fields of ``compare(reference, rollout)``:

- ``scope``: reminder that shift figures measure state coverage only and never
  imply in-game strength or win rate.
- ``topic``: the single shared skill topic.
- ``features``: sorted feature names shared by every row.
- ``reference`` / ``rollout``: per-side summary containing ``decisions`` (row
  count), ``groups`` (distinct group count), ``actions`` (sorted unique legal
  actions), and ``legal_sets`` (count of distinct unordered legal action sets).
- ``unseen_legal_set_rate``: group-equal share of ``rollout`` decisions whose
  unordered legal action set ``frozenset(legal)`` never appeared in
  ``reference``.
- ``unseen_legal_sets``: sorted list of sorted action lists for each unseen
  legal action set encountered in ``rollout``.
- ``unseen_actions``: sorted list of individual action names in ``rollout``
  legal lists that never appeared in any ``reference`` legal list.
- ``any_feature_out_of_range_rate``: group-equal share of ``rollout`` decisions
  where at least one feature falls strictly below ``reference_min`` or strictly
  above ``reference_max``.
- ``out_of_distribution_rate``: group-equal share of ``rollout`` decisions with
  either an unseen legal action set or any feature outside reference min/max.
- ``by_feature``: dict keyed by sorted feature name, each entry containing:
  - ``reference_min``, ``reference_max``, ``rollout_min``, ``rollout_max``:
    observed integer extrema on each side.
  - ``reference_mean``, ``rollout_mean``: group-equal weighted means.
  - ``reference_std``: group-equal population standard deviation on
    ``reference`` (``0.0`` iff the feature is constant on ``reference``).
  - ``mean_delta``: ``rollout_mean - reference_mean``.
  - ``standardized_mean_shift``: ``(rollout_mean - reference_mean) /
    reference_std`` when ``reference_std > 0``, else ``None`` (constant
    reference features never divide by zero).
  - ``out_of_range_rate``, ``below_min_rate``, ``above_max_rate``: group-equal
    shares of ``rollout`` decisions with ``x[f] < reference_min`` or
    ``x[f] > reference_max``, strictly below ``reference_min``, and strictly
    above ``reference_max`` respectively.
  - ``constant_in_reference``: ``True`` iff ``reference_min == reference_max``.
"""
from __future__ import annotations

from fractions import Fraction
from math import fsum, isfinite, sqrt

SCOPE = (
    "state distribution shift between reference and rollout only; "
    "not evidence of in-game strength or win rate"
)
REQUIRED_KEYS = frozenset(("topic", "group", "x", "legal"))
ALLOWED_KEYS = REQUIRED_KEYS | frozenset(("label",))
RESERVED_FEATURES = ALLOWED_KEYS


def _need(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def _text(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _int(value: object) -> bool:
    return type(value) is int


def _to_float(value: Fraction | float | int) -> float:
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError("feature value exceeds finite float range") from exc
    _need(isfinite(out), "feature value exceeds finite float range")
    return out


def _r(value: float) -> float:
    _need(isfinite(value), "statistic is not finite")
    return round(value, 6) + 0.0


def _validate_side(rows: object, side: str, expected_topic: str | None,
                   expected_features: frozenset[str] | None) -> tuple[
                       str, frozenset[str], dict[str, list[dict]]]:
    _need(type(rows) is list and bool(rows), f"{side} must be a non-empty list")
    topic = expected_topic
    features = expected_features
    grouped: dict[str, list[dict]] = {}
    for i, row in enumerate(rows):
        _need(type(row) is dict and REQUIRED_KEYS <= row.keys() <= ALLOWED_KEYS,
              f"{side}[{i}] must be a dict with keys {sorted(REQUIRED_KEYS)} (optional 'label')")
        t, g = row["topic"], row["group"]
        _need(_text(t) and _text(g), f"{side}[{i}] topic and group must be non-empty strings")
        x = row["x"]
        _need(type(x) is dict and bool(x)
              and all(_text(k) and _int(v) for k, v in x.items()),
              f"{side}[{i}] x must map non-empty feature names to plain ints")
        _need(not (RESERVED_FEATURES & x.keys()),
              f"{side}[{i}] uses a reserved feature name")
        legal = row["legal"]
        _need(type(legal) is list and bool(legal) and all(_text(a) for a in legal)
              and len(set(legal)) == len(legal),
              f"{side}[{i}] legal must be a non-empty list of distinct action strings")
        keys = frozenset(x.keys())
        if topic is None:
            topic, features = t, keys
        else:
            _need(t == topic, f"{side}[{i}] topic mismatch: expected {topic!r}, got {t!r}")
            _need(keys == features, f"{side}[{i}] feature schema mismatch within topic")
        grouped.setdefault(g, []).append(row)
    assert topic is not None and features is not None
    return topic, features, {g: grouped[g] for g in sorted(grouped)}


def _group_rate(groups: dict[str, list[dict]], predicate) -> float:
    parts = [
        float(Fraction(sum(1 for row in rows if predicate(row)), len(rows)))
        for rows in groups.values()
    ]
    return fsum(parts) / len(groups)


def _group_mean_shifted(groups: dict[str, list[dict]], feat: str, offset: int) -> float:
    parts = [
        _to_float(Fraction(sum(row["x"][feat] - offset for row in rows), len(rows)))
        for rows in groups.values()
    ]
    return fsum(parts) / len(groups)


def _feature_stats(ref_groups: dict[str, list[dict]], roll_groups: dict[str, list[dict]],
                   feat: str) -> tuple[int, int, dict]:
    ref_vals = [row["x"][feat] for rows in ref_groups.values() for row in rows]
    roll_vals = [row["x"][feat] for rows in roll_groups.values() for row in rows]
    ref_min, ref_max = min(ref_vals), max(ref_vals)
    roll_min, roll_max = min(roll_vals), max(roll_vals)

    ref_min_f = _to_float(ref_min)
    ref_mean_shifted = _group_mean_shifted(ref_groups, feat, ref_min)
    roll_mean_shifted = _group_mean_shifted(roll_groups, feat, ref_min)
    ref_mean = ref_min_f + ref_mean_shifted
    roll_mean = _to_float(roll_min) + _group_mean_shifted(roll_groups, feat, roll_min)
    mean_delta = roll_mean_shifted - ref_mean_shifted

    span = ref_max - ref_min
    constant = span == 0
    if constant:
        ref_std = 0.0
        z_shift = None
    else:
        group_means_u = []
        within_u = []
        for rows in ref_groups.values():
            n = len(rows)
            ds = [row["x"][feat] - ref_min for row in rows]
            s1 = sum(ds)
            s2 = sum(d * d for d in ds)
            denom = n * span
            group_means_u.append(float(Fraction(s1, denom)))
            within_u.append(float(Fraction(n * s2 - s1 * s1, denom * denom)))
        mu_u = fsum(group_means_u) / len(ref_groups)
        between_u = [(m - mu_u) ** 2 for m in group_means_u]
        std_u = sqrt(fsum(within_u + between_u) / len(ref_groups))
        ref_std = _to_float(span) * std_u
        _need(isfinite(ref_std) and ref_std > 0.0, "feature value exceeds finite float range")
        roll_mu_u = fsum(
            _to_float(Fraction(sum(row["x"][feat] - ref_min for row in rows), len(rows) * span))
            for rows in roll_groups.values()
        ) / len(roll_groups)
        z_shift = _r((roll_mu_u - mu_u) / std_u)

    below_rate = _group_rate(roll_groups, lambda r: r["x"][feat] < ref_min)
    above_rate = _group_rate(roll_groups, lambda r: r["x"][feat] > ref_max)
    oor_rate = _group_rate(roll_groups, lambda r: r["x"][feat] < ref_min or r["x"][feat] > ref_max)

    return ref_min, ref_max, {
        "reference_min": ref_min,
        "reference_max": ref_max,
        "reference_mean": _r(ref_mean),
        "reference_std": _r(ref_std),
        "rollout_min": roll_min,
        "rollout_max": roll_max,
        "rollout_mean": _r(roll_mean),
        "mean_delta": _r(mean_delta),
        "standardized_mean_shift": z_shift,
        "out_of_range_rate": _r(oor_rate),
        "below_min_rate": _r(below_rate),
        "above_max_rate": _r(above_rate),
        "constant_in_reference": constant,
    }


def compare(reference: list[dict], rollout: list[dict]) -> dict:
    """Compare rollout decision states against reference (teacher) states for one topic."""
    topic, feature_set, ref_groups = _validate_side(reference, "reference", None, None)
    _, _, roll_groups = _validate_side(rollout, "rollout", topic, feature_set)
    features = sorted(feature_set)

    ref_legal_sets = {frozenset(r["legal"]) for rows in ref_groups.values() for r in rows}
    roll_legal_sets = {frozenset(r["legal"]) for rows in roll_groups.values() for r in rows}
    ref_actions = sorted({a for s in ref_legal_sets for a in s})
    roll_actions = sorted({a for s in roll_legal_sets for a in s})
    unseen_sets = sorted(sorted(s) for s in (roll_legal_sets - ref_legal_sets))
    unseen_actions = sorted(set(roll_actions) - set(ref_actions))

    bounds: dict[str, tuple[int, int]] = {}
    by_feature: dict[str, dict] = {}
    for feat in features:
        lo, hi, stats = _feature_stats(ref_groups, roll_groups, feat)
        bounds[feat] = (lo, hi)
        by_feature[feat] = stats

    def is_unseen_legal(row: dict) -> bool:
        return frozenset(row["legal"]) not in ref_legal_sets

    def is_any_oor(row: dict) -> bool:
        x = row["x"]
        return any(x[f] < lo or x[f] > hi for f, (lo, hi) in bounds.items())

    unseen_rate = _group_rate(roll_groups, is_unseen_legal)
    any_oor_rate = _group_rate(roll_groups, is_any_oor)
    ood_rate = _group_rate(roll_groups, lambda r: is_unseen_legal(r) or is_any_oor(r))

    return {
        "scope": SCOPE,
        "topic": topic,
        "features": features,
        "reference": {
            "decisions": len(reference),
            "groups": len(ref_groups),
            "actions": ref_actions,
            "legal_sets": len(ref_legal_sets),
        },
        "rollout": {
            "decisions": len(rollout),
            "groups": len(roll_groups),
            "actions": roll_actions,
            "legal_sets": len(roll_legal_sets),
        },
        "unseen_legal_set_rate": _r(unseen_rate),
        "unseen_legal_sets": unseen_sets,
        "unseen_actions": unseen_actions,
        "any_feature_out_of_range_rate": _r(any_oor_rate),
        "out_of_distribution_rate": _r(ood_rate),
        "by_feature": by_feature,
    }
