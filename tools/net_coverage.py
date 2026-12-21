"""Evaluate observation-domain coverage between reference training rows and field samples.

Pure Python 3.11 standard library, in-memory only (no archive I/O, no simulator,
no trainer, and no statistical hypothesis tests). Intended to quantify coverage
gaps so downstream pipelines can resample missing combat regimes.

Observation row contract (12 plain ``int`` values per row):
- ``0..3`` (own forces): knight, spear, archer, skirm, each in ``0..15``.
- ``4..7`` (enemy estimates): knight, spear, archer, skirm, each in ``0..15``.
- ``8..11`` (upgrades & age): spear_upgrade, archer_upgrade, skirm_upgrade,
  castle_age, each strictly ``0`` or ``8``.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from fractions import Fraction

SCHEMA = "aoe2.net_coverage.v1"
BUCKET_SCHEME_VERSION = "aoe2.net_coverage.coarse.v1"

UNIT_LINES: tuple[str, ...] = ("knight", "spear", "archer", "skirm")
UPGRADE_NAMES: tuple[str, ...] = ("spear", "archer", "skirm")
FEATURE_NAMES: tuple[str, ...] = (
    "own_knight",
    "own_spear",
    "own_archer",
    "own_skirm",
    "enemy_knight",
    "enemy_spear",
    "enemy_archer",
    "enemy_skirm",
    "spear_upgrade",
    "archer_upgrade",
    "skirm_upgrade",
    "castle_age",
)

ROW_WIDTH = 12
TROOP_MIN = 0
TROOP_MAX = 15
TROOP_DOMAIN: tuple[int, ...] = tuple(range(TROOP_MIN, TROOP_MAX + 1))
FLAG_VALUES: tuple[int, ...] = (0, 8)
PEAK_BANDS: tuple[tuple[str, int, int], ...] = (
    ("0", 0, 0),
    ("1-5", 1, 5),
    ("6-14", 6, 14),
    ("15", 15, 15),
)
# 2 ages * 8 upgrade masks * (1 empty + 15 active line masks * 3 nonzero peak bands)^2
MAX_COARSE_BUCKETS = 2 * 8 * (1 + 15 * 3) * (1 + 15 * 3)
TOP_UNCOVERED_LIMIT = 10


def _validate_row(row: object, label: str) -> tuple[int, ...]:
    if not isinstance(row, (list, tuple)):
        raise ValueError(
            f"{label} must be a list or tuple of {ROW_WIDTH} ints, "
            f"got {type(row).__name__}"
        )
    if len(row) != ROW_WIDTH:
        raise ValueError(
            f"{label} must have length {ROW_WIDTH}, got {len(row)}"
        )
    out: list[int] = []
    for idx, value in enumerate(row):
        if type(value) is not int:
            raise ValueError(
                f"{label}[{idx}] ({FEATURE_NAMES[idx]}) must be a plain int, "
                f"got {type(value).__name__}"
            )
        if idx < 8:
            if not (TROOP_MIN <= value <= TROOP_MAX):
                raise ValueError(
                    f"{label}[{idx}] ({FEATURE_NAMES[idx]})={value} "
                    f"is outside {TROOP_MIN}..{TROOP_MAX}"
                )
        elif value not in FLAG_VALUES:
            raise ValueError(
                f"{label}[{idx}] ({FEATURE_NAMES[idx]})={value} "
                f"must be one of {FLAG_VALUES}"
            )
        out.append(value)
    return tuple(out)


def _validate_rows(rows: object, side: str) -> list[tuple[int, ...]]:
    if (
        isinstance(rows, (str, bytes, bytearray, Mapping, set, frozenset))
        or not isinstance(rows, Iterable)
    ):
        raise ValueError(
            f"{side} must be a non-empty iterable of {ROW_WIDTH}-int rows, "
            f"got {type(rows).__name__}"
        )
    parsed = [_validate_row(row, f"{side}[{i}]") for i, row in enumerate(rows)]
    if not parsed:
        raise ValueError(f"{side} must not be empty")
    return parsed


def _ratio(numerator: int, denominator: int) -> float:
    return float(Fraction(numerator, denominator))


def _peak_band(peak: int) -> str:
    for label, lo, hi in PEAK_BANDS:
        if lo <= peak <= hi:
            return label
    raise ValueError(f"peak value {peak} outside {TROOP_MIN}..{TROOP_MAX}")


def _bucket_tuple(row: tuple[int, ...]) -> tuple[str, str, str, str, str, str]:
    age = "castle" if row[11] == 8 else "feudal"
    upgrades = (
        "+".join(
            name for name, value in zip(UPGRADE_NAMES, row[8:11]) if value == 8
        )
        or "none"
    )
    own_lines = (
        "+".join(
            name for name, value in zip(UNIT_LINES, row[0:4]) if value > 0
        )
        or "none"
    )
    own_peak = _peak_band(max(row[0:4]))
    enemy_lines = (
        "+".join(
            name for name, value in zip(UNIT_LINES, row[4:8]) if value > 0
        )
        or "none"
    )
    enemy_peak = _peak_band(max(row[4:8]))
    return (age, upgrades, own_lines, own_peak, enemy_lines, enemy_peak)


def _bucket_dict(bucket: tuple[str, str, str, str, str, str]) -> dict[str, str]:
    age, upgrades, own_lines, own_peak, enemy_lines, enemy_peak = bucket
    return {
        "age": age,
        "upgrades": upgrades,
        "own_lines": own_lines,
        "own_peak": own_peak,
        "enemy_lines": enemy_lines,
        "enemy_peak": enemy_peak,
    }


def _bucket_key(bucket: tuple[str, str, str, str, str, str]) -> str:
    age, upgrades, own_lines, own_peak, enemy_lines, enemy_peak = bucket
    return (
        f"age={age}|upg={upgrades}"
        f"|own={own_lines}:{own_peak}|enemy={enemy_lines}:{enemy_peak}"
    )


def coarse_bucket(row: list[int] | tuple[int, ...]) -> dict[str, str]:
    """Return the coarse tactical bucket dict for a single validated 12-int row."""
    return _bucket_dict(_bucket_tuple(_validate_row(row, "row")))


def _bucket_scheme() -> dict[str, object]:
    return {
        "version": BUCKET_SCHEME_VERSION,
        "description": (
            "Coarse tactical bucket combining age (feudal/castle), exact 3-upgrade "
            "mask (spear/archer/skirm), active own unit-line set with own peak band, "
            "and active enemy unit-line set with enemy peak band."
        ),
        "fields": [
            "age",
            "upgrades",
            "own_lines",
            "own_peak",
            "enemy_lines",
            "enemy_peak",
        ],
        "peak_bands": {label: [lo, hi] for label, lo, hi in PEAK_BANDS},
        "age_values": {"0": "feudal", "8": "castle"},
        "upgrade_values": {"0": False, "8": True},
        "upgrade_order": list(UPGRADE_NAMES),
        "line_order": list(UNIT_LINES),
        "max_buckets": MAX_COARSE_BUCKETS,
    }


def _side_summary(rows: list[tuple[int, ...]]) -> dict[str, object]:
    total = len(rows)
    castle_count = 0
    enemy_empty = 0
    enemy_single = 0
    enemy_multi = 0
    own_capped = 0
    enemy_capped = 0
    any_capped = 0

    for row in rows:
        if row[11] == 8:
            castle_count += 1
        active_enemy = sum(1 for value in row[4:8] if value > 0)
        if active_enemy == 0:
            enemy_empty += 1
        elif active_enemy == 1:
            enemy_single += 1
        else:
            enemy_multi += 1

        is_own_cap = any(value == TROOP_MAX for value in row[0:4])
        is_enemy_cap = any(value == TROOP_MAX for value in row[4:8])
        if is_own_cap:
            own_capped += 1
        if is_enemy_cap:
            enemy_capped += 1
        if is_own_cap or is_enemy_cap:
            any_capped += 1

    feudal_count = total - castle_count
    return {
        "samples": total,
        "distinct_rows": len(set(rows)),
        "age": {
            "feudal_count": feudal_count,
            "castle_count": castle_count,
            "feudal_rate": _ratio(feudal_count, total),
            "castle_rate": _ratio(castle_count, total),
        },
        "enemy_lines": {
            "empty_count": enemy_empty,
            "single_line_count": enemy_single,
            "multi_line_count": enemy_multi,
            "empty_rate": _ratio(enemy_empty, total),
            "single_line_rate": _ratio(enemy_single, total),
            "multi_line_rate": _ratio(enemy_multi, total),
        },
        "troop_cap": {
            "any_count": any_capped,
            "any_rate": _ratio(any_capped, total),
            "own_count": own_capped,
            "own_rate": _ratio(own_capped, total),
            "enemy_count": enemy_capped,
            "enemy_rate": _ratio(enemy_capped, total),
        },
    }


def _per_dimension_tvd(
    ref_rows: list[tuple[int, ...]],
    field_rows: list[tuple[int, ...]],
) -> tuple[dict[str, float], dict[str, object]]:
    n_ref = len(ref_rows)
    n_field = len(field_rows)
    denom = 2 * n_ref * n_field

    tvd_exact: dict[str, Fraction] = {}
    tvd_out: dict[str, float] = {}
    for idx, name in enumerate(FEATURE_NAMES):
        domain = TROOP_DOMAIN if idx < 8 else FLAG_VALUES
        ref_counts = Counter(row[idx] for row in ref_rows)
        field_counts = Counter(row[idx] for row in field_rows)
        l1_num = sum(
            abs(ref_counts[v] * n_field - field_counts[v] * n_ref)
            for v in domain
        )
        exact = Fraction(l1_num, denom)
        tvd_exact[name] = exact
        tvd_out[name] = float(exact)

    mean_tvd = float(sum(tvd_exact.values(), Fraction(0)) / ROW_WIDTH)
    max_exact = max(tvd_exact.values())
    max_dims = [name for name in FEATURE_NAMES if tvd_exact[name] == max_exact]
    return tvd_out, {
        "mean": mean_tvd,
        "max": float(max_exact),
        "max_dimensions": max_dims,
    }


def summarize(
    reference: Iterable[list[int] | tuple[int, ...]],
    field: Iterable[list[int] | tuple[int, ...]],
) -> dict[str, object]:
    """Compare reference training observations against field observations.

    Returns a deterministic, JSON-serializable summary of sample counts, age
    shares, enemy line visibility and troop-cap rates, per-dimension Total
    Variation Distance, exact 12-field combination overlap with ``reference``,
    and coarse tactical bucket uncovered rates for downstream resampling.
    """
    ref_rows = _validate_rows(reference, "reference")
    field_rows = _validate_rows(field, "field")

    n_field = len(field_rows)
    ref_set = set(ref_rows)
    field_set = set(field_rows)
    matched_field_rows = sum(1 for row in field_rows if row in ref_set)
    matched_distinct = len(field_set & ref_set)

    ref_bucket_set = {_bucket_tuple(row) for row in ref_rows}
    field_bucket_counts = Counter(_bucket_tuple(row) for row in field_rows)
    uncovered_counts = {
        bucket: count
        for bucket, count in field_bucket_counts.items()
        if bucket not in ref_bucket_set
    }
    uncovered_field_rows = sum(uncovered_counts.values())
    covered_field_rows = n_field - uncovered_field_rows
    uncovered_distinct = len(uncovered_counts)

    top_uncovered_items = sorted(
        uncovered_counts.items(),
        key=lambda item: (-item[1], _bucket_key(item[0])),
    )[:TOP_UNCOVERED_LIMIT]
    top_uncovered = [
        {
            "key": _bucket_key(bucket),
            "bucket": _bucket_dict(bucket),
            "field_count": count,
            "field_rate": _ratio(count, n_field),
        }
        for bucket, count in top_uncovered_items
    ]

    per_dim_tvd, tvd_summary = _per_dimension_tvd(ref_rows, field_rows)

    return {
        "schema": SCHEMA,
        "dimensions": list(FEATURE_NAMES),
        "reference": _side_summary(ref_rows),
        "field": _side_summary(field_rows),
        "per_dimension_tvd": per_dim_tvd,
        "tvd_summary": tvd_summary,
        "exact_overlap": {
            "reference_distinct": len(ref_set),
            "field_distinct": len(field_set),
            "matched_field_rows": matched_field_rows,
            "field_row_rate": _ratio(matched_field_rows, n_field),
            "matched_distinct_combinations": matched_distinct,
            "distinct_combination_rate": _ratio(matched_distinct, len(field_set)),
        },
        "coarse_buckets": {
            "scheme": _bucket_scheme(),
            "reference_distinct": len(ref_bucket_set),
            "field_distinct": len(field_bucket_counts),
            "covered_field_rows": covered_field_rows,
            "covered_row_rate": _ratio(covered_field_rows, n_field),
            "uncovered_field_rows": uncovered_field_rows,
            "uncovered_row_rate": _ratio(uncovered_field_rows, n_field),
            "uncovered_distinct_buckets": uncovered_distinct,
            "uncovered_distinct_bucket_rate": _ratio(
                uncovered_distinct, len(field_bucket_counts)
            ),
            "top_uncovered": top_uncovered,
        },
    }
