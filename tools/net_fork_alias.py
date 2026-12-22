"""Summarize opposite-sign exchange gains under identical input vectors.

Pure Python 3.11+ standard-library helper, in-memory only and strictly scoped
to training-split rows (``split == "train"``). For one match format, aggregates
orders twice—first by the 6 visible-force dimensions (``x[:6]``) and then by
the full 12-dimension encoded input (``x``)—and counts repeated, singleton, and
cross-group opposite-sign keys along with the orders exposed to those keys.

Descriptive summary only: emits aggregate counts with no per-row details,
feature vectors, generalization accuracy, or win rates, and performs no file
I/O.
"""

from __future__ import annotations

import math

DIM = 12
FORCES_DIM = 6
MAX_CODE = 15
TRAIN_SPLIT = "train"
REQUIRED_FIELDS = ("split", "group", "x", "gain")


def _parse_gain(value: object, label: str) -> int | float:
    if type(value) not in (int, float):
        raise ValueError(f"{label}.gain must be a finite int or float")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{label}.gain must be finite")
    return value


def _parse_row(row: object, idx: int) -> tuple[tuple[int, ...], str, int | float]:
    label = f"rows[{idx}]"
    if type(row) is not dict:
        raise ValueError(f"{label} must be a dict")
    missing = [field for field in REQUIRED_FIELDS if field not in row]
    if missing:
        raise ValueError(f"{label} missing required fields: {', '.join(missing)}")

    split = row["split"]
    if type(split) is not str or split != TRAIN_SPLIT:
        raise ValueError(f"{label}.split must be {TRAIN_SPLIT!r}")

    group = row["group"]
    if type(group) is not str or not group.strip():
        raise ValueError(f"{label}.group must be a non-empty string")

    vec = row["x"]
    if type(vec) is not list or len(vec) != DIM:
        raise ValueError(f"{label}.x must be a list of {DIM} ints in 0..{MAX_CODE}")
    for pos, code in enumerate(vec):
        if type(code) is not int or not (0 <= code <= MAX_CODE):
            raise ValueError(f"{label}.x[{pos}] must be an int in 0..{MAX_CODE}")

    gain = _parse_gain(row["gain"], label)
    return tuple(vec), group, gain


def _aggregate(
    items: list[tuple[tuple[int, ...], str, int | float]],
) -> dict[str, int]:
    buckets: dict[tuple[int, ...], list[tuple[str, int | float]]] = {}
    for key, group, gain in items:
        buckets.setdefault(key, []).append((group, gain))

    repeated = 0
    singletons = 0
    opposed = 0
    exposed = 0
    opposed_nonzero = 0
    for bucket in buckets.values():
        groups = {group for group, _ in bucket}
        if len(groups) >= 2:
            repeated += 1
        if len(bucket) == 1:
            singletons += 1
        pos_groups = {group for group, gain in bucket if gain > 0}
        neg_groups = {group for group, gain in bucket if gain < 0}
        if pos_groups and neg_groups and len(pos_groups | neg_groups) >= 2:
            opposed += 1
            exposed += len(bucket)
            opposed_nonzero += sum(gain != 0 for _, gain in bucket)

    return {
        "rows": len(items),
        "keys": len(buckets),
        "repeated": repeated,
        "singletons": singletons,
        "opposed": opposed,
        "exposed": exposed,
        "opposed_nonzero": opposed_nonzero,
    }


def summarize(rows: list[dict[str, object]]) -> dict[str, dict[str, int]]:
    """Aggregate training-split rows by visible forces (``x[:6]``) and full ``x``.

    Returns a dict with ``"forces"`` and ``"full"`` sections, each containing:
    ``rows``, ``keys``, ``repeated``, ``singletons``, ``opposed``, ``exposed``,
    and ``opposed_nonzero``. Extra keys on input dicts are ignored and inputs
    are never mutated. Raises ``ValueError`` on malformed input or non-train
    splits.
    """
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    parsed = [_parse_row(row, idx) for idx, row in enumerate(rows)]
    return {
        "forces": _aggregate([(vec[:FORCES_DIM], group, gain) for vec, group, gain in parsed]),
        "full": _aggregate(parsed),
    }
