"""Decompose simulated opportunity loss across production and two tactical steps.

Pure Python 3.11+ standard-library helper, in-memory only. Given independent
exercise rows containing the chosen three-segment path
``production_first_second`` and a non-empty mapping of legal paths to
long-horizon reference values, computes the equal-weight mean opportunity loss
total (A - D) and its sequential step decomposition:

- ``production``: A - B (overall best minus best after fixing production)
- ``first``: B - C (best with fixed production minus best after also fixing first)
- ``second``: C - D (best with fixed production and first minus picked value)

Post-hoc diagnostic decomposition only: makes no causal claim, performs no I/O,
never fills in missing legal paths, and never mutates inputs.
"""

from __future__ import annotations

import math

PRODUCTIONS: frozenset[str] = frozenset({"save", "worker", "army"})
POSTURES: frozenset[str] = frozenset({"attack", "protect", "regroup", "idle"})


def _parse_path(path: object, label: str) -> tuple[str, str, str]:
    if type(path) is not str:
        raise ValueError(f"{label} must be a path string 'production_first_second'")
    parts = path.split("_")
    if len(parts) != 3:
        raise ValueError(
            f"{label} ({path!r}) must have 3 segments 'production_first_second'"
        )
    production, first, second = parts
    if (
        production not in PRODUCTIONS
        or first not in POSTURES
        or second not in POSTURES
    ):
        raise ValueError(
            f"{label} ({path!r}) contains an invalid production or posture segment"
        )
    return production, first, second


def _parse_number(value: object, label: str) -> int | float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite int or float")
    try:
        finite = math.isfinite(value)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc
    if not finite:
        raise ValueError(f"{label} must be finite")
    return value


def _parse_row(
    row: object, idx: int
) -> tuple[tuple[str, str, str], dict[tuple[str, str, str], int | float]]:
    label = f"rows[{idx}]"
    if type(row) is not dict:
        raise ValueError(f"{label} must be a dict")
    for field in ("picked", "reference"):
        if field not in row:
            raise ValueError(f"{label} missing required field {field!r}")

    picked_key = _parse_path(row["picked"], f"{label}.picked")

    raw_reference = row["reference"]
    if type(raw_reference) is not dict or not raw_reference:
        raise ValueError(f"{label}.reference must be a non-empty dict")

    reference: dict[tuple[str, str, str], int | float] = {}
    for raw_path, raw_value in raw_reference.items():
        parsed_path = _parse_path(raw_path, f"{label}.reference key")
        reference[parsed_path] = _parse_number(
            raw_value, f"{label}.reference[{raw_path!r}]"
        )

    if picked_key not in reference:
        raise ValueError(
            f"{label}.picked ({row['picked']!r}) is not in {label}.reference"
        )

    return picked_key, reference


def _diff(high: int | float, low: int | float, label: str) -> float:
    if high < low:
        raise ValueError(f"{label} must be non-negative")
    try:
        delta = float(high - low)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc
    if not math.isfinite(delta):
        raise ValueError(f"{label} exceeds finite float range")
    if delta < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return 0.0 if delta == 0.0 else delta


def _mean(values: list[float], label: str) -> float:
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc
    mean = total / len(values)
    if not math.isfinite(mean):
        raise ValueError(f"{label} exceeds finite float range")
    if mean < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return 0.0 if mean == 0.0 else mean


def summarize(rows: list[dict[str, object]]) -> dict[str, int | float]:
    """Decompose per-opening opportunity loss into production, first, and second steps.

    Each element of ``rows`` is one independent exercise dict containing:
    - ``picked``: the chosen legal path ``production_first_second``.
    - ``reference``: a non-empty dict mapping each legal path in that opening
      to its finite numeric long-horizon reward (higher is better; ``bool`` is
      rejected). Legal subsets may differ across openings and missing paths are
      never filled in.

    Per row:
    - ``A`` = max reward over all legal paths in ``reference``
    - ``B`` = max reward over legal paths sharing ``picked``'s production
    - ``C`` = max reward over legal paths sharing ``picked``'s production and first posture
    - ``D`` = ``reference[picked]``

    Returns equal-weight means over rows and the count of optimal picks
    (``D == A``). Extra row keys are ignored and inputs are never mutated.
    This decomposition is a post-hoc diagnostic and makes no causal claim.
    """
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list of dicts")

    totals: list[float] = []
    productions: list[float] = []
    firsts: list[float] = []
    seconds: list[float] = []
    optimal = 0

    for idx, raw in enumerate(rows):
        picked, reference = _parse_row(raw, idx)
        p_pick, f_pick, _ = picked

        best_all = max(reference.values())
        best_prod = max(
            val for (prod, _, _), val in reference.items() if prod == p_pick
        )
        best_first = max(
            val
            for (prod, first, _), val in reference.items()
            if prod == p_pick and first == f_pick
        )
        picked_val = reference[picked]

        label = f"rows[{idx}]"
        totals.append(_diff(best_all, picked_val, f"{label}.total"))
        productions.append(_diff(best_all, best_prod, f"{label}.production"))
        firsts.append(_diff(best_prod, best_first, f"{label}.first"))
        seconds.append(_diff(best_first, picked_val, f"{label}.second"))
        if picked_val == best_all:
            optimal += 1

    return {
        "rows": len(rows),
        "total": _mean(totals, "total"),
        "production": _mean(productions, "production"),
        "first": _mean(firsts, "first"),
        "second": _mean(seconds, "second"),
        "optimal": optimal,
    }
