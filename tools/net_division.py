"""Audit live AoE2 PER resource binning against integer division rules.

Compares observed auxiliary inputs ``x[6..8]`` in ``tools.net_dual_wire.audit``
rows (only ``frame["kind"] == 2`` and ``row["ack"] == 2``) against clamped
``[0, 15]`` integer division of non-negative ``raw[0..2]`` by ``(10, 10, 15)``
under ``floor``, ``half_up``, and ``even`` (nearest, ties to even), and checks
the remaining 9 inputs against ``tools.net_choice_facts.derive``.

Pure in-memory, Python 3.11 standard library only; independent of base-AI
rules, orders, and local files.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from tools import net_choice_facts, net_decode

_CAP = 15
_X_LEN = 12
_RAW_LEN = 15
_ZERO_X = (0,) * _X_LEN
_DIVISORS = (10, 10, 15)
_RESOURCE_OFFSET = 6
_OTHER_INDICES = (0, 1, 2, 3, 4, 5, 9, 10, 11)


def _require_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be an int")
    return value


def _validate_x(value: object, label: str) -> list[int] | tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple")
    if len(value) != _X_LEN:
        raise ValueError(f"{label} must have length {_X_LEN}, got {len(value)}")
    for idx, item in enumerate(value):
        if type(item) is not int:
            raise TypeError(f"{label}[{idx}] must be an int")
        if item < 0 or item > _CAP:
            raise ValueError(f"{label}[{idx}] out of range [0, {_CAP}]: {item}")
    return value


def _bins(raw_val: int, divisor: int) -> tuple[int, int, int, bool, bool, bool]:
    """Return (floor, half_up, even, unsaturated, is_tie, lower_even) for raw_val >= 0."""
    q, r = divmod(raw_val, divisor)
    two_r = 2 * r
    floor_val = _CAP if q > _CAP else q
    up_val = _CAP if q + 1 > _CAP else q + 1
    half_up_val = up_val if two_r >= divisor else floor_val
    if two_r > divisor:
        even_val = up_val
    elif two_r < divisor:
        even_val = floor_val
    else:
        even_val = up_val if (q & 1) else floor_val

    unsaturated = floor_val < up_val
    is_tie = unsaturated and two_r == divisor
    lower_even = is_tie and (q & 1) == 0
    return floor_val, half_up_val, even_val, unsaturated, is_tie, lower_even


def _new_seat(seat: int, has_aux: bool) -> dict[str, object]:
    return {
        "seat": seat,
        "calls": 0,
        "invalid": 0,
        "other_mismatches": 0,
        "floor": 0,
        "half_up": 0,
        "even": 0,
        "columns": [
            {
                "divisor": divisor,
                "unsaturated": 0,
                "ties": 0,
                "ties_lower_even": 0,
                "ties_lower_odd": 0,
                "floor": 0,
                "half_up": 0,
                "even": 0,
            }
            for divisor in _DIVISORS
        ],
        "changed": 0 if has_aux else None,
    }


def summarize(
    rows: Iterable[Mapping[str, object]],
    aux: object | None = None,
) -> list[dict[str, object]]:
    """Summarize per-seat resource binning and non-resource drift from audit rows.

    Reads only ``frame["kind"] == 2`` with ``row["ack"] == 2`` and returns one
    summary dict per seat sorted ascending by ``seat``.

    For each seat:
        - ``calls`` counts evaluated rows with non-negative ``raw[0..2]``.
        - ``invalid`` counts rows skipped because any of ``raw[0..2]`` is negative.
        - ``other_mismatches`` counts evaluated rows where at least one of the 9
          non-resource entries of ``row["x"]`` differs from ``net_choice_facts.derive``.
        - ``floor``, ``half_up``, ``even`` count evaluated rows where at least one
          of ``row["x"][6..8]`` differs from the corresponding clamped division rule.
        - ``columns`` holds three dicts for ``raw[0..2]`` (divisors 10, 10, 15)
          with ``divisor``, ``unsaturated``, ``ties``, ``ties_lower_even``,
          ``ties_lower_odd``, and per-column mismatch counts ``floor``,
          ``half_up``, ``even``. Saturated values (where clamping collapses floor
          and ceil to 15) are excluded from ``unsaturated`` and ``ties``.
        - ``changed`` is ``None`` when ``aux is None``; otherwise the count of
          evaluated rows where replacing only ``row["x"][6..8]`` with the floor
          bins changes ``scores[3] > scores[2]`` under ``net_decode.score(aux, ...)``.
    """
    if (
        isinstance(rows, (str, bytes, bytearray, memoryview, Mapping))
        or not isinstance(rows, Iterable)
    ):
        raise TypeError("rows must be an iterable of audit row dicts")

    has_aux = aux is not None
    if has_aux:
        net_decode.score(aux, _ZERO_X)

    by_seat: dict[int, dict[str, object]] = {}

    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"rows[{idx}] must be a mapping")
        if "frame" not in row or "ack" not in row:
            raise ValueError(f"rows[{idx}] missing required 'frame' or 'ack' key")

        frame = row["frame"]
        if not isinstance(frame, Mapping):
            raise TypeError(f"rows[{idx}]['frame'] must be a mapping")
        if "kind" not in frame or "seat" not in frame or "x" not in frame:
            raise ValueError(f"rows[{idx}]['frame'] missing required key")

        kind = _require_int(frame["kind"], f"rows[{idx}]['frame']['kind']")
        ack = _require_int(row["ack"], f"rows[{idx}]['ack']")
        if kind != 2 or ack != 2:
            continue

        if "x" not in row or "raw" not in row:
            raise ValueError(f"rows[{idx}] missing required 'x' or 'raw' key")

        seat = _require_int(frame["seat"], f"rows[{idx}]['frame']['seat']")
        if seat < 1:
            raise ValueError(f"rows[{idx}]['frame']['seat'] must be >= 1, got {seat}")

        aux_x = _validate_x(row["x"], f"rows[{idx}]['x']")
        derived = net_choice_facts.derive(frame["x"], row["raw"])
        raw = row["raw"]

        state = by_seat.get(seat)
        if state is None:
            state = _new_seat(seat, has_aux)
            by_seat[seat] = state

        if raw[0] < 0 or raw[1] < 0 or raw[2] < 0:
            state["invalid"] += 1
            continue

        state["calls"] += 1
        derived_x = derived["x"]
        if any(aux_x[i] != derived_x[i] for i in _OTHER_INDICES):
            state["other_mismatches"] += 1

        columns = state["columns"]
        floor_bins = [0, 0, 0]
        floor_diff = False
        half_up_diff = False
        even_diff = False

        for col_idx, divisor in enumerate(_DIVISORS):
            f_val, hu_val, ev_val, unsat, is_tie, lower_even = _bins(
                raw[col_idx], divisor
            )
            floor_bins[col_idx] = f_val
            col = columns[col_idx]
            if unsat:
                col["unsaturated"] += 1
            if is_tie:
                col["ties"] += 1
                if lower_even:
                    col["ties_lower_even"] += 1
                else:
                    col["ties_lower_odd"] += 1

            obs = aux_x[_RESOURCE_OFFSET + col_idx]
            if obs != f_val:
                col["floor"] += 1
                floor_diff = True
            if obs != hu_val:
                col["half_up"] += 1
                half_up_diff = True
            if obs != ev_val:
                col["even"] += 1
                even_diff = True

        if floor_diff:
            state["floor"] += 1
        if half_up_diff:
            state["half_up"] += 1
        if even_diff:
            state["even"] += 1

        if has_aux and floor_diff:
            floor_x = [
                *aux_x[:_RESOURCE_OFFSET],
                *floor_bins,
                *aux_x[_RESOURCE_OFFSET + 3 :],
            ]
            actual_scores = net_decode.score(aux, aux_x)
            floor_scores = net_decode.score(aux, floor_x)
            if (actual_scores[3] > actual_scores[2]) != (
                floor_scores[3] > floor_scores[2]
            ):
                state["changed"] += 1

    return [by_seat[seat] for seat in sorted(by_seat)]
