"""Per-second post-hoc audit separating housing pressure from real population blocks.

Pure standard library. ``summarize(rows)`` takes the per-second housing
diagnostics that each seat sampled about itself and summarises every seat
independently. It reads no game data, issues no orders and assumes nothing
about why a sample looks the way it does.

Input rows (``list[dict]``), every value a strict ``int`` (``bool`` rejected):

``seat``      1..8, rows of several seats may be interleaved.
``seconds``   >= 0 game seconds; strictly increasing within one seat.
``headroom``  ``housing-headroom``; may be negative.
``cap_left``  ``population-cap`` minus ``population``; may be negative.
``queued``    >= 0 units queued in production buildings.
``houses``    >= 0 finished houses.
``total``     >= ``houses``; houses including those under construction.
``wood``      >= 0 wood stockpile.
``can``       0/1 ``can-build house`` at the sample.
``attempts``  >= 0 cumulative primary placement attempts after entering the
              build-house need.
``failures``  0..``attempts`` cumulative entries where both placement tries
              failed.
``denied``    0..``failures`` cumulative failures whose need was entered with
              ``can`` = 0.

Boundaries:

* The first sample of a seat is its baseline. Only differences between
  adjacent samples of the same seat are used; nothing before the first or
  after the last sample is counted.
* An interval of exactly 1 second is an *observed second* classified by its
  left sample. Longer intervals are not interpolated; their whole length is
  reported as ``missing_seconds`` and they break any running streak. Hence
  ``observed_seconds + missing_seconds == span_seconds``.
* Each observed second falls into exactly one state:
  ``pop_cap``        ``cap_left <= 0`` (hard population limit, houses do not help);
  ``housing_short``  ``headroom <= 0`` and ``cap_left > 0`` (no housing room);
  ``queue_risk``     ``0 < headroom <= queued`` and ``cap_left > 0`` (queue
                     may soon exhaust housing, still training);
  ``clear``          everything else.
* Counter deltas (``attempts``, ``failures``, ``denied``) are summed over all
  adjacent pairs, gaps included, because the counters are cumulative; the
  share coming from gap intervals is repeated in ``gap_*``.
  ``other_failures = failures - denied``: failures entered while building was
  allowed. They are *not* proof of a pure placement problem (wood, builders
  or timing may differ), and no failure count is proof that production
  actually stalled; only the per-second states measure time without room.
* Rejected (``ValueError``): missing fields, non-int or bool values, values out
  of range, ``houses > total``, ``failures > attempts``, ``denied > failures``,
  any cumulative counter going backwards (an impossible negative increment)
  and duplicate or out-of-order ``seconds`` within a seat. Per-interval
  increments are not cross-checked: a failure may resolve one sample after
  its attempt, so only the cumulative ordering per row is enforced.
  ``TypeError`` for a non-list input or a non-mapping row. Extra keys are
  ignored.

Output: ``list[dict]`` sorted by seat, keys listed in ``OUTPUT_FIELDS``.
``longest_short_start`` is the first second of the earliest longest
``housing_short`` streak (``None`` when there is none) and
``longest_short_building_seconds`` counts its seconds with ``total > houses``.
"""

from __future__ import annotations

from collections.abc import Mapping

INPUT_FIELDS = (
    'seat', 'seconds', 'headroom', 'cap_left', 'queued', 'houses', 'total',
    'wood', 'can', 'attempts', 'failures', 'denied',
)
NON_NEGATIVE = (
    'seconds', 'queued', 'houses', 'total', 'wood', 'attempts', 'failures', 'denied',
)
COUNTERS = ('attempts', 'failures', 'denied')
STATES = ('clear', 'queue_risk', 'housing_short', 'pop_cap')

OUTPUT_FIELDS = (
    'seat', 'samples', 'first_seconds', 'last_seconds', 'span_seconds',
    'observed_seconds', 'missing_seconds', 'gaps',
    'clear_seconds', 'queue_risk_seconds', 'housing_short_seconds', 'pop_cap_seconds',
    'short_building_seconds', 'short_can_build_seconds', 'short_cannot_build_seconds',
    'longest_short_seconds', 'longest_short_start', 'longest_short_building_seconds',
    'can_build_seconds', 'cannot_build_seconds',
    'attempts', 'failures', 'denied', 'other_failures',
    'gap_attempts', 'gap_failures', 'gap_denied',
)


def state(row: Mapping[str, int]) -> str:
    """Classify one sample into exactly one of ``STATES``."""
    if row['cap_left'] <= 0:
        return 'pop_cap'
    if row['headroom'] <= 0:
        return 'housing_short'
    if row['headroom'] <= row['queued']:
        return 'queue_risk'
    return 'clear'


def _validate(row: object, idx: int) -> dict[str, int]:
    if not isinstance(row, Mapping):
        raise TypeError(f'rows[{idx}] must be a mapping')
    out: dict[str, int] = {}
    for key in INPUT_FIELDS:
        if key not in row:
            raise ValueError(f'rows[{idx}] missing {key}')
        value = row[key]
        if type(value) is not int:
            raise ValueError(f'rows[{idx}].{key} must be a strict int')
        out[key] = value
    if not 1 <= out['seat'] <= 8:
        raise ValueError(f'rows[{idx}].seat must be 1..8')
    for key in NON_NEGATIVE:
        if out[key] < 0:
            raise ValueError(f'rows[{idx}].{key} must be >= 0')
    if out['can'] not in (0, 1):
        raise ValueError(f'rows[{idx}].can must be 0 or 1')
    if out['houses'] > out['total']:
        raise ValueError(f'rows[{idx}] houses exceeds total')
    if out['failures'] > out['attempts']:
        raise ValueError(f'rows[{idx}] failures exceeds attempts')
    if out['denied'] > out['failures']:
        raise ValueError(f'rows[{idx}] denied exceeds failures')
    return out


def _blank(seat: int, first: Mapping[str, int]) -> dict[str, object]:
    out: dict[str, object] = dict.fromkeys(OUTPUT_FIELDS, 0)
    out['seat'] = seat
    out['samples'] = 1
    out['first_seconds'] = first['seconds']
    out['last_seconds'] = first['seconds']
    out['longest_short_start'] = None
    return out


def _seat_summary(seat: int, rows: list[tuple[int, dict[str, int]]]) -> dict[str, object]:
    out = _blank(seat, rows[0][1])
    run_len = run_start = run_building = 0
    for (_, left), (idx, right) in zip(rows, rows[1:]):
        dt = right['seconds'] - left['seconds']
        if dt <= 0:
            raise ValueError(f'rows[{idx}] seconds not increasing for seat {seat}')
        delta = {key: right[key] - left[key] for key in COUNTERS}
        for key in COUNTERS:
            if delta[key] < 0:
                raise ValueError(f'rows[{idx}] {key} went backwards for seat {seat}')
        for key in COUNTERS:
            out[key] += delta[key]
        out['samples'] += 1
        out['last_seconds'] = right['seconds']
        if dt > 1:
            out['missing_seconds'] += dt
            out['gaps'] += 1
            for key in COUNTERS:
                out[f'gap_{key}'] += delta[key]
            run_len = run_building = 0
            continue
        out['observed_seconds'] += 1
        kind = state(left)
        out[f'{kind}_seconds'] += 1
        out['can_build_seconds' if left['can'] else 'cannot_build_seconds'] += 1
        if kind != 'housing_short':
            run_len = run_building = 0
            continue
        building = int(left['total'] > left['houses'])
        out['short_building_seconds'] += building
        out['short_can_build_seconds' if left['can'] else 'short_cannot_build_seconds'] += 1
        if run_len == 0:
            run_start = left['seconds']
        run_len += 1
        run_building += building
        if run_len > out['longest_short_seconds']:
            out['longest_short_seconds'] = run_len
            out['longest_short_start'] = run_start
            out['longest_short_building_seconds'] = run_building
    out['span_seconds'] = out['last_seconds'] - out['first_seconds']
    out['other_failures'] = out['failures'] - out['denied']
    return out


def summarize(rows: list[Mapping[str, int]]) -> list[dict[str, object]]:
    """Summarise per-second housing samples independently for each seat."""
    if not isinstance(rows, (list, tuple)):
        raise TypeError('rows must be a list of row mappings')
    by_seat: dict[int, list[tuple[int, dict[str, int]]]] = {}
    for idx, raw in enumerate(rows):
        row = _validate(raw, idx)
        by_seat.setdefault(row['seat'], []).append((idx, row))
    return [_seat_summary(seat, by_seat[seat]) for seat in sorted(by_seat)]
