"""Independent diagnostic audit of native withdrawal waypoints and bearings.

Consumes raw AB-NetI arc observation rows (as validated by net_arc_wire.summarize)
and AB-NetF/G encounter rows (from net_raid_wire.split) without requiring a model.
Diagnostic only: reads no game data, issues no orders, and never assumes that a
candidate rally point or retreat timer proves actual unit movement.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from math import hypot

from tools import net_arc_wire, net_escape_window

SCHEMA = 'ab.return.audit.v1'
MIN_LEG = net_escape_window.MIN_LEG
LIMIT = net_escape_window.LIMIT
MIN_FORT_DISTANCE = 350
MAX_FORT_DISTANCE = 1050

EXCLUSIVE_KEYS = (
    'invalid',
    'inconsistent',
    'short',
    'direction',
    'multiple',
    'already_native',
    'unstarted',
    'stale',
    'retreat_mode',
    'safe',
)
UNSTARTED_KEYS = ('no_entry', 'flags', 'mode', 'open')
DIRECTION_KEYS = ('away', 'side', 'toward', 'unknown', 'invalid')
POSITION_KEYS = ('away', 'direction', 'short', 'inconsistent', 'invalid')
CROSSCHECK_KEYS = ('match', 'conservative_boundary', 'mismatch')

_ARC_REQUIRED = (
    'seat', 'seconds', 'kind', 'serial', 'group', 'events', 'phase',
    'order_mode', 'group_mode', 'ack', 'flag_a', 'flag_b', 'flag_c', 'px', 'py',
)
_ARC_COUNTERS = ('entered', 'checked', 'timers', 'scored')
_ENC_BASE = ('seat', 'seconds', 'kind', 'serial', 'group', 'events')
_ENC_GEOM = ('gx', 'gy', 'fx', 'fy', 'distance')


def _strict_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise ValueError(f'{label} must be a strict int')
    return value


def _as_rows(items: object, label: str) -> list[Mapping[str, object]]:
    if isinstance(items, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(items, Iterable):
        raise TypeError(f'{label} must be an iterable of row mappings')
    rows = list(items)
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f'{label}[{idx}] must be a mapping')
    return rows


def _blank_stage(*, include_k3_diff: bool = False) -> dict[str, object]:
    out: dict[str, object] = {
        'count': 0,
        'changed': 0,
        'unchanged': 0,
        'directions': dict.fromkeys(DIRECTION_KEYS, 0),
        'position': dict.fromkeys(POSITION_KEYS, 0),
        'crosscheck': dict.fromkeys(CROSSCHECK_KEYS, 0),
    }
    if include_k3_diff:
        out['changed_from_k3'] = 0
    return out


def _blank_seat() -> dict[str, object]:
    return {
        'groups': 0,
        'exclusive': dict.fromkeys(EXCLUSIVE_KEYS, 0),
        'unstarted_breakdown': dict.fromkeys(UNSTARTED_KEYS, 0),
        'stages': {
            'k3': _blank_stage(),
            'k4': _blank_stage(include_k3_diff=True),
        },
    }


def evaluate_point(
    gx: int,
    gy: int,
    fx: int,
    fy: int,
    fort_distance: int,
    px: int,
    py: int,
) -> dict[str, object]:
    """Evaluate a candidate rally point relative to (gx, gy) and away from (fx, fy).

    All coordinates and returned distances are in hundredths of a tile.
    Cross-checks against tools.net_escape_window.position, permitting conservative
    rejections on the 60-degree integer cone boundary.
    """
    for name, val in (
        ('gx', gx), ('gy', gy), ('fx', fx), ('fy', fy),
        ('fort_distance', fort_distance), ('px', px), ('py', py),
    ):
        _strict_int(val, name)

    pos = net_escape_window.position(gx, gy, fx, fy, fort_distance, px, py)
    coords_valid = all(0 <= v <= LIMIT for v in (gx, gy, fx, fy, px, py))

    ax, ay = gx - fx, gy - fy
    wx, wy = px - gx, py - gy
    away_len = hypot(ax, ay)
    leg_len = hypot(wx, wy)

    if not coords_valid:
        distance: int | None = None
        cosine: float | None = None
        direction = 'invalid'
    else:
        distance = round(leg_len)
        norm_sq = (ax * ax + ay * ay) * (wx * wx + wy * wy)
        if norm_sq == 0:
            cosine = None
            direction = 'unknown'
        else:
            dot = ax * wx + ay * wy
            cosine = max(-1.0, min(1.0, dot / (away_len * leg_len)))
            if dot > 0 and 4 * dot * dot >= norm_sq:
                direction = 'away'
            elif dot < 0 and 4 * dot * dot >= norm_sq:
                direction = 'toward'
            else:
                direction = 'side'

    in_range = coords_valid and MIN_FORT_DISTANCE <= fort_distance <= MAX_FORT_DISTANCE
    geom_ok = (
        in_range
        and max(abs(ax), abs(ay)) <= MAX_FORT_DISTANCE + 1
        and abs(fort_distance - away_len) <= 1
    )

    if pos == 'invalid':
        crosscheck = 'match' if not in_range else 'mismatch'
    elif pos == 'inconsistent':
        crosscheck = 'match' if (in_range and not geom_ok) else 'mismatch'
    elif pos == 'short':
        crosscheck = 'match' if (geom_ok and distance is not None and distance < MIN_LEG) else 'mismatch'
    elif pos == 'away':
        crosscheck = (
            'match'
            if (geom_ok and distance is not None and distance >= MIN_LEG and direction == 'away')
            else 'mismatch'
        )
    elif pos == 'direction':
        if geom_ok and distance is not None and distance >= MIN_LEG:
            if direction in ('side', 'toward'):
                crosscheck = 'match'
            elif direction == 'away':
                crosscheck = 'conservative_boundary'
            else:
                crosscheck = 'mismatch'
        else:
            crosscheck = 'mismatch'
    else:
        crosscheck = 'mismatch'

    return {
        'distance': distance,
        'cosine': cosine,
        'direction': direction,
        'position': pos,
        'crosscheck': crosscheck,
    }


def _record_stage(bucket: dict[str, object], info: dict[str, object]) -> None:
    bucket['count'] = int(bucket['count']) + 1
    if info['changed']:
        bucket['changed'] = int(bucket['changed']) + 1
    else:
        bucket['unchanged'] = int(bucket['unchanged']) + 1
    if 'changed_from_k3' in bucket and info.get('changed_from_k3'):
        bucket['changed_from_k3'] = int(bucket['changed_from_k3']) + 1
    directions = bucket['directions']
    positions = bucket['position']
    crosschecks = bucket['crosscheck']
    assert isinstance(directions, dict) and isinstance(positions, dict) and isinstance(crosschecks, dict)
    directions[str(info['direction'])] += 1
    positions[str(info['position'])] += 1
    crosschecks[str(info['crosscheck'])] += 1


def summarize(
    arcs: Iterable[Mapping[str, object]],
    encounters: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Audit candidate withdrawal waypoints from k=1 (last) to k=3 and k=4.

    Groups records by (seat, serial, group) and links k=1 rows to encounters by
    (seat, events). Does not require a model and performs no I/O or commands.
    """
    arc_rows = _as_rows(arcs, 'arcs')
    enc_rows = _as_rows(encounters, 'encounters')

    enc_by_event: dict[tuple[int, int], dict[str, int]] = {}
    enc_scans: Counter[tuple[int, int, int]] = Counter()
    enc_last: dict[int, tuple[int, int, int]] = {}
    enc_probe_seen: set[int] = set()

    for idx, raw in enumerate(enc_rows):
        try:
            parsed = {f: _strict_int(raw[f], f'encounters[{idx}].{f}') for f in _ENC_BASE}
        except KeyError as exc:
            raise ValueError(f'encounters[{idx}]: missing field {exc.args[0]}') from exc
        seat = parsed['seat']
        seconds = parsed['seconds']
        kind = parsed['kind']
        serial = parsed['serial']
        group = parsed['group']
        events = parsed['events']
        if not 1 <= seat <= 8 or seconds < 0 or kind not in (0, 1, 2) or events < 0:
            raise ValueError(f'encounters[{idx}]: invalid header values')
        if kind == 0:
            if seat in enc_last or seat in enc_probe_seen:
                raise ValueError(f'encounters[{idx}]: duplicate or misplaced probe for seat {seat}')
            enc_probe_seen.add(seat)
            enc_last[seat] = (seconds, serial, events)
            continue
        prev = enc_last.get(seat)
        if prev is not None and (seconds < prev[0] or serial < prev[1] or events < prev[2]):
            raise ValueError(f'encounters[{idx}]: non-monotonic chronology for seat {seat}')
        enc_last[seat] = (seconds, serial, events)
        try:
            for f in _ENC_GEOM:
                parsed[f] = _strict_int(raw[f], f'encounters[{idx}].{f}')
        except KeyError as exc:
            raise ValueError(f'encounters[{idx}]: missing geometry field {exc.args[0]}') from exc
        event_key = (seat, events)
        if event_key in enc_by_event:
            raise ValueError(f'encounters[{idx}]: duplicate event {events} for seat {seat}')
        enc_by_event[event_key] = parsed
        enc_scans[(seat, serial, group)] += 1

    groups: dict[tuple[int, int, int], dict[str, object]] = {}
    stage_of: dict[tuple[int, int, int], int] = {}
    seen_k1_events: set[tuple[int, int]] = set()
    arc_last: dict[int, tuple[int, int, int]] = {}
    arc_counters_last: dict[int, dict[str, int]] = {}
    arc_probe_seen: set[int] = set()
    seats_seen: set[int] = set()

    for idx, raw in enumerate(arc_rows):
        try:
            parsed = {f: _strict_int(raw[f], f'arcs[{idx}].{f}') for f in _ARC_REQUIRED}
        except KeyError as exc:
            raise ValueError(f'arcs[{idx}]: missing field {exc.args[0]}') from exc
        seat = parsed['seat']
        seconds = parsed['seconds']
        kind = parsed['kind']
        serial = parsed['serial']
        group = parsed['group']
        events = parsed['events']
        if (
            not 1 <= seat <= 8
            or seconds < 0
            or kind not in (0, 1, 2, 3, 4)
            or events < 0
            or parsed['phase'] != kind
            or parsed['ack'] != 2
        ):
            raise ValueError(f'arcs[{idx}]: invalid arc header, phase, or ack')

        prev_counters = arc_counters_last.setdefault(seat, {})
        for cname in _ARC_COUNTERS:
            if cname in raw:
                cval = _strict_int(raw[cname], f'arcs[{idx}].{cname}')
                if cval < 0 or (cname in prev_counters and cval < prev_counters[cname]):
                    raise ValueError(f'arcs[{idx}]: invalid or decreasing counter {cname} for seat {seat}')
                prev_counters[cname] = cval

        seats_seen.add(seat)
        if kind == 0:
            if seat in arc_last or seat in arc_probe_seen:
                raise ValueError(f'arcs[{idx}]: duplicate or misplaced probe for seat {seat}')
            arc_probe_seen.add(seat)
            arc_last[seat] = (seconds, serial, events)
            continue

        prev = arc_last.get(seat)
        if prev is not None and (seconds < prev[0] or serial < prev[1] or events < prev[2]):
            raise ValueError(f'arcs[{idx}]: non-monotonic chronology for seat {seat}')
        arc_last[seat] = (seconds, serial, events)

        key = (seat, serial, group)
        if kind == 1:
            if stage_of.get(key, 0) >= 2:
                raise ValueError(f'arcs[{idx}]: kind=1 after retreat stage for {key}')
            event_key = (seat, events)
            if event_key in seen_k1_events:
                raise ValueError(f'arcs[{idx}]: duplicate k=1 event {events} for seat {seat}')
            enc = enc_by_event.get(event_key)
            if enc is None or enc['kind'] != 1:
                raise ValueError(f'arcs[{idx}]: missing or non-scored encounter for seat {seat} event {events}')
            if (enc['seconds'], enc['serial'], enc['group']) != (seconds, serial, group):
                raise ValueError(f'arcs[{idx}]: encounter metadata mismatch for seat {seat} event {events}')
            seen_k1_events.add(event_key)
            entry = groups.setdefault(key, {'k1': []})
            k1_list = entry['k1']
            assert isinstance(k1_list, list)
            k1_list.append((parsed, enc))
            stage_of[key] = 1
        else:
            prev_stage = stage_of.get(key)
            if prev_stage is None or prev_stage != kind - 1:
                raise ValueError(
                    f'arcs[{idx}]: missing, skipped, or repeated stage before kind={kind} for {key}'
                )
            groups[key][kind] = parsed
            stage_of[key] = kind

    seats = sorted(seats_seen)
    exclusive = dict.fromkeys(EXCLUSIVE_KEYS, 0)
    unstarted_breakdown = dict.fromkeys(UNSTARTED_KEYS, 0)
    stages_summary: dict[str, dict[str, object]] = {
        'k3': _blank_stage(),
        'k4': _blank_stage(include_k3_diff=True),
    }
    by_seat: dict[int, dict[str, object]] = {seat: _blank_seat() for seat in seats}
    records: list[dict[str, object]] = []

    for key in sorted(groups):
        seat, serial, group = key
        entry = groups[key]
        k1_list = entry['k1']
        assert isinstance(k1_list, list)
        last_k1, last_enc = k1_list[-1]
        s2 = entry.get(2)
        s3 = entry.get(3)
        s4 = entry.get(4)
        assert s2 is None or isinstance(s2, dict)
        assert s3 is None or isinstance(s3, dict)
        assert s4 is None or isinstance(s4, dict)

        seat_bucket = by_seat[seat]
        seat_bucket['groups'] = int(seat_bucket['groups']) + 1
        seat_stages = seat_bucket['stages']
        assert isinstance(seat_stages, dict)

        barrier_name = net_arc_wire.barrier(s2) if s2 is not None else None
        k1_pt = (last_k1['px'], last_k1['py'])

        k3_info: dict[str, object] | None = None
        if s3 is not None:
            geom3 = evaluate_point(
                last_enc['gx'], last_enc['gy'], last_enc['fx'], last_enc['fy'],
                last_enc['distance'], s3['px'], s3['py'],
            )
            k3_info = {
                'events': s3['events'],
                'seconds': s3['seconds'],
                'point': [s3['px'], s3['py']],
                'changed': (s3['px'], s3['py']) != k1_pt,
                **geom3,
            }
            _record_stage(stages_summary['k3'], k3_info)
            _record_stage(seat_stages['k3'], k3_info)

        k4_info: dict[str, object] | None = None
        if s4 is not None:
            assert s3 is not None
            geom4 = evaluate_point(
                last_enc['gx'], last_enc['gy'], last_enc['fx'], last_enc['fy'],
                last_enc['distance'], s4['px'], s4['py'],
            )
            k4_info = {
                'events': s4['events'],
                'seconds': s4['seconds'],
                'point': [s4['px'], s4['py']],
                'changed': (s4['px'], s4['py']) != k1_pt,
                'changed_from_k3': (s4['px'], s4['py']) != (s3['px'], s3['py']),
                **geom4,
            }
            _record_stage(stages_summary['k4'], k4_info)
            _record_stage(seat_stages['k4'], k4_info)

        enc_count = enc_scans[key]
        if len(k1_list) > 1 or enc_count > 1:
            status = 'multiple'
        elif s3 is None:
            status = 'unstarted'
            sub = 'no_entry' if s2 is None else str(barrier_name)
            unstarted_breakdown[sub] += 1
            seat_unstarted = seat_bucket['unstarted_breakdown']
            assert isinstance(seat_unstarted, dict)
            seat_unstarted[sub] += 1
        elif s4 is not None:
            status = 'already_native'
        elif s3['seconds'] != last_k1['seconds'] or s3['events'] != last_k1['events']:
            status = 'stale'
        elif s3['order_mode'] == 5:
            status = 'retreat_mode'
        else:
            assert k3_info is not None
            pos = str(k3_info['position'])
            status = 'safe' if pos == 'away' else pos

        exclusive[status] += 1
        seat_exclusive = seat_bucket['exclusive']
        assert isinstance(seat_exclusive, dict)
        seat_exclusive[status] += 1

        stages_seen = [1]
        if s2 is not None:
            stages_seen.append(2)
        if s3 is not None:
            stages_seen.append(3)
        if s4 is not None:
            stages_seen.append(4)

        records.append({
            'seat': seat,
            'serial': serial,
            'group': group,
            'events': last_k1['events'],
            'seconds': last_k1['seconds'],
            'k1_count': len(k1_list),
            'encounter_count': enc_count,
            'stages_seen': stages_seen,
            'k1_point': [last_k1['px'], last_k1['py']],
            'group_pos': [last_enc['gx'], last_enc['gy']],
            'fort_pos': [last_enc['fx'], last_enc['fy']],
            'fort_distance': last_enc['distance'],
            'status': status,
            'barrier': barrier_name,
            'k3': k3_info,
            'k4': k4_info,
        })

    total_groups = len(records)
    if sum(exclusive.values()) != total_groups or sum(unstarted_breakdown.values()) != exclusive['unstarted']:
        raise RuntimeError('internal accounting mismatch')

    return {
        'schema': SCHEMA,
        'acted': False,
        'assumes_movement': False,
        'seats': seats,
        'groups': total_groups,
        'exclusive': exclusive,
        'unstarted_breakdown': unstarted_breakdown,
        'stages': stages_summary,
        'by_seat': by_seat,
        'records': records,
    }
