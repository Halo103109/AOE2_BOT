"""Summarize visible ranged encounters near buildings within a closed time window.
Consumes verified single-seat dicts from net_raid_wire.split and net_arc_wire.split.
Splits by (fx, fy), never infers casualty attribution, and never triggers training or orders.
"""
from __future__ import annotations
from collections import defaultdict
from collections.abc import Iterable, Mapping
from tools import net_arc_wire

SCHEMA = 'ab.tower.window.v1'
BARRIERS = ('flags', 'mode', 'open')
_S_INTS = ('seat', 'seconds', 'kind', 'serial', 'group', 'n', 'upgrade', 'fort', 'reach', 'distance', 'fx', 'fy')
_P_INTS = ('seat', 'serial', 'group', 'phase')
_B_INTS = ('flag_a', 'flag_b', 'flag_c', 'group_mode', 'order_mode')


def _ints(row: Mapping[str, object], fields: tuple[str, ...]) -> None:
    if any(type(row.get(f)) is not int for f in fields):
        raise ValueError('expected strict int fields')


def _rows(items: object, name: str) -> list[Mapping[str, object]]:
    if isinstance(items, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(items, Iterable):
        raise TypeError(f'{name} must be an iterable of dicts')
    rows = list(items)
    if any(not isinstance(r, Mapping) for r in rows):
        raise TypeError(f'{name} items must be dicts')
    return rows


def _phase_stats(keys: set[tuple[int, int, int]], phases: list[Mapping[str, object]]) -> dict[str, object]:
    p2, p3, p4 = {}, set(), set()
    for r in phases:
        key = (r['seat'], r['serial'], r['group'])
        if key not in keys:
            continue
        stage = r['phase']
        if stage == 2:
            _ints(r, _B_INTS)
            reason = net_arc_wire.barrier(r)
            if p2.setdefault(key, reason) != reason:
                raise ValueError('conflicting phase 2 barrier')
        elif stage == 3:
            p3.add(key)
        elif stage == 4:
            p4.add(key)
    barriers = dict.fromkeys(BARRIERS, 0)
    for reason in p2.values():
        barriers[reason] += 1
    return {'keys': len(keys), 'phase2': len(p2), 'barriers': barriers, 'phase3': len(p3), 'phase4': len(p4)}


def _site(fx: int, fy: int, rows: list[Mapping[str, object]], phases: list[Mapping[str, object]]) -> dict[str, object]:
    ordered = sorted(rows, key=lambda r: (r['seconds'], r['serial'], r.get('events', 0)))
    first, last, closest = ordered[0], ordered[-1], min(ordered, key=lambda r: r['distance'])
    keys = {(r['seat'], r['serial'], r['group']) for r in ordered}
    return {'fx': fx, 'fy': fy, 'samples': len(ordered),
            'center_in_range': sum(r['distance'] <= r['reach'] for r in ordered),
            'reach': sorted({r['reach'] for r in ordered}),
            'first_seconds': first['seconds'], 'first_n': first['n'],
            'last_seconds': last['seconds'], 'last_n': last['n'],
            'min_distance': closest['distance'], 'min_distance_seconds': closest['seconds'],
            'phases': _phase_stats(keys, phases)}


def summarize(samples, phases, *, start, stop, group, fort, upgrade) -> dict[str, object]:
    """Summarize visible kind=1 encounters per building (fx, fy) in [start, stop]."""
    if any(type(v) is not int for v in (start, stop, group, fort, upgrade)) or start < 0 or stop < start:
        raise ValueError('invalid window or filter parameters')
    sample_rows, phase_rows = _rows(samples, 'samples'), _rows(phases, 'phases')
    seats, matched, by_site = set(), [], defaultdict(list)
    for r in sample_rows:
        _ints(r, _S_INTS)
        if (not 1 <= r['seat'] <= 8 or r['seconds'] < 0 or r['kind'] not in (0, 1, 2)
                or any(k in r and type(r[k]) is not int for k in ('events', 'visible'))):
            raise ValueError('invalid pursuit row')
        seats.add(r['seat'])
        if (r['kind'] == 1 and r.get('visible') == 1 and start <= r['seconds'] <= stop
                and (r['group'], r['fort'], r['upgrade']) == (group, fort, upgrade)
                and r['reach'] > 0 and min(r['distance'], r['fx'], r['fy']) >= 0):
            matched.append(r)
            by_site[(r['fx'], r['fy'])].append(r)
    for r in phase_rows:
        _ints(r, _P_INTS)
        if (not 1 <= r['seat'] <= 8 or r['phase'] not in range(5)
                or ('kind' in r and (type(r['kind']) is not int or r['kind'] != r['phase']))
                or ('seconds' in r and (type(r['seconds']) is not int or r['seconds'] < 0))):
            raise ValueError('invalid arc phase row')
        seats.add(r['seat'])
    if len(seats) > 1:
        raise ValueError('mixed seats are not allowed')
    return {'schema': SCHEMA, 'seat': next(iter(seats)) if seats else None,
            'window': {'start': start, 'stop': stop}, 'filter': {'group': group, 'fort': fort, 'upgrade': upgrade},
            'samples': len(matched), 'center_in_range': sum(r['distance'] <= r['reach'] for r in matched),
            'phases': _phase_stats({(r['seat'], r['serial'], r['group']) for r in matched}, phase_rows),
            'sites': [_site(fx, fy, rows, phase_rows) for (fx, fy), rows in sorted(by_site.items())],
            'distance_units': 'hundredths_of_tile', 'casualty_attribution': False, 'acted': False}
