"""Evidence available without replay: synchronized self-observations, never a global G export."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isclose

from training.loop import observation, representation as rep
from training.loop.protocol import require
from training.referee_data import outcome, sampling, schema

# Scale factors of the *current* frame at the end of observation.history.
SCALES = dict(pop=200, workers=100, army=60, age=4, techs=30, **dict.fromkeys(schema.RESOURCES, 1000))
MAPS = ('land', 'own_workers', 'own_army', 'own_buildings')


@dataclass
class Parent:
    job: dict
    summary: dict
    hz: int
    end: int
    starts: tuple
    observations: dict


def _read(row):
    tick, hz, state = row['tick'], row['hz'], row['state']
    current = dict(zip(observation.FIELDS, row['x'][-len(observation.FIELDS):], strict=True))
    require(current['observed'] == 1 and all(current[k] >= 0 for k in SCALES), 'missing or negative observation')
    ctx = rep.TABLES['context']
    values = state['tables']['context'][0][0]
    for k, value in [('seconds', tick/hz), ('hz', hz), ('population', current['pop']*200), ('age', current['age']*4)]:
        j = ctx.columns.index(k)
        require(values[j] == round(value/(ctx.scales[j]+abs(value)), 6), 'inconsistent seat context: '+k)
    require(isclose(current['minutes'], tick/hz/3600, abs_tol=1.e-8), 'seat clock differs from tick')
    last = dict(zip(rep.TABLES['history'].columns, state['tables']['history'][-1][0], strict=True))
    require(last['lag_s'] == 0 and all(last[k] == round(current[k], 6) for k in SCALES),
            'seat history does not end at the current observation')
    # The original sensor clips at four. Do not claim an exact amount at that bound.
    return {k: round(current[k]*factor, 6) if -1 < current[k] < 4 else None for k, factor in SCALES.items()}


def parent(job, summary, evidence, *, hz, period):
    """Require one row per seat at every scheduled decision. Never align by nearest time."""
    end = round(summary['seconds']*hz)
    require(type(hz) is int and hz > 0 and end == summary['seconds']*hz and end > 0, 'invalid terminal clock')
    limit = job['case']['game']['limit_s']*hz
    require(end <= limit and (summary['ending'] not in outcome.CLOCK or end == limit), 'terminal time limit')
    require(type(period) is int and period > 0, 'invalid decision period')
    sides = (job['seat'], job['against'])
    require(set(sides) == {1, 2}, 'expected two opposing seats')
    starts, at, due, decisions = [], 0, 0, []
    for frame in evidence['snapshot']['body']['tape']:
        length = frame['ticks']
        require(type(length) is int and length > 0 and at < end, 'invalid pre-terminal tape')
        starts.append(at)
        if at >= due:
            decisions.append(at)
            due = at+period*hz
        at += length
    # A final step may be cut short by the terminal event. Never use its resulting state.
    require(at >= end, 'incomplete tape')
    by_tick = {}
    for row in evidence['decisions']:
        tick, seat = row['tick'], row['seat']
        require(type(tick) is int and 0 <= tick < end and type(row['hz']) is int and row['hz'] == hz,
                'invalid decision time')
        pair = by_tick.setdefault(tick, {})
        require(type(seat) is int and seat in sides and seat not in pair, 'unknown or duplicate seat')
        require(type(row['counter']) is int and row['counter'] == len(by_tick)-1, 'seat counter drift')
        pair[seat] = row
    require(list(by_tick) == decisions, 'decisions do not follow the tape and period')
    observations, terrain = {}, None
    for tick, rows in by_tick.items():
        require(set(rows) == set(sides), 'unpaired seat at decision')
        observations[tick] = {}
        for seat, row in rows.items():
            grid = row['state']['map']
            if terrain is None:
                terrain = grid[:4]
            require(terrain == grid[:4], 'public terrain changed between seats or ticks')
            reading = _read(row)
            require(reading['pop'] is not None, 'missing population')
            reading.update({name: any(grid[rep.CHANNELS.index(name)]) for name in MAPS})
            observations[tick][seat] = reading
    return Parent(job, summary, hz, end, tuple(starts), observations)


def _rates():
    return dict(pairs=0, missing_pairs=0, rising=0, falling=0, unchanged=0, minimum=None, maximum=None)


def _record(stats, change):
    stats['rising' if change > 0 else 'falling' if change < 0 else 'unchanged'] += 1
    for field, f in [('minimum', min), ('maximum', max)]:
        stats[field] = change if stats[field] is None else f(stats[field], change)


def coverage(parents):
    """Aggregate both sides, retaining all clocks and censored parents in the denominator."""
    fields, maps, clocks, populations = Counter(), Counter(), Counter(), Counter()
    windows = {w: dict(before_window=0, missing_history=0, paired_history=0, families=set(),
                       per_minute={k: _rates() for k in SCALES}) for w in schema.WINDOWS_S}
    for game in parents:
        history = []
        for tick, pair in game.observations.items():
            clocks[game.hz] += 1
            for side in pair.values():
                populations[side['pop']] += 1
                fields.update(k for k in SCALES if side[k] is not None)
                maps.update(k for k in MAPS if side[k])
            for w, section in windows.items():
                past = sampling.past(history, tick, game.hz, w)
                if past is None:
                    section['before_window' if tick < w*game.hz else 'missing_history'] += 1
                    continue
                at, prior = past
                section['families'].add(game.job['family'])
                section['paired_history'] += 1
                for k, stats in section['per_minute'].items():
                    if any(pair[s][k] is None or prior[s][k] is None for s in pair):
                        stats['missing_pairs'] += 1
                        continue
                    stats['pairs'] += 1
                    for seat in pair:
                        change = (pair[seat][k]-prior[seat][k])*60*game.hz/(tick-at)
                        _record(stats, round(change, 6))
            history.append((tick, pair))
    for section in windows.values():
        section['families'] = len(section['families'])
    terminal = [g.end/g.hz for g in parents]
    last = [max(g.observations)/g.hz for g in parents]
    return dict(source='seat-self-observations', global_frames=False, paired_decisions=sum(clocks.values()),
                terminal_seconds=[min(terminal), max(terminal)], last_decision_seconds=[min(last), max(last)],
                pairs_by_hz=dict(clocks), seat_rows=2*sum(clocks.values()),
                population=dict(minimum=min(populations), maximum=max(populations),
                                rows_at_100=populations[100]),
                observed_rows={k: fields[k] for k in SCALES},
                nonempty_map_rows={k: maps[k] for k in MAPS}, windows_s=windows)
