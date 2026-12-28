"""Evidence available without replay: exact-tick self-observations, never a global G export."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from math import isclose

from training.loop import observation, representation as rep
from training.loop.protocol import fingerprint, require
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


def _read(row, active):
    tick, hz, state = row['tick'], row['hz'], row['state']
    current = dict(zip(observation.FIELDS, row['x'][-len(observation.FIELDS):], strict=True))
    require(current['observed'] == 1 and all(current[k] >= 0 for k in SCALES), 'missing or negative observation')
    # observation.frame counts active enemies, including those outside the field of view.
    require(current['allies'] == 0 and current['enemies'] == (len(active)-1)/8,
            f'seat observation disagrees with active opponents at tick {tick}')
    ctx = rep.TABLES['context']
    values = state['tables']['context'][0][0]
    for k, value in [('seconds', tick/hz), ('hz', hz), ('population', current['pop']*200),
                     ('age', current['age']*4), ('active', len(active)), ('allies', 0), ('hostiles', len(active)-1)]:
        j = ctx.columns.index(k)
        require(values[j] == round(value/(ctx.scales[j]+abs(value)), 6), 'inconsistent seat context: '+k)
    require(isclose(current['minutes'], tick/hz/3600, abs_tol=1.e-8), 'seat clock differs from tick')
    last = dict(zip(rep.TABLES['history'].columns, state['tables']['history'][-1][0], strict=True))
    require(last['lag_s'] == 0 and all(last[k] == round(current[k], 6) for k in (*SCALES, 'allies', 'enemies')),
            'seat history does not end at the current observation')
    # The original sensor clips at four. Do not claim an exact amount at that bound.
    return {k: round(current[k]*factor, 6) if -1 < current[k] < 4 else None for k, factor in SCALES.items()}


def _schedule(job, evidence, end, interval):
    """Reconstruct Runner.step from the checked controller map and per-step execution ledger.

    continuity.source.check_game already binds the tape digests, ledger, decision IDs and task to the
    accepted archive. A base controller also makes decisions. A ledger row between decisions
    can retain a prior lease ID, so only compare IDs at an actual decision boundary.
    """
    body = evidence['snapshot']['body']
    players = body['players']
    require(set(players) == {'1', '2'}, 'expected two recorded controllers')
    kinds = {int(k): v['kind'] for k, v in players.items()}
    require(set(kinds.values()) <= {'fixed', 'base', 'network', 'external', 'hold'}, 'unknown controller')
    controlled = {s for s, kind in kinds.items() if kind not in ('external', 'hold')}
    require(job['seat'] in controlled, 'subject without a decision controller')
    ledger = groupby(evidence['execution'], key=lambda r: r['tick'])
    active = set(kinds)
    starts, at, due, expected = [], 0, 0, {}
    for frame in body['tape']:
        length = frame['ticks']
        require(type(length) is int and length > 0 and at < end and frame['forced'] == {},
                'invalid or intervened pre-terminal tape')
        starts.append(at)
        tick, step = next(ledger, (None, ()))
        require(tick == at, f'missing or misplaced execution step at tick {at}')
        current = {}
        for r in step:
            s = r['seat']
            require(type(r['tick']) is int and type(s) is int and s in active and s not in current,
                    f'unknown, repeated or reactivated execution seat at tick {at}')
            current[s] = r['decision']
        require(at > 0 or set(current) == active, 'incomplete opening execution seats')
        active = set(current)
        if at >= due:
            wanted = {s: current[s] for s in active & controlled}
            require(wanted and all(map(fingerprint, wanted.values()))
                    and all(current[s] is None for s in active-controlled),
                    f'invalid decision references at tick {at}')
            expected[at] = active, wanted
            due = at+interval
        at += length
    # The final step can be cut short by the terminal event. Never use its resulting state.
    require(at >= end and next(ledger, None) is None, 'incomplete tape or extra execution step')
    return tuple(starts), expected


def parent(job, summary, evidence, *, hz, period):
    """Keep exactly the decisions owed by live controllers, never a nearby or inferred row."""
    end = round(summary['seconds']*hz)
    require(type(hz) is int and hz > 0 and end == summary['seconds']*hz and end > 0, 'invalid terminal clock')
    limit = job['case']['game']['limit_s']*hz
    require(end <= limit and (summary['ending'] not in outcome.CLOCK or end == limit), 'terminal time limit')
    require(type(period) is int and period > 0, 'invalid decision period')
    sides = (job['seat'], job['against'])
    require(set(sides) == {1, 2}, 'expected two opposing seats')
    starts, expected = _schedule(job, evidence, end, period*hz)
    by_tick, counts = {}, Counter()
    for row in evidence['decisions']:
        tick, seat = row['tick'], row['seat']
        require(type(tick) is int and 0 <= tick < end and type(row['hz']) is int and row['hz'] == hz,
                'invalid decision time')
        pair = by_tick.setdefault(tick, {})
        require(type(seat) is int and seat in sides and seat not in pair, 'unknown or duplicate seat')
        require(type(row['counter']) is int and row['counter'] == counts[seat] == len(by_tick)-1,
                'seat counter drift')
        counts[seat] += 1
        pair[seat] = row
    require(list(by_tick) == list(expected), 'decisions do not follow the tape and period')
    for role, side in zip(('subject', 'opponent'), sides, strict=True):
        n = summary[role]['decisions']
        require(type(n) is int and n == counts[side], 'decision count differs from '+role+' summary')
    observations, terrain = {}, None
    for tick, rows in by_tick.items():
        active, wanted = expected[tick]
        require(rows.keys() == wanted.keys(), f'missing or unexpected decision seat at tick {tick}')
        observations[tick] = {}
        for seat, row in rows.items():
            require(row['id'] == wanted[seat], f'wrong execution decision at tick {tick}, seat {seat}')
            grid = row['state']['map']
            if terrain is None:
                terrain = grid[:4]
            require(terrain == grid[:4], 'public terrain changed between seats or ticks')
            reading = _read(row, active)
            require(reading['pop'] is not None, 'missing population')
            reading.update({name: any(grid[rep.CHANNELS.index(name)]) for name in MAPS})
            observations[tick][seat] = reading
    return Parent(job, summary, hz, end, starts, observations)


def _rates():
    return dict(pairs=0, missing_pairs=0, rising=0, falling=0, unchanged=0, minimum=None, maximum=None)


def _record(stats, change):
    stats['rising' if change > 0 else 'falling' if change < 0 else 'unchanged'] += 1
    for field, f in [('minimum', min), ('maximum', max)]:
        stats[field] = change if stats[field] is None else f(stats[field], change)


def coverage(parents):
    """Aggregate both sides, retaining all clocks and censored parents in the denominator."""
    fields, maps, clocks, populations = Counter(), Counter(), Counter(), Counter()
    singles, rows, single_hz, asymmetric = Counter(), Counter(), Counter(), []
    windows = {w: dict(before_window=0, missing_history=0, single_history=0, paired_history=0, families=set(),
                       per_minute={k: _rates() for k in SCALES}) for w in schema.WINDOWS_S}
    for position, game in enumerate(parents, 1):
        history, single_ticks = [], []
        for tick, pair in game.observations.items():
            rows.update(pair.keys())
            if len(pair) == 2:
                clocks[game.hz] += 1
            else:
                single_ticks.append(tick)
                single_hz[game.hz] += 1
                singles.update(pair.keys())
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
                if len(pair) != 2 or len(prior) != 2:
                    section['single_history'] += 1
                    continue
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
        if single_ticks:
            observed, = game.observations[single_ticks[0]]
            asymmetric.append(dict(position=position, seat=observed, first_tick=single_ticks[0],
                                   last_tick=single_ticks[-1], single=len(single_ticks),
                                   paired=len(history)-len(single_ticks)))
    for section in windows.values():
        section['families'] = len(section['families'])
    terminal = [g.end/g.hz for g in parents]
    last = [max(g.observations)/g.hz for g in parents]
    return dict(source='seat-self-observations', global_frames=False, paired_decisions=sum(clocks.values()),
                decision_ticks=sum(clocks.values())+sum(singles.values()), single_seat_decisions=sum(singles.values()),
                asymmetric_parents=asymmetric, rows_by_seat={s: rows[s] for s in (1, 2)},
                single_by_seat={s: singles[s] for s in (1, 2)},
                terminal_seconds=[min(terminal), max(terminal)], last_decision_seconds=[min(last), max(last)],
                pairs_by_hz=dict(clocks), single_by_hz=dict(single_hz), seat_rows=sum(rows.values()),
                population=dict(minimum=min(populations), maximum=max(populations),
                                rows_at_100=populations[100]),
                observed_rows={k: fields[k] for k in SCALES},
                nonempty_map_rows={k: maps[k] for k in MAPS}, windows_s=windows)
