"""Read already measured G frames, one accepted parent at a time. No cache fill or export."""
from __future__ import annotations

from collections import Counter

from training.loop.protocol import digest, fingerprint, require
from training.referee_data import collection, outcome, replay, sampling, schema

BASE = len(schema.NAMES)
COLUMNS = {n: i for i, n in enumerate(schema.V4.names)}
VARIABLE = {n for n in schema.TREND if n.startswith('position.') or n.endswith('hp_fraction')
            or n == 'control.exclusive_resources'}
REQUIRED = ('clock.elapsed', 'clock.remaining', 'population.cap', *(n for n in schema.TREND if n not in VARIABLE))
WINDOWS = dict(schema.V4.windows)
RATE = {(w, n): COLUMNS[f'per_s_{w}.{n}'] for w in schema.WINDOWS_S for n in schema.TREND}
TRACKED = ('population.used', 'unit.worker.count', 'asset.price', 'ledger.delivered.food',
           'unit.military.surviving_value', 'unit.siege.surviving_value', 'tech.completed',
           'age.current', 'position.military.to_enemy_base', 'control.exclusive_cells')
SEAT_FIELDS = {'population.used': 'pop', 'age.current': 'age', 'tech.completed': 'techs',
               **{'stock.'+r: r for r in schema.RESOURCES}}


def schedule(game):
    fixed, missed = {0: 'opening'}, []
    previous = 0
    for tick in (*game.starts[1:], game.end):
        minute = tick//(game.hz*schema.MINUTE_S)
        if minute > previous:
            if tick < game.end:
                fixed[tick] = 'minute'
            missed.extend(range(previous+1, minute+int(tick == game.end)))
            previous = minute
    return fixed, missed


def _reasons(game, record, events, fixed):
    """Opening/minute rows may coincide with an event. Never count its other rows as scheduled."""
    reasons = {tick: {name} for tick, name in fixed.items()}
    for event in events:
        before, after = event['window']
        name = event['event']
        require(event['match_id'] == record['match'] and name in schema.EVENTS
                and 0 <= before <= event['first_tick'] <= event['last_tick'] <= after <= game.end
                and before < after and event['before_tick'] == before
                and event['after_tick'] == (None if after == game.end else after), 'cache event window')
        reasons.setdefault(before, set()).add('event_before:'+name)
        if after < game.end:
            reasons.setdefault(after, set()).add('event_after:'+name)
    return reasons


def _labels(game, record, result, frozen):
    m, job = result['match'], game.job
    expected = dict(match_id=record['match'], family=record['family'], split=record['split'],
                    seed=record['seed'], recording=record['snapshot'], session=record['hash'],
                    engine=frozen.engine, intervened=False, source='sim', end_tick=game.end)
    require(digest({k: m[k] for k in expected}) == digest(expected)
            and fingerprint(m['opening']) and fingerprint(m['world']), 'cache parent identity')
    labels = result['labels']
    require(len(labels) == 2 and all(set(r) == schema.LABEL_KEYS and r['match_id'] == m['match_id']
            and type(r['perspective']) is int and type(r['end_tick']) is int for r in labels), 'cache labels')
    pair = {r['perspective']: r for r in labels}
    require(set(pair) == {job['seat'], job['against']}, 'cache perspective')
    outcome.check(pair, m)
    summary = [game.summary[k] for k in ('status', 'winners', 'seconds', 'ending')]
    collection._ending(dict(result=summary), m, pair, game.hz)
    return labels[0]


def _context(frame, game, frozen, label):
    ctx = frame['context']
    rules = ctx['rules']
    require(all(type(n) is int and n > 0 for n in ctx['map'].values()), 'invalid map dimensions')
    require(rules['fingerprint'] == frozen.rules and rules['limit_s'] == game.job['case']['game']['limit_s'],
            'cache rules or limit')
    outcome.check_clock(label, rules)
    settings = game.job['case']['game']
    for p in ctx['players']:
        require(p['population_cap'] == settings['cap'] and p['age'] == settings['ages'][p['side']-1]
                and p['stock'] == settings['stock'], 'cache opening settings')
        actor = frozen.entries[game.job['actors'][p['side']-1]]
        version = replay.controller_version(actor['controller'], actor['strategy'])
        require(p['controller'] == dict(type=actor['controller']['kind'], version=version), 'cache controller')


def _sparse_window(rows, window, previous, seconds):
    """An unsaved step was the true anchor. Check available masks and direction, never interpolate."""
    for side, row in rows.items():
        other = rows[3-side]
        for name in schema.TREND:
            j = RATE[window, name]
            if name not in VARIABLE:
                require(row['mask'][j], 'missing mandatory rate: '+name)
            require(row['mask'][j] <= row['mask'][COLUMNS[name]], 'rate without current value')
            if previous and side in previous and name in SEAT_FIELDS:
                prior = previous[side][SEAT_FIELDS[name]]
                if prior is not None:
                    expected = round((row['values'][COLUMNS[name]]-prior)/seconds, 6)
                    require(row['values'][j] == expected, 'rate disagrees with past seat: '+name)
            if name in schema.RELATIVE:
                r = COLUMNS[f'per_s_{window}.relative.{name}']
                require(row['mask'][r] == (row['mask'][j] & other['mask'][j]), 'relative rate mask')
                if row['mask'][r]:
                    delta = row['values'][j]-other['values'][j]
                    require(abs(delta-row['values'][r]) <= 1.6e-6, 'relative rate direction')


def _grid(row):
    """The exporter accumulates these planes and totals from the very same units and structures."""
    planes = dict(zip(schema.GRID_CHANNELS, row['grid'], strict=True))
    land = planes['terrain.land_fraction']
    require(all(0 <= v <= 1 for line in land for v in line) and any(map(any, land)), 'invalid open terrain')
    for name in schema.OWN_CHANNELS:
        if name == 'structure.count':  # includes generic buildings, which have no scalar count
            continue
        prefix = 'unit.' if name.startswith(('worker.', 'military.', 'siege.')) else 'structure.'
        total = row['values'][COLUMNS[prefix+name]]
        # All 144 cells and the aggregate can be rounded independently to six decimals.
        require(abs(sum(map(sum, planes[name]))-total) <= .00008, 'grid and scalar disagree: '+name)


def _validate(frame, game, history, count):
    tick, hz = frame['tick'], frame['hz']
    rows = {r['side']: r for r in frame['players']}
    require(set(rows) == {1, 2}, 'cache seats')
    own = {s: [v if m else None for v, m in zip(r['values'][:BASE], r['mask'][:BASE])]
           for s, r in rows.items()}
    unknown = set()
    for w in schema.WINDOWS_S:
        old = sampling.past(history, tick, hz, w)
        if old is None:
            state = 'before_window' if tick < w*hz else 'missing_history'
        elif not old[1]:
            state = 'anchor_not_saved'
            unknown.add(w)
            previous = game.observations.get(old[0])
            _sparse_window(rows, w, previous, (tick-old[0])/hz)
            if previous and count is not None:
                field = 'population_checked_from_seats' if len(previous) == 2 else 'population_checked_from_one_seat'
                count[w][field] += 1
        else:
            state = 'recomputed'
        if count is not None:
            count[w][state] += 1
    # Use just the exact step identified by the tape. Missing anchors are counted above.
    saved = [item for item in history if item[1]]
    for s, row in rows.items():
        for name in REQUIRED:
            require(own[s][COLUMNS[name]] is not None, 'missing mandatory observation: '+name)
        require(own[s][COLUMNS['clock.elapsed']] == round(tick/hz, 6)
                and own[s][COLUMNS['clock.remaining']] == round(frame['context']['rules']['limit_s']-tick/hz, 6),
                'cache elapsed or remaining time')
        require(own[s][COLUMNS['population.cap']] == game.job['case']['game']['cap'], 'cache population cap')
        _grid(row)
        obs = game.observations.get(tick, {}).get(s)
        if obs is not None:
            for name, field in SEAT_FIELDS.items():
                if obs[field] is not None:
                    require(own[s][COLUMNS[name]] == obs[field], 'cache disagrees with seat: '+name)
        values, mask = sampling.features(own[s], own[3-s], saved, s, 3-s, tick, hz)
        for j in range(BASE, len(values)):
            if WINDOWS.get(j) not in unknown:
                require(row['mask'][j] == mask[j] and row['values'][j] == values[j],
                        'cache rate, relative value or mask: '+schema.V4.names[j])
    start = len(schema.OWN_CHANNELS)
    require(all(m == rows[1]['grid_mask'][0] for m in rows[1]['grid_mask']), 'unequal grid footprints')
    require(rows[1]['grid'][start:] == rows[2]['grid'][start:]
            and rows[1]['grid_mask'] == rows[2]['grid_mask'], 'different terrain or grid masks')
    return own


class Coverage:
    def __init__(self):
        self.missing, self.matches, self.fixed, self.events = [], [], 0, 0
        self.mask, self.grids = Counter(), Counter()
        self.windows = {w: Counter(before_window=0, missing_history=0, recomputed=0, anchor_not_saved=0,
                                   population_checked_from_seats=0, population_checked_from_one_seat=0)
                        for w in schema.WINDOWS_S}

    def add(self, game, record, result, frozen):
        label = _labels(game, record, result, frozen)
        fixed, missed = schedule(game)
        require(result['match']['missed_minutes'] == missed, 'missed minutes differ from tape')
        reasons = _reasons(game, record, result['events'], fixed)
        history, at, context, terrain = [], 0, None, None
        for frame in result['frames']:
            schema.check_frame(frame, schema.V4)
            tick = frame['tick']
            require(frame['match_id'] == record['match'] and frame['hz'] == game.hz
                    and all(frame[k] == record[k] for k in ('split', 'family')), 'cache frame identity')
            while at < len(game.starts) and game.starts[at] < tick:
                history.append((game.starts[at], None))
                at += 1
            require(at < len(game.starts) and tick == game.starts[at], 'cache frame off tape or out of order')
            reason = fixed.get(tick)
            require(set(frame['sample_reason'].split('+')) == reasons.pop(tick, None), 'incorrect sample reasons')
            if context is None:
                _context(frame, game, frozen, label)
                context = frame['context']
            require(frame['context'] == context, 'changing cache context')
            own = _validate(frame, game, history, self.windows if reason else None)
            player = frame['players'][0]
            land = player['grid'][len(schema.OWN_CHANNELS):len(schema.OWN_CHANNELS)+2]
            if terrain is None:
                terrain = land, player['grid_mask'][0]
            require(terrain == (land, player['grid_mask'][0]), 'changing terrain or grid footprint')
            history.append((tick, own))
            at += 1
            if not reason:
                self.events += 1
                continue
            self.fixed += 1
            for row in frame['players']:
                self.mask.update(i for i, m in enumerate(row['mask']) if m)
                self.grids.update(name for name, plane in zip(schema.GRID_CHANNELS, row['grid_mask'])
                                  if any(map(any, plane)))
        require(not reasons, 'missing scheduled or event cache frames')
        self.matches.append(result['match'])

    def report(self):
        return dict(measured_parents=len(self.matches), missing_positions=self.missing,
                    scheduled_frames=self.fixed, event_only_frames=self.events, scheduled_seat_rows=2*self.fixed,
                    masks_by_name={n: self.mask[COLUMNS[n]] for n in TRACKED}, seen_columns=len(self.mask),
                    columns=len(COLUMNS), observed_grid_rows={k: self.grids[k] for k in schema.GRID_CHANNELS},
                    windows_s={w: dict(count, observed_rows={n: self.mask[RATE[w, n]] for n in TRACKED})
                               for w, count in self.windows.items()})
