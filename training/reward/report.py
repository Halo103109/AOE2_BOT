"""Read published ledgers and show what each reward would have paid. Needs no simulator and chooses nothing.

Every number is made again from the stored assets. The report compares the terminal reward A with the
fixed candidates of B side by side. It ranks none of them, estimates no effect and holds no advantage
over a baseline as evidence, because the same games can only show the arithmetic and not a better policy.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from training.loop import archive
from training.loop.protocol import NATURAL, digest, fingerprint, label, require
from training.loop.rewards import gae

from . import assets, potential, replay

REPORT = 'aoe2.reward.report.v1'
KEYS = frozenset(('schema', 'use', 'ledger', 'code', 'study', 'job', 'producer', 'match', 'snapshot', 'family', 'split',
                  'source', 'hz', 'seats', 'inputs', 'opening', 'samples', 'ending'))
SAMPLE = frozenset(('tick', 'assets', 'flows', 'transfers', 'decisions'))
EXACT = 2e-6        # the ledger's own limit plus the rounding of its stored numbers
LIMITS = (
    'Assets are payments. They know nothing of counters, position, upgrades in the field or a threatened economy.',
    'An even exchange of units moves the potential by almost nothing, even if it loses the map or the last army.',
    'Saved resources count as much as units, so hoarding is not punished.',
    'The orders of one decision last until the next. A change in between also holds the effects of older orders, '
    'of the bottom controller, of unit control and of the enemy. It is no measure of the chosen action.',
    'Technologies and ages of the opening have no known payment and count as nothing on both sides.',
    "'field_unsplit' is the exact sum of a harvest and a loss or repair of the same field in one step. It is neither the "
    'war loss nor the harvest, and the other two reasons do not contain it.',
    'These diagnostic games are read for the ledger only. They may fit no reward, choose no coefficient and train nothing.',
)


# --- checks ---

def _total(rows):
    out = assets.ZERO
    for v in rows.values():
        out = assets.add(out, v)
    return out


def _amounts(rows, names, *, signed=False):
    require(isinstance(rows, dict) and set(rows) <= set(names) and all(
        isinstance(v, list) and len(v) == 4 and all(type(n) in (int, float) and abs(n) < 1e9 and (signed or n >= 0)
                                                    for n in v) for v in rows.values()), 'invalid ledger amounts')


def check(game):
    """One ledger must be complete, must balance between every two samples and must hold no model input."""
    require(isinstance(game, dict) and set(game) == KEYS and game['schema'] == replay.GAME
            and game['ledger'] == assets.LEDGER and game['use'] == replay.USE, 'not a ledger of this version')
    require(all(fingerprint(game[k]) for k in ('code', 'study', 'job', 'match', 'snapshot', 'inputs')),
            'unversioned ledger')
    seats, samples, end = [str(k) for k in game['seats']], game['samples'], game['ending']
    require(len(seats) == 2 and type(game['hz']) is int and game['hz'] > 0 and len(samples) > 1, 'incomplete ledger')
    counters = dict.fromkeys(game['seats'], 0)
    previous, last = None, -1
    for i, s in enumerate(samples):
        require(set(s) == SAMPLE and type(s['tick']) is int and s['tick'] > last, 'samples out of order')
        for k in seats:
            _amounts(s['assets'][k], assets.CATEGORIES)
            require(set(s['assets'][k]) == set(assets.CATEGORIES), 'missing asset category')
            _amounts(s['flows'][k], assets.REASONS, signed=True)
            _amounts(s['transfers'][k], assets.TRANSFERS)
            # Up to the first decision the change is counted from the opening.
            earlier = _total(previous['assets'][k] if previous else game['opening'][k])
            gap = assets.add(assets.add(_total(s['assets'][k]), earlier, -1), _total(s['flows'][k]), -1)
            require(max(map(abs, gap)) <= EXACT, 'the ledger does not balance')
        require(set(s['assets']) == set(s['flows']) == set(s['transfers']) == set(seats), 'missing seat')
        require(bool(s['decisions']) == (i+1 < len(samples)), 'a sample without a decision')
        for seat, counter, ident in s['decisions']:
            require(seat in counters and counter == counters[seat] and fingerprint(ident), 'missing decision')
            counters[seat] += 1
        previous, last = s, s['tick']
    require(all(counters.values()), 'a seat without any decision')
    require(end['natural'] == (end['reason'] in NATURAL and end['status'] != 'running'), 'invented natural ending')
    require(set(end['results']) == set(seats), 'missing result')
    if end['status'] == 'running':
        require(set(end['results'].values()) == {'unresolved'}, 'an unfinished game has no result')
    else:
        require(all(end['results'][str(k)] == label(end['status'], end['winners'], k, end['reason'])
                    for k in game['seats']), 'a result against its cause')
    return game


def load(folder):
    """(manifest, ledgers) of one published replay, with nothing missing, added or exchanged."""
    folder = Path(folder)
    manifest = archive.read(folder/replay.MANIFEST)
    require(manifest['schema'] == replay.RUN and manifest['use'] == replay.USE
            and manifest['ledger'] == assets.LEDGER, 'not a replay of this version')
    producer = manifest['producer']
    require(replay.PRODUCERS.get(producer['name']) == {k: producer[k] for k in ('source', 'code')}
            and manifest['simulator'] == replay.SIMULATOR, 'unregistered producer or simulator')
    kept = [g for g in manifest['games'] if g['ledger']]
    require(all((g['ledger'] is not None) == (g['state'] == 'played') for g in manifest['games'])
            and [g['position'] for g in manifest['games']] == list(range(manifest['first'], manifest['upto']+1)),
            'a played game is missing from the manifest')
    require({p.name for p in folder.iterdir()} == {replay.MANIFEST, *(g['job']+'.json.gz' for g in kept)},
            'missing or additional files')
    out = []
    for g in kept:
        body = check(archive.read(folder/(g['job']+'.json.gz'), g['ledger']))
        require((body['study'], body['job'], body['split'], body['family'], body['producer'], body['code'])
                == (manifest['study'], g['job'], g['split'], g['family'], producer['code'], manifest['code']),
                'the ledger of another game')
        out.append((g, body))
    return manifest, out


# --- numbers ---

def trajectory(game, seat, prices=None):
    """Margins, real durations and the result of one seat, one entry for each of its decisions."""
    enemy = next(k for k in game['seats'] if k != seat)

    def worth(rows, k):
        return potential.worth(_total(rows[str(k)]), prices)
    scale = sum(worth(game['opening'], k) for k in game['seats'])
    own = [s for s in game['samples'] if any(d[0] == seat for d in s['decisions'])]
    ticks = [s['tick'] for s in own]+[game['samples'][-1]['tick']]
    return dict(scale=scale, ticks=ticks[:-1], seconds=[(b-a)/game['hz'] for a, b in zip(ticks, ticks[1:])],
                margins=[potential.margin(worth(s['assets'], seat), worth(s['assets'], enemy), scale) for s in own],
                final=potential.margin(*(worth(game['samples'][-1]['assets'], k) for k in (seat, enemy)), scale),
                z=potential.result(game['ending']['results'][str(seat)]))


def _critic(n):
    """Any critic will do for the comparison. This one is public, bounded and different at every step."""
    return [((37*i) % 23-11)/20 for i in range(n)]


def _known(values):
    found = [v for v in values if v is not None]
    return dict(first=values[0], smallest=min(found, default=None), largest=max(found, default=None))


def _seat(game, seat, *, gamma, lam):
    t = trajectory(game, seat)
    z, seconds, n = t['z'], t['seconds'], len(t['margins'])
    steps, critic, columns = potential.discounts(seconds, gamma), _critic(n), {}
    for c in potential.CANDIDATES:
        phi = [c*m for m in t['margins']]
        require(max(map(abs, phi)) < c, 'potential out of bounds')
        plain, shaped = potential.rewards(phi, seconds, z, gamma)
        gap = potential.telescoped(phi, seconds, z, gamma)
        require(gap <= potential.CLOSE, 'the shaping terms do not cancel')
        row = dict(phi=_known(phi), reward=_known(shaped), last_reward=shaped[-1], telescoping_error=gap)
        if z is not None:
            same = max(potential.equivalence(phi, seconds, z, critic, gamma=g, lam=v)
                       for g, v in ((gamma, lam), (1., 1.), (.98, .95)))
            require(same <= potential.CLOSE, 'shaping changed an advantage')
            row.update(equivalence_error=same, advantage=_known(gae(shaped, [0.]*(n+1), steps, lam=lam)[0]))
        columns[str(c)] = row
    base = dict(z=z, last_reward=z)
    if z is not None:
        base['advantage'] = _known(gae(plain, [0.]*(n+1), steps, lam=lam)[0])
    flows = Counter()
    for s in game['samples']:
        for reason, v in s['flows'][str(seat)].items():
            flows[reason] += potential.worth(v)
    first, last = game['opening'][str(seat)], game['samples'][-1]['assets'][str(seat)]
    return dict(seat=seat, result=game['ending']['results'][str(seat)], decisions=n, seconds=sum(seconds),
                shortest_step=min(seconds), longest_step=max(seconds), last_step=seconds[-1], opening_assets=t['scale'],
                margin=dict(_known(t['margins']), at_stop=t['final']),
                assets={k: dict(opening=round(potential.worth(first[k]), 6), stop=round(potential.worth(last[k]), 6))
                        for k in assets.CATEGORIES},
                changes={k: round(v, 6) for k, v in sorted(flows.items())}, A=base, B=columns)


def _falls(game, seat, count=3):
    """The largest falls of the margin and what the ledger says about both sides meanwhile."""
    points = [dict(tick=s['tick'], m=None, rows=s) for s in game['samples']]
    enemy = next(k for k in game['seats'] if k != seat)
    scale = trajectory(game, seat)['scale']
    for p in points:
        p['m'] = potential.margin(*(potential.worth(_total(p['rows']['assets'][str(k)])) for k in (seat, enemy)), scale)

    def side(p, k):
        return {r: round(potential.worth(v), 6) for r, v in p['rows']['flows'][str(k)].items()}
    steps = sorted((b['m']-a['m'], a['tick'], b) for a, b in zip(points, points[1:]))
    return [dict(from_second=start/game['hz'], to_second=b['tick']/game['hz'], change=change, own=side(b, seat),
                 enemy=side(b, enemy)) for change, start, b in steps[:count] if change < 0]


def _exchange(game):
    """Both seats must name the same number with opposite signs wherever both decide."""
    (a, one), (b, two) = ((k, trajectory(game, k)) for k in game['seats'])
    left, right = (dict(zip(t['ticks'], t['margins'])) for t in (one, two))
    shared = sorted(set(left) & set(right))
    error = max((abs(left[t]+right[t]) for t in shared), default=0.)
    require(error <= potential.CLOSE and abs(one['final']+two['final']) <= potential.CLOSE
            and (one['z'] is None) == (two['z'] is None) and (one['z'] or 0)+(two['z'] or 0) == 0,
            'exchanged seats disagree')
    return dict(shared_decisions=len(shared), error=error)


def describe(folders, *, gamma=1., lam=1.):
    """The whole comparison over one or more replays of one study. No game may appear twice."""
    parts = [load(f) for f in folders]
    require(parts, 'no replay named')
    head = parts[0][0]
    shared = ('ledger', 'code', 'producer', 'simulator', 'study', 'order', 'planned')
    require(all(all(m[k] == head[k] for k in shared) for m, _ in parts), 'replays of different studies or code')
    rows = [(g, body) for _, games in parts for g, body in games]
    listed = [g for m, _ in parts for g in m['games']]
    require(len({g['position'] for g in listed}) == len(listed), 'the same game twice')
    evidence = digest(sorted([g['position'], g['ledger']] for g, _ in rows))
    games = [dict(position=g['position'], split=g['split'], family=g['family'], opponent=g['opponent'],
                  reverse=g['reverse'], match=b['match'], snapshot=b['snapshot'], ledger=g['ledger'], inputs=b['inputs'],
                  ending={k: b['ending'][k] for k in ('status', 'reason', 'natural')}, exchange=_exchange(b),
                  seats=[dict(_seat(b, k, gamma=gamma, lam=lam), falls=_falls(b, k)) for k in b['seats']])
             for g, b in rows]
    sides = [s for g in games for s in g['seats']]
    decided = [s for s in sides if s['A']['z'] is not None]
    specs = {str(c): potential.spec(c, evidence, gamma=gamma, lam=lam) for c in potential.CANDIDATES}
    return dict(
        schema=REPORT, use=replay.USE, status='described', selected=None, **{k: head[k] for k in shared}, evidence=evidence,
        rewards=dict(A=potential.version(None), B={c: potential.version(s) for c, s in specs.items()}, C=None),
        specifications=specs, prices=potential.PRICES,
        coverage=dict(planned=head['planned'], listed=len(listed), audited=len(games),
                      states=dict(Counter(g['state'] for g in listed)),
                      families=len({g['family'] for g in games}), natural=sum(g['ending']['natural'] for g in games),
                      endings=dict(Counter(str(g['ending']['reason']) for g in games))),
        # Only a description of these games: how often the richer side at the last moment did not win.
        assets_against_result=dict(sides=len(decided), draws=sum(s['A']['z'] == 0 for s in decided),
                                   opposite=sum(s['margin']['at_stop']*s['A']['z'] < 0 for s in decided)),
        games=games, limits=LIMITS)
