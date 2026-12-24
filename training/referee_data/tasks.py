"""What exactly one planned game is, and whether a recording is that game.

A task is a planned job together with everything its recording must have been made with: the whole
engine configuration with every default filled in, seed, mirror, decision interval, rules, opening
book, controllers by seat, period, source and build. The same description is read back from a
recorded snapshot. Both must be equal, so a setting nobody wrote down cannot differ unnoticed.

The defaults below are those of the pinned engine. `engine_forms` computes them again with the
engine itself, and a collection is refused when the two disagree.
"""
from __future__ import annotations

import json

from training.loop.protocol import digest, require
from training.loop.sim_evidence import need

SCHEDULE = 'aoe2.referee.sealed-schedule.v2'
# sim.match.Match at the pinned revision. None and empty lists take their value from the opening book.
MATCH = dict(teams=[None, None], strategies=[], terrain='open', spacing=36, limit_s=3000, hz=2, interval=3, cap=100,
             stock=None, rotation=0, civs=[], ages=[])
RESOURCES = ('food', 'wood', 'gold', 'stone')
# Starting stock of the engine's own opening book, by the digest that a frozen protocol names.
STOCKS = {'4a198f43079fcc739ce845bba6fbdfda3980a386b6aa1d224290b5c7171bc317': [200, 200, 100, 150]}
# Snapshot fields that are not part of the header a match is named after.
PLAYED = ('tape', 'session', 'memory', 'execution', 'branch')
GROUPS = (('another study, family or source', ('engine', 'family', 'salt', 'source', 'period')),
          ('other controllers', ('players', 'config.strategies')),
          ('another opening', None))


def _plain(value):
    """JSON form in which 3 and 3.0 are one number."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return int(value) if type(value) is float and value.is_integer() else value


def full(game, stock):
    """The configuration the engine plays: every field present, every default resolved."""
    require(set(game) <= set(MATCH), 'unknown match setting')
    out = _plain(dict(MATCH, **game))
    if isinstance(out['stock'], dict):
        require(set(out['stock']) <= set(RESOURCES), 'unknown resource')
        out['stock'] = [out['stock'].get(r, 0) for r in RESOURCES]
    out['stock'] = _plain(stock) if out['stock'] is None else out['stock']
    seats = len(out['teams'])
    out['ages'] = out['ages'] or [1]*seats
    out['civs'] = out['civs'] or ['']*seats
    return out


def book_stock(book, sha256):
    """Starting stock of the study's book. None stands for the engine's own book, known by its digest."""
    if book is None:
        need(sha256 in STOCKS, 'unknown_opening_book', 'BLOCKED')
        return STOCKS[sha256]
    require(digest(book) == sha256, 'opening book differs from the frozen profile')
    return book['stock']


def expected(job, *, entries, engine, salt, rules, book, stock, period, source='sim'):
    """Everything the recording of this job must state about itself."""
    actors = [entries[n] for n in job['actors']]
    config = full(dict(job['case']['game'], strategies=[a['strategy'] for a in actors]), stock)
    return dict(mode='match', config=config, interval=config['interval'], seed=job['seed'], reverse=job['reverse'],
                rules=rules, book=book, family=job['family'], salt=salt, period=period, source=source, engine=engine,
                players={str(k): _plain(a['controller']) for k, a in enumerate(actors, 1)})


def played(body):
    """The same description, read from a recorded snapshot body."""
    spec = json.loads(body['specification'])
    return dict(mode=spec['mode'], config=full(spec['config'], spec['book']['stock']), interval=_plain(spec['interval']),
                seed=spec['seed'], reverse=spec['reverse'], rules=digest(spec['rules']), book=digest(spec['book']),
                players=_plain(body['players']), **{k: body[k] for k in ('family', 'salt', 'period', 'source', 'engine')})


def declaration(snapshot):
    """For the host that records a sealed game: the identity it declares before anybody else may open it."""
    return dict(sha256=snapshot['sha256'], identity=digest(played(snapshot['body'])))


def _fields(task):
    return {**{k: v for k, v in task.items() if k != 'config'}, **{f'config.{k}': v for k, v in task['config'].items()}}


def compare(found, wanted):
    """Refuse by naming the settings that differ, never their values."""
    a, b = _fields(found), _fields(wanted)
    # Digests also separate values that Python calls equal, such as True and 1.
    other = {k for k in {*a, *b} if k not in a or k not in b or digest(a[k]) != digest(b[k])}
    for name, members in GROUPS:
        hit = sorted(other if members is None else other.intersection(members))
        require(not hit, f'snapshot of {name}: '+', '.join(hit))


def check(body, wanted):
    """The snapshot is the natural, undisturbed game of exactly this task."""
    compare(played(body), wanted)
    header = {k: v for k, v in body.items() if k not in PLAYED}
    require(digest(header) == body['branch'] and not any(f['forced'] for f in body['tape']),
            'not the natural parent game')


def trajectory(body):
    """Identity of the whole physical course of a game.

    Every step of the tape names all orders, receipts, events and the complete state after it, for both
    seats and without any controller name. Equal values mean the same game was played again.
    """
    return digest([[f['ticks'], f['frame']] for f in body['tape']])


def engine_forms(games, book):
    """Inside the isolated worker: how the pinned engine itself fills in these settings."""
    from dataclasses import asdict
    from sim.match import Match, openings
    book = openings(book)
    return dict(book=digest(book), stock=list(book['stock']), games=[asdict(Match(**g)) for g in games])


def confirm_engine(reply, games, *, book, stock):
    """The table above and the engine must agree on every planned configuration."""
    need(reply['book'] == book and digest(reply['stock']) == digest(stock)
         and all(set(g) == set(MATCH) for g in reply['games'])
         and digest([full(g, stock) for g in reply['games']]) == digest([full(g, stock) for g in games]),
         'engine_defaults_differ', 'MISMATCH')


# --- a sealed schedule on its own, as an exporter without the study folder sees it ---

def scheduled(plan):
    """{task: its row} of a sealed schedule. Reads the declaration only."""
    require(isinstance(plan, dict) and plan.get('schema') == SCHEDULE,
            'older or unknown sealed schedule without per-game identities, plan it again')
    rows = {r['task']: r for r in plan['jobs']}
    require(rows and len(rows) == len(plan['jobs']) == plan['games'], 'sealed schedule repeats a task')
    for key, row in rows.items():
        job, wanted = row['job'], row['expected']
        require(set(row) == {'task', 'job', 'expected'} and digest(job) == key
                and all(job[k] == wanted[k] for k in ('seed', 'family', 'salt', 'reverse')),
                'sealed schedule names a wrong task')
    return rows


def assigned(items, plan):
    """Every declared recording fills exactly one task, and every task is filled."""
    rows = scheduled(plan)
    need(len({i['task'] for i in items}) == len(items) and {i['task'] for i in items} == set(rows)
         and len({i['recording'] for i in items}) == len(items), 'sealed_schedule_incomplete', 'BLOCKED')
    need(all(rows[i['task']]['job']['family'] == i['family'] for i in items), 'sealed_task_mismatch', 'MISMATCH')
    return rows
