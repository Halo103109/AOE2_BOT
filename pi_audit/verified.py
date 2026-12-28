"""Read only the sealed publication. No worker, replay, simulator or lock acquisition."""
from __future__ import annotations

from pathlib import Path

from pi_match import contract as c, metrics
from pi_match.runtime import _safe_path
from training.loop import actions, archive, data, identity, observation, pool, representation as rep
from training.loop.protocol import digest, fingerprint, require, unseal
from training.referee_data import schema, seats, tasks

PLAN = '32a4d7add602288526bc51168d93c1581b9207edca990becd3fd8e1f6faecc50'
COMPARISON = '4df478fc03bcf8be8fe86b50c712a70096dd727665f73f652a6282fa71bd98d9'


def _only(folder, names):
    require(_safe_path(folder).is_dir() and {p.name for p in folder.iterdir()} == set(names),
            'missing or extra publication entries')


def _read(path, pin=None):
    require(_safe_path(path).is_file(), 'missing published file')
    return archive.read(path, pin)


def publication(root):
    root = _safe_path(root)
    report = _read(root/'comparison.json.gz', COMPARISON)
    plan = c.registration()
    require(digest(plan) == PLAN and pool._tree(Path(pool.__file__).parent) == schema.V4.sources['loop'],
            'wrong registration or inference sources')
    binding = dict(schema='ab.pi-match.binding.v1', **c.FLAGS, plan=PLAN, actors='accepted-clone-pair',
                   acceptance=c.SEAL, smoke=False, models=c.MODELS, pool=c.POOL, settings=c.OPTIONS,
                   torch=report['binding']['torch'], device='cpu', threads=1)
    rows = report['games']
    require(digest(dict(metrics.compare(plan, rows), binding=binding)) == COMPARISON
            and len({r['match'] for r in rows}) == 12, 'different or duplicate comparison')
    marker = dict(schema='ab.pi-parallel.binding.v1', **c.FLAGS, diagnostic=binding)
    _read(root/'binding.json.gz', digest(marker))
    _only(root/'parents', map(str, range(1, 13)))
    _only(root/'verified', (f'{i}.json.gz' for i in range(1, 13)))
    _only(root/'stage', ())
    return plan, report, marker


def _menu(row, previous):
    data._features(row)
    state, mask, index = row['state'], row['mask'], row['suggested']
    require(set(state) == {'schema', 'tables', 'choices', 'map'} and len(mask) == len(actions.ACTIONS)
            and set(row['blocked']) == {str(k) for k, legal in enumerate(mask) if not legal}
            and all(type(s) is str and s for s in row['blocked'].values()), 'incomplete menu')
    data._legal(row, 'suggested')
    require(row['action'] == index and row['permission'] == 'accepted'
            and tuple(row['selected']) == actions.ACTIONS[index] and type(row['waiting']) is bool,
            'unexplained action substitution')
    tables = state['tables']
    for k, (_, tags) in zip(state['choices'], tables['options'], strict=True):
        require(tuple(tags[:2]) == actions.ACTIONS[k], 'misaligned legal option')
    # Tie each observation to its own clock, rolling history and preceding action.
    x, t, hz = row['x'], row['tick'], row['hz']
    n = len(observation.FIELDS)
    last = previous['action'] if previous else -1
    tags = actions.ACTIONS[last] if previous else ('', '')
    context, names = tables['context'][0]
    history, prior = tables['history'][-1]
    seconds = t/hz
    require(x[:-n] == (previous['x'][n:] if previous else [0.]*(len(x)-n))
            and x[-n] == seconds/3600 and x[-3] == (last/40 if previous else -1)
            and context[:2] == [round(seconds/(1800+seconds), 6), round(hz/(4+hz), 6)]
            and tuple(names[1:3]) == tuple(prior) == tags and history[0] == 0
            and history[1:n] == [round(v, 6) for v in x[-n:-3]+x[-2:]], 'misaligned seat history')


def _timeline(evidence, summary, job):
    body = evidence['snapshot']['body']
    decisions = iter(seats.parent(evidence, summary, job))
    execution = iter(evidence['execution'])
    jobs = iter(enumerate(evidence['jobs']))
    hz, tick, due, count = job['case']['game']['hz'], 0, 0, 0
    stop = round(summary['seconds']*hz)
    require(stop/hz == summary['seconds'] and 0 < stop <= job['case']['game']['limit_s']*hz,
            'invalid game duration')
    previous = {}
    for frame in body['tape']:
        require(type(frame['ticks']) is int and frame['ticks'] > 0 and tick < stop, 'invalid frame clock')
        boundary = tick >= due
        for seat in (1, 2):
            step = next(execution, None)
            require(step and (step['seat'], step['tick']) == (seat, tick), 'missing execution beat')
            if boundary:
                row = next(decisions, None)
                key = digest([summary['match'], seat, tick, count])
                require(row and (row['seat'], row['tick'], row['hz'], row['counter']) == (seat, tick, hz, count)
                        and row['id'] == step['decision'] == key and row['probability'] == 1
                        and all(step[k] == row[k] for k in ('issued', 'mask', 'selected', 'suggested', 'action',
                                                            'permission', 'waiting', 'mandate', 'blocked')),
                        'misaligned action or decision')
                _menu(row, previous.get(seat))
                player = body['players'][str(seat)]
                prod = row['selected'][0]
                delegate = player.get('scope') != 'period' or prod == 'base'
                expected = 'delegate' if delegate else prod if prod.endswith('_full') else 'defer'
                require(row['behavior'] == player.get('sha256', player['kind']) and row['mandate'] == expected,
                        'wrong controller or mandate')
                previous[seat] = row
            else:
                last = previous[seat]
                owned = last['mandate'] != 'delegate'
                require(step['suggested'] is None and step['mask'] == [] and not step['blocked']
                        and step['permission'] == ('period' if owned else 'delegate')
                        and step['decision'] == (last['id'] if owned else None)
                        and step['action'] == (last['action'] if owned else None), 'wrong mandate')
            ids = []
            for ix, (order, ack) in enumerate(zip(step['issued'], step['receipts'], strict=True)):
                if order['verb'] not in ('train', 'research'):
                    continue
                number, charge = next(jobs, (None, None))
                require(charge and charge['id'] == number and charge['decision'] == step['decision']
                        and (charge['owner'], charge['tick'], charge['order']) == (seat, tick, ix)
                        and all(charge[k] == order[k] for k in ('actor', 'verb', 'item'))
                        and charge['accepted'] is ack['accepted'] and charge['reason'] == ack['reason']
                        and ((not charge['accepted'] and charge['paid'] is charge['cost'] is None)
                             or (charge['accepted'] and type(charge['paid']) is int and tick <= charge['paid'] <= stop
                                 and len(charge['cost']) == 4 and all(type(n) is int and n >= 0 for n in charge['cost']))),
                        'misaligned production')
                ids.append(number)
            require(step['jobs'] == ids, 'lost production link')
        if boundary:
            count += 1
            due = tick + body['period']*hz
        tick += frame['ticks']
    require(stop <= tick and count == summary['subject']['decisions'] == summary['opponent']['decisions']
            and all(next(it, None) is None for it in (decisions, execution, jobs)), 'incomplete parent trace')


def parent(root, plan, marker, row):
    """Verify every link back to the published comparison before exposing a seat."""
    i = row['position']
    job, binding = plan['jobs'][i-1], marker['diagnostic']
    folder, name = root/'parents'/str(i), f'{i}.json.gz'
    _only(folder, ('pi-match.json.gz', 'schedule.json.gz', 'games', 'proofs'))
    _read(folder/'pi-match.json.gz', digest(binding))
    schedule = _read(folder/'schedule.json.gz')
    require(isinstance(schedule, dict) and set(schedule) == {'jobs', 'settings', 'entries', 'engine', 'pool'},
            'invalid publication schedule')
    settings, entries = schedule['settings'], schedule['entries']
    require(digest(settings) == c.OPTIONS
            and digest(dict(entries=entries, engine=plan['engine'], receipts={})) == c.POOL
            and digest(schedule) == digest(dict(settings=settings, entries=entries, engine=plan['engine'],
                                                pool=c.POOL, jobs=plan['jobs'])), 'foreign schedule')
    failures = row['prior_failures']
    commit = dict(schema='ab.pi-parallel.position.v1', **c.FLAGS, position=i, job=digest(job),
                  schedule=digest(schedule), binding=digest(marker), receipt=row['receipt'], failures=failures)
    _read(root/'verified'/name, digest(commit))
    _only(folder/'proofs', [name])
    _read(folder/'proofs'/name, row['receipt'])
    key = digest(dict(pool=c.POOL, job=job, options=settings))
    game = folder/'games'/key
    _only(folder/'games', [key])
    _only(game, ['summary.json.gz', 'recording.json.gz', 'evidence.json.gz', *failures])
    for failure in failures:
        pin = failure[7:-8]
        require(fingerprint(pin) and failure == f'failed-{pin}.json.gz', 'invalid prior failure')
        old = _read(game/failure, pin)
        require(digest(old['job']) == digest(job) and old['pool'] == c.POOL, 'foreign prior failure')
    summary = _read(game/'summary.json.gz', row['summary'])
    require(summary['artifact'] == key and digest(summary['job']) == digest(job)
            and summary['source'] == 'diagnostic' and summary['pool'] == c.POOL
            and summary['engine'] == plan['engine'] and not summary['probes'] and not summary['diagnostics']
            and _read(game/'recording.json.gz', summary['recording']) == {}, 'foreign job or learning inputs')
    evidence = _read(game/'evidence.json.gz', row['evidence'])
    body = unseal(evidence['snapshot'], row['snapshot'])
    require(not evidence['branches'] and not evidence['probes'] and summary['evidence'] == row['evidence']
            and body['version'] == identity.VERSION and body['action_schema'] == actions.ACTIONS_ID
            and body['structured'] == rep.SCHEMA_ID and body['observation'] == observation.SCHEMA
            and body['branch'] == summary['match'] and body['session'] == summary['hash']
            and body['execution'] == digest([evidence['execution'], evidence['jobs']]), 'foreign evidence')
    tasks.check(body, tasks.expected(job, entries=entries, engine=plan['engine'], salt=job['salt'],
                                    **plan['profile'], stock=settings['book']['stock'],
                                    period=plan['settings']['period'], source='diagnostic'))
    _timeline(evidence, summary, job)
    measured = metrics.measure(summary, evidence, c.MODELS.get(job['subject'], 'base'))
    measured.update(position=i, match=summary['match'], evidence=row['evidence'],
                    summary=row['summary'], snapshot=row['snapshot'])
    replay = dict(summary=row['summary'], match=summary['match'], snapshot=row['snapshot'], ending=summary['ending'],
                  frames=len(body['tape']), decisions=len(evidence['decisions']), probes=0, forks=0, branches=False)
    receipt = digest(dict(binding=digest(binding), replay=replay, row=measured))
    require(digest(dict(measured, replay=replay, receipt=receipt, prior_failures=failures)) == digest(row),
            'parent or replay receipt differs from comparison')
    return summary, evidence
