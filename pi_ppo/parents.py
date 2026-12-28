"""CPU-only parent collection. Bind every committed game to its menu and engine receipts."""
from __future__ import annotations

from collections import Counter
from math import isfinite
import multiprocessing
import os
from random import Random
import time

from training.loop import actions, archive, data, games, identity, league, predict, proof
from training.loop.protocol import digest, require
from training.open_parallel import guard
from training.referee_data import seats

from .plan import MODEL_TOL


def execution(document, summary):
    """A menu choice can delegate or wait. Only accepted engine orders count as executed."""
    seat = summary['job']['seat']
    decisions = {r['id']: r for r in document['decisions'] if r['seat'] == seat}
    require(decisions and len(decisions) == summary['subject']['decisions'], 'missing decisions')
    accepted, seen, rejected, refused = [], set(), Counter(), 0
    for row in document['execution']:
        if row['seat'] != seat:
            continue
        key = row['decision']
        if row['suggested'] is not None:
            require(key in decisions and key not in seen, 'unbound decision')
            d = decisions[key]
            a = d['action']
            require(not d['forced'] and d['permission'] == 'accepted' and type(a) is int
                    and 0 <= a < len(d['mask']) and d['mask'][a] and a == d['suggested']
                    and all(d[k] == row[k] for k in ('tick', 'action', 'suggested', 'permission',
                                                     'mask', 'issued')), 'illegal or rejected menu choice')
            seen.add(key)
        elif key is not None:
            require(key in seen and row['action'] == decisions[key]['action'], 'unbound period order')
        for order, receipt in zip(row['issued'], row['receipts'], strict=True):
            require(type(receipt['accepted']) is bool and all(
                order[k] == receipt[k] for k in ('actor', 'verb')), 'wrong engine receipt')
            if receipt['accepted']:
                accepted.append([row['tick'], order])
            else:
                rejected[str(receipt['reason'])] += 1
                # Production-only authority. A refusal of the sampled line (also a
                # later refill) holds the entire batch. Never relabel it as base.
                if key and decisions[key]['action'] and order['verb'] == 'train' and order['item'] in actions.LINES:
                    refused += 1
    require(seen == set(decisions) and digest(accepted) == summary['subject']['accepted_trace'],
            'missing receipt or wrong accepted orders')
    return dict(accepted=len(accepted), rejected=dict(rejected), refused_lines=refused)


def _folder(root, pool, job, options):
    return root/'games'/digest(dict(pool=pool.identity, job=job, options=options))


def _decisions(doc, summary, controller, pool):
    """Check the original ordered tape exactly. Model re-evaluation is a separate numeric check."""
    job = summary['job']
    rows = seats.parent(doc, summary, job)
    boundaries = (r for r in doc['execution'] if r['suggested'] is not None)
    model = pool.models[controller['sha256']]
    require(model.sha256 == controller['sha256'], 'wrong policy binding')
    counters = Counter()

    def close(actual, stored):
        return (type(stored) in (int, float) and isfinite(stored) and isfinite(actual)
                and abs(actual-stored) <= MODEL_TOL + MODEL_TOL*abs(stored))

    for d, order in zip(rows, boundaries, strict=True):
        seat = d['seat']
        require(seat in (job['seat'], job['against']) and d['counter'] == counters[seat]
                and d['id'] == order['decision'] == digest([summary['match'], seat, d['tick'], d['counter']])
                and all(d[k] == order[k] for k in ('seat', 'tick', 'action', 'suggested', 'mask')),
                'decision differs from ordered execution')
        counters[seat] += 1
        if seat != job['seat']:
            continue
        data._features(d)
        saved, mask = d['outputs'], d['mask']
        actual = model.infer(d['x'], mask, state=d['state'])
        choice = predict.policy_choice(actual, mask)
        recorded = predict.policy_choice(saved, mask)
        require(d['behavior'] == model.sha256 and close(actual['critic'], saved['critic'])
                and all(close(a, b) for a, b in zip(actual['pi'], saved['pi'], strict=True)),
                'policy distribution or critic differs from bound model')
        if not controller.get('sample'):
            require(d['probability'] == 1 and d['action'] == recorded == choice,
                    'wrong greedy evaluation actor')
    require(counters[job['against']] == summary['opponent']['decisions'], 'missing opponent decisions')


def _trajectory(recording, doc, summary, controller, options):
    """Bind even a censored trajectory to the actual draws. GAE is checked by data.validate."""
    (rows, audit), = recording['ppo']
    job = summary['job']
    seat = job['seat']
    trace = [r for r in doc['decisions'] if r['seat'] == seat]
    require(audit['receipt'] == doc['snapshot']['sha256'] and audit['controller'] == digest(controller)
            and audit['behavior'] == controller['sha256'] and audit['match'] == summary['match']
            and audit['target'] == summary['subject']['target'] and audit['ending'] == summary['ending']
            and audit['gamma'] == options['gamma'] and audit['lam'] == options['lam']
            and audit['count'] == len(trace) and len(rows) == (0 if audit['target'] == 'unresolved' else len(trace)),
            'unbound on-policy recording')
    for i, d in enumerate(trace):
        action = d['action']
        predict.policy_choice(d['outputs'], d['mask'])  # validate all legal probabilities, including unchosen ones
        pi = d['outputs']['pi']
        # Same independent per-decision stream as Runner._choice. A different
        # legal action with the same propensity must also fail verification.
        rng = Random(digest([job['seed'], seat, i, options['stream']]))
        require(d['counter'] == i and d['id'] == digest([summary['match'], seat, d['tick'], i])
                and d['behavior'] == controller['sha256'] and d['source'] == summary['source']
                and d['match'] == summary['match'] and all(d[k] == job[k] for k in ('seed', 'family', 'split'))
                and action == rng.choices(range(len(pi)), pi)[0] and d['probability'] == pi[action] > 0,
                'wrong policy draw')
        if rows:
            r = rows[i]
            require(all(r[k] == d[k] for k in (*data.BASE, 'id', 'behavior', 'action', 'probability'))
                    and r['distribution'] == pi and r['value'] == d['outputs']['critic'],
                    'sample differs from its decision')


def _check(root, pool, job, options, *, publish=False):
    folder = _folder(root, pool, job, options)
    summary = archive.read(folder/'summary.json.gz')
    require(summary['artifact'] == folder.name and digest(summary['job']) == digest(job)
            and summary['source'] == 'sim' and not summary['probes'] and not summary['diagnostics'],
            'wrong parent, source or branches')
    settings, doc = proof.evidence(root, pool, summary)
    body = doc['snapshot']['body']
    seat = job['seat']
    players = {str(i): dict(pool.entries[name]['controller']) for i, name in enumerate(job['actors'], 1)}
    controller = players[str(seat)]
    if options['tasks']:
        controller.update(sample=True, stream=options['stream'])
    require(digest(settings) == digest(options) and not doc['branches'] and not doc['probes']
            and body['branch'] == summary['match'] == identity.match(identity.header(body))
            and body['source'] == 'sim' and digest(body['players']) == digest(players)
            and body['engine'] == pool.engine and body['family'] == job['family']
            and body['salt'] == job['salt'] and body['period'] == options['period']
            and all(not f['forced'] for f in body['tape']), 'wrong simulator trajectory')
    _decisions(doc, summary, controller, pool)
    counts = execution(doc, summary)
    recording = archive.read(folder/'recording.json.gz', summary['recording'])
    require(set(recording) == set(options['tasks']), 'unexpected learning task')
    if recording:
        _trajectory(recording, doc, summary, controller, options)
    starts = [[d['seat'], d['state'], d['mask'], d['x']] for d in doc['decisions'] if d['tick'] == 0]
    require([s[0] for s in starts] == [1, 2], 'missing initial observations')
    receipt = dict(summary=digest(summary), snapshot=doc['snapshot']['sha256'],
                   opening=digest([body['specification'], starts]), **counts)
    path = folder/'receipt.json.gz'
    if publish:
        archive.write(path, receipt)
    archive.read(path, digest(receipt))
    return summary, receipt


def _one(root, pool, job, options):
    summary, cached = archive._execute(pool, root, job, options)
    if cached:
        # A crash between native summary and receipt must not turn unrelated
        # files into trusted input. Recover the actual game from the tape.
        folder = _folder(root, pool, job, options)
        require(summary['artifact'] == folder.name, 'wrong cached game')
        run = archive.restore_at(root, pool, summary)
        seat = job['seat']
        require(run.session.done and not run.intervened and run.ending == summary['ending']
                and digest(games._outcomes(run, seat)) == digest(summary['subject'])
                and digest(games._outcomes(run, job['against'])) == digest(summary['opponent']),
                'divergent cached game')
        inputs = {}
        if options['tasks']:
            inputs['ppo'] = [data.episode(run, seat, 'ppo', behavior=run.players[seat]['sha256'],
                                          lam=options['lam'], gamma=options['gamma'])]
        require(digest(inputs) == summary['recording'], 'divergent cached trajectory')
    _check(root, pool, job, options, publish=True)


def _worker(parent, *args):
    guard.die_with(parent)
    archive._init_worker()
    _one(*args)


def _dispatch(root, pool, pending, options, budget):
    """Use spawn even after CUDA initialization. Budget charges every live child before dispatch."""
    ctx = multiprocessing.get_context('spawn')
    active = []
    try:
        while pending or active:
            for child in active.copy():
                if child.exitcode is not None:
                    child.join()
                    active.remove(child)
                    require(child.exitcode == 0, 'parent worker failed, inspect its archive')
            budget.room(active)
            while pending and len(active) < budget.limits.workers and budget.room(active, start=True):
                args = root, pool, pending.pop(0), options
                if budget.limits.workers == 1:
                    _one(*args)
                    continue
                child = ctx.Process(target=_worker, args=(os.getpid(), *args))
                child.start()
                child.started = time.monotonic()
                active.append(child)
            if active:
                time.sleep(.25)
    finally:
        for child in active:
            child.terminate()
            child.join()


def collect(root, pool, jobs, options, budget, *, create):
    schedule = dict(jobs=jobs, pool=pool.identity, entries=pool.entries, engine=pool.engine, settings=options)
    path = root/'results.json.gz'
    if create and not path.exists():
        archive.write(root/'schedule.json.gz', schedule)
        pending = [job for job in jobs if not (_folder(root, pool, job, options)/'receipt.json.gz').exists()]
        _dispatch(root, pool, pending, options, budget)
    archive.read(root/'schedule.json.gz', digest(schedule))
    rows, receipts, openings = [], [], {}
    for job in jobs:
        budget.room()
        row, receipt = _check(root, pool, job, options)
        require(openings.setdefault(job['pair'], receipt['opening']) == receipt['opening'],
                'unmatched initial state or menu')
        rows.append(row)
        receipts.append(receipt)
    league.verify(pool, jobs, rows)
    if create:
        archive.write(path, rows)
    archive.read(path, digest(rows))
    return rows, receipts
