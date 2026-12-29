"""One real Runner per duel. External seats scan and settle without invented menu rows."""
from __future__ import annotations

import multiprocessing
import os
import time

from pi_ppo import parents
from pi_ppo.cycle import _commit
from training.loop import archive, data, engines, games, league, pool
from training.loop.protocol import digest, require
from training.open_parallel import guard
from training.referee_data import replay, sampling, schema

from . import curriculum, evidence, standard, standard_evidence, terminal


class Failed(Exception):
    """Report a partial slate without submitting its survivors to fitting or scoring."""
    def __init__(self, records, pending):
        self.details = dict(counts=curriculum.counts(records), pending=pending,
                            failures=[dict(opponent=s['job']['opponent'], family=s['job']['family'],
                                           reverse=s['job']['reverse'], error=s['error'])
                                      for s in records if s['status'] == 'failure'])


class BudgetReached(guard.Paused):
    def __init__(self, rows, total, replayed):
        super().__init__('new-game-budget-reached')
        self.details = dict(counts=curriculum.counts(rows), pending=total-len(rows),
                            replayed=replayed, published=len(rows)-replayed)


def settle(run, seat, tick, proof):
    """Only the script's own receipts enter its VM, exactly once per scan."""
    machine = run.agents[seat][0]
    require(machine.agent.awaiting == tick, 'script did not scan')
    machine.agent.acknowledge(tick, run.session.receipts(seat))
    report = machine.report()
    require(machine.agent.awaiting is None and report['passes'] == proof['scans']+1
            and not report['helpers'] and not report['approximate'] and not report['default_reads']
            and report['program'] == proof['program'], 'script fallback, default read or scan mismatch')
    proof.update(scans=report['passes'], acknowledged=proof['acknowledged']+1, trace=report['trace'])
    if 'history' in proof:
        row = run.ledger.rows[-2:][seat-1]
        require(row['seat'] == seat and row['tick'] == tick, 'missing external execution')
        proof['history'].append(dict(tick=tick, trace=report['trace'],
                                     commands=digest([row['issued'], row['receipts']])))
    for key in ('steps', 'xs_calls', 'blocked'):
        proof[key] += report[key]


def play(actors, job, opts, *, expected=None):
    """Use games.setup and the native terminal, observation, receipts and PPO implementations."""
    from pi_ppo_4628.probe import python_backend
    engines.running(schema.PIN_V4)
    require(pool.build_id() == schema.V4.sources and actors.engine == schema.V4.build,
            'worker loaded another simulator or controller')
    python_backend()
    seat, other = job['seat'], job['against']
    sample = opts['tasks'] == ['ppo']
    require(opts['tasks'] in ([], ['ppo']) and (not sample or job['split'] == 'train' and opts['source'] == 'sim'),
            'cannot sample this split')
    run, _ = games.setup(actors, job, sample=sample, **{k: opts[k] for k in
                         ('period', 'rules', 'book', 'stream', 'source')})
    script = economy = None
    if run.players[other]['kind'] == 'external':
        host = actors.hosts[run.players[other]['sha256']]
        if run.players[other].get('diagnostic'):
            require(opts['source'] == 'diagnostic', 'fixture outside diagnostic mode')
            program = host.receipt['program']
        else:
            program = host.receipt['identity']['seats'][str(other)]['program']
        script = dict(program=program, seat=other, scans=0, acknowledged=0, steps=0, xs_calls=0, blocked=0)
    session = run.session
    land = job['case']['name'] == standard.SCOPE
    if land:
        require(script and opts['source'] == 'sim' and job['opponent'] == 'official',
                'standard domain requires the original script')
        replay.check_world(session._world)
        script['history'] = []
    tap = None
    if job['stage'] == 'independent':
        replay.check_world(session._world)
        tap = sampling.Tap()
        tap.start(run)
    while not session.done:
        if expected is not None:
            require(len(run.tape) < len(expected), 'truncated tape')
        tick = session.tick
        run.step()
        if script is not None:
            settle(run, other, tick, script)
        if expected is not None:
            require(digest(run.tape[-1]) == digest(expected[len(run.tape)-1]), 'worker replay diverged')
        if tap is not None:
            tap.step(run, False)
        if economy is None and session.time >= opts['economy_s']:
            stats = games._outcomes(run, seat)
            economy = dict(second=session.time, **{k: stats[k] for k in (
                'workers', 'income', 'military', 'losses', 'age', 'opportunities', 'completed')})
    require(expected is None or len(expected) == len(run.tape), 'steps after terminal')
    snapshot = run.snapshot()
    final, frames = terminal.capture(run, snapshot, tap)
    if land:
        raw = standard_evidence.capture(session._world)
        final['standard'] = digest(raw)
    inputs = {}
    if sample:
        inputs['ppo'] = [data.episode(run, seat, 'ppo', behavior=run.players[seat]['sha256'],
                                      lam=opts['lam'], gamma=opts['gamma'])]
    doc = dict(snapshot=terminal.attach(snapshot, final, frames), terminal=final, global_frames=frames,
               execution=run.ledger.rows, jobs=run.ledger.jobs,
               decisions=run.decisions, script=script)
    if land:
        doc['standard'] = raw
    summary = dict(job=job, pool=actors.identity, engine=actors.engine, source=opts['source'],
                   actor=run.players[seat]['sha256'], opponent_id=run.players[other]['sha256'],
                   match=run.match, hash=session.checksum, seconds=session.time, status=session.turn.status,
                   winners=list(session.turn.winners), ending=run.ending, economy=economy,
                   subject=games._outcomes(run, seat), opponent=games._outcomes(run, other),
                   evidence=digest(doc), recording=digest(inputs))
    return summary, doc, inputs


def _one(parent, root, actors, job, options, cached, reply):
    guard.die_with(parent)
    archive._init_worker()
    folder = parents._folder(root, actors, job, options)
    try:
        expected = None
        if cached:
            stored = archive.read(folder/'summary.json.gz')
            require(stored['artifact'] == folder.name and digest(stored['job']) == digest(job), 'foreign job')
            doc = archive.read(folder/'evidence.json.gz', stored['evidence'])
            recording = archive.read(folder/'recording.json.gz', stored['recording'])
            evidence.check(doc, stored, recording, actors, options)
            expected = terminal.native(doc)['body']['tape']
            del doc, recording
        summary, doc, recording = play(actors, job, options, expected=expected)
        summary['artifact'] = folder.name
        require(any(a['accepted'] for row in doc['execution'] if row['seat'] == job['against']
                    for a in row['receipts']), 'no accepted opponent orders')
        if cached:
            # The full regenerated hash covers every order, decision, payment,
            # VM acknowledgement, terminal fact, global frame and PPO row.
            require(digest(summary) == digest(stored), 'final state or recording diverged')
        else:
            require(archive.write(folder/'evidence.json.gz', doc) == summary['evidence']
                    and archive.write(folder/'recording.json.gz', recording) == summary['recording'],
                    'changed game documents')
            archive.write(folder/'summary.json.gz', summary)
        result = dict(status='verified' if cached else 'published', summary=digest(summary))
    except Exception as exc:
        if guard.full(exc) or isinstance(exc, guard.Paused):
            result = dict(status='paused', error='low-disk' if guard.full(exc) else exc.why)
        elif cached:
            result = dict(status='diverged', error=type(exc).__name__)
        else:
            fail = dict(job=job, pool=actors.identity, status='failure', error=type(exc).__name__)
            archive.write(folder/'failure.json.gz', fail)
            result = dict(status='failure', failure=digest(fail))
    reply.send(dict(result, pid=os.getpid(), parent=parent, artifact=folder.name))
    reply.close()


def dispatch(root, actors, jobs, options, budget, *, cached=False):
    """A short out-of-band acknowledgement binds the parent's read to the actual child."""
    ctx = multiprocessing.get_context('spawn')
    active, pending, replies = {}, list(reversed(jobs)), {}
    parent = os.getpid()
    try:
        while pending or active:
            for child, (job, reader) in list(active.items()):
                if child.exitcode is None:
                    continue
                child.join()
                del active[child]
                folder = parents._folder(root, actors, job, options)
                with reader:
                    if child.exitcode != 0:
                        if not cached and not (folder/'summary.json.gz').exists():
                            archive.write(folder/'failure.json.gz', dict(job=job, pool=actors.identity,
                                                                       status='failure', error='worker-exit'))
                        raise ValueError('worker exited without acknowledgement')
                    result = reader.recv()
                require(result['pid'] == child.pid and result['parent'] == parent
                        and result['artifact'] == folder.name and folder.name not in replies,
                        'foreign worker acknowledgement')
                if result['status'] == 'paused':
                    raise guard.Paused(result['error'])
                if result['status'] == 'failure' and not cached:
                    archive.read(folder/'failure.json.gz', result['failure'])
                    pending.clear()
                else:
                    require(result['status'] == ('verified' if cached else 'published'),
                            'cached trajectory failed replay')
                replies[folder.name] = result
            budget.room(active)
            while pending and len(active) < budget.limits.workers and budget.room(active, start=True):
                job = pending.pop()
                reader, writer = ctx.Pipe(duplex=False)
                args = (parent, root, actors, job, options, cached, writer)
                child = ctx.Process(target=_one, args=args)
                child.start()
                writer.close()
                child.started = time.monotonic()
                active[child] = job, reader
            if active:
                time.sleep(.25)
    finally:
        for child, (_, reader) in active.items():
            child.terminate()
            child.join()
            reader.close()
    return replies


def _read(folder, job, actors, options, expected=None):
    summary = archive.read(folder/'summary.json.gz', expected)
    require(digest(job) == digest(summary['job']) and summary['artifact'] == folder.name, 'wrong cached game')
    doc = archive.read(folder/'evidence.json.gz', summary['evidence'])
    recording = archive.read(folder/'recording.json.gz', summary['recording'])
    return summary, doc, evidence.check(doc, summary, recording, actors, options)


def collect(root, actors, jobs, options, budget, heads, *, create, acknowledgements=None, max_new_games=None):
    schedule = dict(jobs=jobs, pool=actors.identity, entries=actors.entries, engine=actors.engine, settings=options)
    require(jobs and len({digest(j) for j in jobs}) == len(jobs), 'empty or duplicate slate')
    allowed = {parents._folder(root, actors, j, options).name for j in jobs}
    require(not (root/'games').exists() or all(d.is_dir() and d.name in allowed for d in (root/'games').iterdir()),
            'extra or duplicate game directory')
    create = create and not (root/'results.json.gz').exists()
    _commit(root/'schedule.json.gz', schedule, create)
    pending, cached, failures = [], [], []
    for job in jobs:
        folder = parents._folder(root, actors, job, options)
        if (folder/'failure.json.gz').exists():
            require(not (folder/'summary.json.gz').exists(), 'conflicting job receipts')
            fail = archive.read(folder/'failure.json.gz')
            require(digest(fail['job']) == digest(job) and fail['pool'] == actors.identity
                    and fail['status'] == 'failure', 'unbound failure')
            failures.append(fail)
        elif (folder/'summary.json.gz').exists():
            cached.append(job)
        else:
            require(not any((folder/(name+'.json.gz')).exists() for name in ('receipt', 'advice', 'referee')),
                    'lost completed game')
            pending.append(job)
    if failures:
        # Inventory only. A failed slate cannot be used, even with valid survivors.
        # Do not dispatch a replay, publish missing receipts or start another opening.
        completed = []
        for job in cached:
            budget.room()
            folder = parents._folder(root, actors, job, options)
            row, _, receipt = _read(folder, job, actors, options)
            path = folder/'receipt.json.gz'
            if path.exists():
                stored = archive.read(path)
                require(all(digest(stored[k]) == digest(v) for k, v in receipt.items()),
                        'changed completed game receipt')
            completed.append(row)
        raise Failed(completed + failures, len(pending))
    require(not pending or create, 'missing scheduled game')
    if max_new_games is not None:
        require(type(max_new_games) is int and max_new_games > 0, 'invalid game budget')
    # Check the entire existing prefix before launching any unfinished positions.
    replies = dispatch(root, actors, cached, options, budget, cached=True) if cached else {}
    if pending:
        replies.update(dispatch(root, actors, pending[:max_new_games], options, budget))
    if acknowledgements is not None:
        # PIDs are live diagnostics. Do not put them in reproducible archives.
        acknowledgements.extend(replies.values())
    rows, receipts, openings = [], [], {}
    for job in jobs:
        budget.room()
        folder = parents._folder(root, actors, job, options)
        if folder.name not in replies:
            continue
        proof = replies[folder.name]
        if proof['status'] == 'failure':
            failures.append(archive.read(folder/'failure.json.gz', proof['failure']))
            continue
        require(not (folder/'failure.json.gz').exists(), 'conflicting job receipts')
        s, doc, rec = _read(folder, job, actors, options, proof['summary'])
        require(openings.setdefault(job['pair'], rec['opening']) == rec['opening'], 'different paired opening')
        if options['source'] == 'sim':
            actor = actors.models[actors.entries[job['subject']]['controller']['sha256']]
            value, q, referee = heads
            points = evidence.advice(doc['decisions'], job, s['match'], actor, value, q)
            rec['advice'] = _commit(folder/'advice.json.gz', points, create)
            rec['heads'] = dict(pi=actor.sha256, v=value.sha256 if value else None, q=q.sha256 if q else None)
            if job['stage'] == 'independent':
                require(value and q and referee, 'independent scoring needs all four heads')
                forecast = referee.score(doc, s)
                rec['heads']['g'] = referee.key
                rec['referee'] = _commit(folder/'referee.json.gz', forecast, create)
                rec['g_status'] = forecast['status']
                rec['g_support'] = forecast['support']
                rec['g_losses'] = forecast['losses']
        _commit(folder/'receipt.json.gz', rec, create)
        rows.append(s)
        receipts.append(rec)
    if failures:
        raise Failed(rows + failures, len(jobs)-len(rows)-len(failures))
    if max_new_games is not None and len(pending) > max_new_games:
        require(len(rows) == len(cached)+max_new_games, 'missing game within budget')
        raise BudgetReached(rows, len(jobs), len(cached))
    league.verify(actors, jobs, rows)
    _commit(root/'results.json.gz', rows, create)
    return rows, receipts
