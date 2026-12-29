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
from training.referee_data import schema

from . import curriculum, evidence


class Failed(Exception):
    """Report a partial slate without submitting its survivors to fitting or scoring."""
    def __init__(self, records, pending):
        self.details = dict(counts=curriculum.counts(records), pending=pending,
                            failures=[dict(opponent=s['job']['opponent'], family=s['job']['family'],
                                           reverse=s['job']['reverse'], error=s['error'])
                                      for s in records if s['status'] == 'failure'])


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
    for key in ('steps', 'xs_calls', 'blocked'):
        proof[key] += report[key]


def play(actors, job, opts):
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
    while not session.done:
        tick = session.tick
        run.step()
        if script is not None:
            settle(run, other, tick, script)
        if economy is None and session.time >= opts['economy_s']:
            stats = games._outcomes(run, seat)
            economy = dict(second=session.time, **{k: stats[k] for k in (
                'workers', 'income', 'military', 'losses', 'age', 'opportunities', 'completed')})
    inputs = {}
    if sample:
        inputs['ppo'] = [data.episode(run, seat, 'ppo', behavior=run.players[seat]['sha256'],
                                      lam=opts['lam'], gamma=opts['gamma'])]
    doc = dict(snapshot=run.snapshot(), execution=run.ledger.rows, jobs=run.ledger.jobs,
               decisions=run.decisions, script=script)
    summary = dict(job=job, pool=actors.identity, engine=actors.engine, source=opts['source'],
                   actor=run.players[seat]['sha256'], opponent_id=run.players[other]['sha256'],
                   match=run.match, hash=session.checksum, seconds=session.time, status=session.turn.status,
                   winners=list(session.turn.winners), ending=run.ending, economy=economy,
                   subject=games._outcomes(run, seat), opponent=games._outcomes(run, other),
                   evidence=digest(doc), recording=digest(inputs))
    return summary, doc, inputs


def _one(parent, root, actors, job, options):
    guard.die_with(parent)
    archive._init_worker()
    folder = parents._folder(root, actors, job, options)
    try:
        summary, doc, recording = play(actors, job, options)
        summary['artifact'] = folder.name
        # The final publication is the commit point. Interrupted writes can only
        # finish with byte-equivalent documents on the same opening.
        require(archive.write(folder/'evidence.json.gz', doc) == summary['evidence']
                and archive.write(folder/'recording.json.gz', recording) == summary['recording'],
                'changed game documents')
        other = job['against']
        if not any(a['accepted'] for row in doc['execution'] if row['seat'] == other for a in row['receipts']):
            archive.write(folder/'failure.json.gz', dict(job=job, pool=actors.identity, status='failure',
                                                         error='no-accepted-opponent-orders'))
            return
        archive.write(folder/'summary.json.gz', summary)
    except Exception as exc:
        if guard.full(exc) or isinstance(exc, guard.Paused):
            raise
        archive.write(folder/'failure.json.gz', dict(job=job, pool=actors.identity, status='failure',
                                                     error=type(exc).__name__))


def dispatch(root, actors, jobs, options, budget):
    """Budget.room needs live PIDs, even when there is just one worker."""
    ctx = multiprocessing.get_context('spawn')
    active, pending = {}, list(reversed(jobs))
    try:
        while pending or active:
            for child, job in list(active.items()):
                if child.exitcode is None:
                    continue
                child.join()
                del active[child]
                require(child.exitcode == 0, 'interrupted worker, resume the same manifest')
                if (parents._folder(root, actors, job, options)/'failure.json.gz').exists():
                    pending.clear()
            budget.room(active)
            while pending and len(active) < budget.limits.workers and budget.room(active, start=True):
                job = pending.pop()
                child = ctx.Process(target=_one, args=(os.getpid(), root, actors, job, options))
                child.start()
                child.started = time.monotonic()
                active[child] = job
            if active:
                time.sleep(.25)
    finally:
        for child in active:
            child.terminate()
            child.join()


def collect(root, actors, jobs, options, budget, heads, *, create):
    schedule = dict(jobs=jobs, pool=actors.identity, entries=actors.entries, engine=actors.engine, settings=options)
    _commit(root/'schedule.json.gz', schedule, create)
    pending, failures = [], []
    for job in jobs:
        folder = parents._folder(root, actors, job, options)
        if (folder/'failure.json.gz').exists():
            failures.append(job)
        elif not (folder/'summary.json.gz').exists():
            pending.append(job)
    if pending and create and not failures and not (root/'results.json.gz').exists():
        dispatch(root, actors, pending, options, budget)
    rows, receipts, openings = [], [], {}
    # Dispatch stops on a recorded exception. Keep the failed position and all
    # unfinished positions separate from the completed simulator outcomes.
    failures = []
    for job in jobs:
        budget.room()
        folder = parents._folder(root, actors, job, options)
        if (folder/'failure.json.gz').exists():
            fail = archive.read(folder/'failure.json.gz')
            require(fail['job'] == job and fail['pool'] == actors.identity
                    and fail['status'] == 'failure', 'unbound failure')
            failures.append(fail)
            continue
        if not (folder/'summary.json.gz').exists():
            continue
        s = archive.read(folder/'summary.json.gz')
        require(digest(job) == digest(s['job']) and s['artifact'] == folder.name, 'wrong cached game')
        doc = archive.read(folder/'evidence.json.gz', s['evidence'])
        recording = archive.read(folder/'recording.json.gz', s['recording'])
        rec = evidence.check(doc, s, recording, actors, options)
        require(openings.setdefault(job['pair'], rec['opening']) == rec['opening'], 'different paired opening')
        actor = actors.models[actors.entries[job['subject']]['controller']['sha256']]
        points = evidence.advice(doc['decisions'], job, s['match'], actor, *heads)
        rec['advice'] = _commit(folder/'advice.json.gz', points, create)
        _commit(folder/'receipt.json.gz', rec, create)
        rows.append(s)
        receipts.append(rec)
    if failures:
        raise Failed(rows + failures, len(jobs)-len(rows)-len(failures))
    league.verify(actors, jobs, rows)
    _commit(root/'results.json.gz', rows, create)
    return rows, receipts
