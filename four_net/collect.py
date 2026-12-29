"""One real Runner per duel. External seats scan and settle without invented menu rows."""
from __future__ import annotations

import multiprocessing
import os
import time
from dataclasses import dataclass

from pi_ppo import parents
from pi_ppo.cycle import _commit
from training.loop import archive, data, engines, games, league, pool
from training.loop.protocol import digest, fingerprint, require
from training.open_parallel import guard
from training.referee_data import replay, sampling, schema

from . import curriculum, evidence, g_archive, publication, standard, standard_evidence, terminal
from .rechecks import GameBudget


class Failed(Exception):
    """Report a partial slate without submitting its survivors to fitting or scoring."""
    def __init__(self, records, pending):
        self.details = dict(counts=curriculum.counts(records), pending=pending,
                            failures=[dict(opponent=s['job']['opponent'], family=s['job']['family'],
                                           reverse=s['job']['reverse'], error=s['error'],
                                           phase=s.get('phase'), quarantine=s.get('quarantine'))
                                      for s in records if s['status'] == 'failure'])


class BudgetReached(guard.Paused):
    def __init__(self, rows, total, cached, reused, recovered_replays=0):
        super().__init__('new-game-budget-reached')
        self.details = dict(counts=curriculum.counts(rows), pending=total-len(rows),
                            replayed=cached-reused+recovered_replays, reused=reused, published=len(rows)-cached)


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


def _one(parent, root, actors, job, options, cached, reply, recovery=None, manifest=None):
    guard.die_with(parent)
    archive._init_worker()
    folder = parents._folder(root, actors, job, options)
    phase, raw = 'play', None
    try:
        expected = None
        if cached:
            stored, doc, _ = _read(folder, job, actors, options, manifest=manifest)
            expected = terminal.native(doc)['body']['tape']
            del doc
        elif recovery is not None:
            state, expected = publication.interrupted(folder, actors, job, options)
            require(state == recovery, 'changed interrupted game')
        summary, doc, recording = play(actors, job, options, expected=expected)
        phase = 'validation'
        raw = dict(summary=summary, evidence=doc, recording=recording)
        summary['artifact'] = folder.name
        league.verify(actors, [job], [summary])
        evidence.check(doc, summary, recording, actors, options)
        if cached:
            # The full regenerated hash covers every order, decision, payment,
            # VM acknowledgement, terminal fact, global frame and PPO row.
            require(digest(summary) == digest(stored), 'final state or recording diverged')
        else:
            phase = 'publication'
            if job['case']['name'] == standard.SCOPE:
                hashes = dict(summary=digest(summary), evidence=summary['evidence'], recording=summary['recording'])
                intent = publication.intent(folder, actors, job, options, hashes, manifest)
                if recovery is not None:
                    require(digest(intent) == recovery['receipt'], 'interrupted game diverged')
                archive.write(folder/publication.INTENT, intent)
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
            fail = dict(job=job, pool=actors.identity, status='failure', error=type(exc).__name__, phase=phase)
            if phase == 'validation' and type(exc) is ValueError:
                # Local diagnostics only. Neither the pipe nor the CLI echoes parser or input text.
                fail['reason'] = str(exc)[:180]
            publication.isolate(folder, fail, raw)
            result = dict(status='failure', failure=digest(fail), error=fail['error'], phase=phase)
    reply.send(dict(result, pid=os.getpid(), parent=parent, artifact=folder.name))
    reply.close()


def dispatch(root, actors, jobs, options, budget, *, cached=False, allowance=None, recoveries=None):
    """A short out-of-band acknowledgement binds the parent's read to the actual child."""
    ctx = multiprocessing.get_context('spawn')
    active, pending, replies = {}, list(reversed(jobs)), {}
    parent = os.getpid()
    require(not recoveries or allowance and not cached, 'recovery without game budget')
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
                        if cached or (folder/'summary.json.gz').exists():
                            raise ValueError('worker exited without acknowledgement')
                        marker = publication.failure_marker(folder)
                        if marker:
                            key = digest(archive.read(marker))
                        elif (folder/publication.INTENT).exists():
                            raise guard.Paused('interrupted-game-publication')
                        else:
                            fail = dict(job=job, pool=actors.identity, status='failure', error='worker-exit')
                            key = archive.write(folder/'failure.json.gz', fail)
                        replies[folder.name] = dict(status='failure', failure=key, artifact=folder.name)
                        pending.clear()
                        continue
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
                    if cached and allowance:
                        allowance.verified(folder.name, result['summary'])
                replies[folder.name] = result
            budget.room(active)
            while pending and len(active) < budget.limits.workers and budget.room(active, start=True):
                # A failure may already be on the pipe while the child is exiting.
                if any(reader.poll() for _, reader in active.values()):
                    break
                job = pending.pop()
                recovery = recoveries[parents._folder(root, actors, job, options).name] if recoveries else None
                replaying = cached or (recovery is not None and recovery['kind'] == 'replay')
                if allowance:
                    allowance.check_start(replaying)
                reader, writer = ctx.Pipe(duplex=False)
                args = (parent, root, actors, job, options, cached, writer, recovery,
                        allowance.manifest if allowance else None)
                child = ctx.Process(target=_one, args=args)
                child.start()
                if allowance:
                    allowance.started(replaying)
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


def _read(folder, job, actors, options, expected=None, *, manifest=None):
    if job['case']['name'] == standard.SCOPE:
        # Apply the same file and link checks before either reader opens a parent.
        require(publication.FAILURE not in g_archive.files(folder), 'failed standard game')
    summary = archive.read(folder/'summary.json.gz', expected)
    require(digest(job) == digest(summary['job']) and summary['artifact'] == folder.name, 'wrong cached game')
    publication.check(folder, actors, job, options, summary, manifest)
    doc = archive.read(folder/'evidence.json.gz', summary['evidence'])
    recording = archive.read(folder/'recording.json.gz', summary['recording'])
    return summary, doc, evidence.check(doc, summary, recording, actors, options)


@dataclass
class Slate:
    schedule: dict
    pending: list
    cached: dict
    recoveries: dict
    manifest: str | None

    @property
    def new_starts(self):
        return sum(r['kind'] == 'new' for r in self.recoveries.values())


def inventory(root, actors, jobs, options, budget, *, create, manifest=None):
    """Read the entire batch before granting even one worker slot."""
    schedule = dict(jobs=jobs, pool=actors.identity, entries=actors.entries, engine=actors.engine, settings=options)
    require(jobs and len({digest(j) for j in jobs}) == len(jobs), 'empty or duplicate slate')
    if any(j['case']['name'] == standard.SCOPE for j in jobs):
        require(fingerprint(manifest), 'missing standard publication manifest')
    allowed = {parents._folder(root, actors, j, options).name for j in jobs}
    require(not (root/'games').exists() or all(d.is_dir() and d.name in allowed for d in (root/'games').iterdir()),
            'extra or duplicate game directory')
    scheduled = (root/'schedule.json.gz').exists()
    if scheduled:
        _commit(root/'schedule.json.gz', schedule, False)
    pending, cached, failures, recoveries = [], {}, [], {}
    for job in jobs:
        folder = parents._folder(root, actors, job, options)
        if publication.failure_marker(folder):
            failures.append(publication.failure(folder, job, actors))
        elif (folder/'summary.json.gz').exists():
            budget.room()
            require(not (folder/'quarantine').exists(), 'quarantined game published')
            row, _, receipt = _read(folder, job, actors, options, manifest=manifest)
            path = folder/'receipt.json.gz'
            if path.exists():
                stored = archive.read(path)
                require(all(digest(stored[k]) == digest(v) for k, v in receipt.items()),
                        'changed completed game receipt')
                if 'advice' in stored:
                    archive.read(folder/'advice.json.gz', stored['advice'])
            cached[folder.name] = row
        elif (folder/publication.INTENT).exists():
            require(scheduled and job['case']['name'] == standard.SCOPE, 'unbound game publication')
            budget.room()
            try:
                recoveries[folder.name], _ = publication.interrupted(folder, actors, job, options)
            except (ValueError, KeyError, TypeError, IndexError, OSError, EOFError) as exc:
                # Quarantine in place. Inventory can be read-only, even on a full disk.
                raise ValueError('quarantined game publication '+folder.name) from exc
        else:
            require(publication.empty(folder), 'lost completed game or unknown publication')
            pending.append(job)
    if failures:
        raise Failed(list(cached.values()) + failures, len(pending)+len(recoveries))
    require(scheduled or (create and not cached), 'lost game schedule')
    require(not (pending or recoveries) or create, 'missing scheduled game')
    if (root/'results.json.gz').exists():
        _commit(root/'results.json.gz', list(cached.values()), False)
    return Slate(schedule, pending, cached, recoveries, manifest)


def collect(root, actors, jobs, options, budget, heads, *, create, acknowledgements=None,
            max_new_games=None, max_replay_games=0, allowance=None):
    create = create and not (root/'results.json.gz').exists()
    if allowance is None and max_new_games is not None:
        allowance = GameBudget(max_new_games, max_replay_games)
    manifest = allowance.manifest if allowance else None
    slate = inventory(root, actors, jobs, options, budget, create=create, manifest=manifest)
    hits = allowance.stage(slate) if allowance else set()
    cached = slate.cached
    # Archive JSON is canonically sorted. Run with the original settings and
    # task order, including nested configuration keys used by the simulator.
    missing = cached.keys()-hits
    todo = [job for job in jobs if parents._folder(root, actors, job, options).name in missing]
    pending = slate.pending[:allowance.remaining('new')-slate.new_starts if allowance else None]
    if not pending and slate.pending and not todo and not slate.recoveries:
        raise BudgetReached(list(cached.values()), len(jobs), len(cached), len(hits))
    _commit(root/'schedule.json.gz', slate.schedule, create)
    rows, receipts, openings = {}, {}, {}

    def finish(job, expected):
        budget.room()
        folder = parents._folder(root, actors, job, options)
        require(not publication.failure_marker(folder), 'conflicting job receipts')
        s, doc, rec = _read(folder, job, actors, options, expected, manifest=manifest)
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
        rows[digest(job)] = s
        receipts[digest(job)] = rec

    def run(batch, cached, recoveries=None):
        replies = dispatch(root, actors, batch, options, budget, cached=cached, allowance=allowance,
                           recoveries=recoveries)
        if acknowledgements is not None:
            acknowledgements.extend(replies.values())
        if any(r['status'] == 'failure' for r in replies.values()):
            # Recount all survivors, including those in flight at the first failure.
            inventory(root, actors, jobs, options, budget, create=create, manifest=manifest)
            raise ValueError('missing worker failure receipt')
        require(len(replies) == len(batch), 'missing worker acknowledgement')
        return replies

    # Verify the entire prefix, including derived receipts, before new dispatch.
    replies = run(todo, True) if todo else {}
    for key, row in cached.items():
        expected = digest(row)
        require(key in hits or replies[key]['summary'] == expected, 'changed replay summary')
        finish(row['job'], expected)
    interrupted = [j for j in jobs if parents._folder(root, actors, j, options).name in slate.recoveries]
    for batch, recoveries in ((interrupted, slate.recoveries), (pending, None)):
        if not batch:
            continue
        replies = run(batch, False, recoveries)
        for job in batch:
            key = parents._folder(root, actors, job, options).name
            finish(job, replies[key]['summary'])
    if len(pending) < len(slate.pending):
        raise BudgetReached(rows.values(), len(jobs), len(cached), len(hits), len(interrupted)-slate.new_starts)
    # Parallel interruption can leave holes in the original schedule.
    rows = [rows[digest(job)] for job in jobs]
    receipts = [receipts[digest(job)] for job in jobs]
    league.verify(actors, jobs, rows)
    _commit(root/'results.json.gz', rows, create)
    return rows, receipts
