"""One Runner per scheduled job. Only an interrupted publication can require tape recovery."""
import multiprocessing
import os
import resource
import time
from types import SimpleNamespace

from four_net import standard_evidence, terminal
from pi_parallel import runner
from pi_parallel.store import POSITIONS, TEMP, _sync
from pi_ppo import parents
from training.loop import archive, data, games, league
from training.loop.protocol import digest, require, unseal
from training.open_parallel import guard
from training.referee_data import replay, sampling

from . import domain, evidence

PARTS = ('evidence.json.gz', 'recording.json.gz', 'summary.json.gz', 'receipt.json.gz')


def _play(actors, job, opts, expected):
    domain.running()
    seat = job['seat']
    sample = opts['tasks'] == ['ppo']
    require(opts['source'] == 'sim' and opts['tasks'] in ([], ['ppo'])
            and (job['split'], job['stage']) == (('train', 'ppo') if sample else ('dev', 'audit')),
            'wrong recording domain')
    run, _ = games.setup(actors, job, period=opts['period'], rules=opts['rules'], book=opts['book'],
                         source='sim', sample=sample, stream=opts.get('stream', 0))
    s = run.session
    replay.check_world(s._world)
    tap = sampling.Tap()
    tap.start(run)
    economy = None
    while not s.done:
        if expected is not None:
            require(len(run.tape) < len(expected), 'truncated interrupted tape')
        run.step()
        if expected is not None:
            require(run.tape[-1] == expected[len(run.tape)-1], 'interrupted tape diverged')
        tap.step(run, False)
        if economy is None and s.time >= opts['economy_s']:
            stats = games._outcomes(run, seat)
            economy = dict(second=s.time, **{k: stats[k] for k in (
                'workers', 'income', 'military', 'losses', 'age', 'opportunities', 'completed')})
    require(expected is None or len(run.tape) == len(expected), 'interrupted tape extends beyond terminal')
    snap = run.snapshot()
    final, frames = terminal.capture(run, snap, tap)
    raw = standard_evidence.capture(s._world)
    damage = [e for e in s._world.events if e['event'] == 'damage']
    final.update(standard=digest(raw), damage=digest(damage))
    doc = dict(snapshot=snap, terminal=final, global_frames=frames, standard=raw, damage=damage,
               terminal_seal=terminal.attach(snap, final, frames)['sha256'],
               execution=run.ledger.rows, jobs=run.ledger.jobs, decisions=run.decisions, branches=[], probes=[])
    inputs = {}
    if sample:
        inputs['ppo'] = [data.episode(run, seat, 'ppo', behavior=run.players[seat]['sha256'],
                                      lam=opts['lam'], gamma=opts['gamma'])]
    summary = dict(job=job, pool=actors.identity, engine=actors.engine, source='sim', probes=[], diagnostics={},
                   actor=run.players[seat]['sha256'], opponent_id=actors.policy_id(job['opponent']),
                   match=run.match, hash=s.checksum, seconds=s.time, status=s.turn.status,
                   winners=list(s.turn.winners), ending=run.ending, economy=economy,
                   subject=games._outcomes(run, seat), opponent=games._outcomes(run, job['against']),
                   evidence=digest(doc), recording=digest(inputs))
    return summary, doc, inputs


def _prefix(folder):
    if not folder.exists():
        return 0
    names = {f.name for f in folder.iterdir() if not TEMP.fullmatch(f.name)}
    require(names == set(PARTS[:len(names)]), 'unexpected or incomplete game prefix')
    return len(names)


def _publish(root, actors, job, opts):
    folder = parents._folder(root, actors, job, opts)
    n = _prefix(folder)
    require(n < len(PARTS), 'already published game')
    tape = None
    if n:
        tape = unseal(archive.read(folder/PARTS[0])['snapshot'])['tape']
        require(tape and all(not f['forced'] for f in tape), 'invalid interrupted game')
    cpu = time.process_time_ns()
    summary, doc, inputs = _play(actors, job, opts, tape)
    cost = time.process_time_ns()-cpu
    summary.update(artifact=folder.name, cpu_ns=archive.read(folder/PARTS[2])['cpu_ns'] if n >= 3 else cost)
    league.verify(actors, [job], [summary])
    evidence.check(doc, summary, actors, opts)
    for name, value in zip(PARTS[:3], (doc, inputs, summary), strict=True):
        if (folder/name).exists():
            archive.read(folder/name, digest(value))
        else:
            archive.write(folder/name, value)
    del inputs, doc
    _, receipt = parents._check(root, actors, job, opts, publish=True)
    _sync(folder)
    return dict(job=digest(job), receipt=digest(receipt), recovery=bool(n))


def _worker(parent, root, actors, job, opts, reply):
    guard.die_with(parent)
    archive._init_worker()
    started = time.monotonic_ns()
    result = _publish(root, actors, job, opts)
    reply.send(dict(result,
                    start=started, end=time.monotonic_ns(), rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    reply.close()


class Dispatch(runner.Coordinator):
    """Use the native bounded queue, signal handling and budget. Spawn safely after CUDA init."""
    def __init__(self, root, actors, jobs, opts, budget, done):
        self.root, self.actors, self.jobs, self.opts = root, actors, jobs, opts
        self.pipes = {}
        store = SimpleNamespace(attempts=root/'attempts', binding=digest([actors.identity, jobs, opts]),
                                done=done | {i for i in POSITIONS if i > len(jobs)})
        store.attempts.mkdir(exist_ok=True)
        super().__init__(store, budget, lambda event: None)

    def _start(self, i):
        ctx = multiprocessing.get_context('spawn')
        reader, writer = ctx.Pipe(duplex=False)
        args = os.getpid(), self.root, self.actors, self.jobs[i-1], self.opts, writer
        child = ctx.Process(target=_worker, args=args)
        child.start()
        writer.close()
        child.started = time.monotonic()
        self.active[i], self.pipes[i] = child, reader

    def _reap(self, i, *, abort=None):
        child = self.active[i]
        if not abort and child.exitcode is None:
            return
        child.join()
        del self.active[i]
        with self.pipes.pop(i) as reader:
            if abort:
                return
            if child.exitcode:
                raise runner.ParentFailed(f'worker failed at position {i}')
            reply = reader.recv()
        job = self.jobs[i-1]
        require(reply['job'] == digest(job), 'wrong worker acknowledgement')
        folder = parents._folder(self.root, self.actors, job, self.opts)
        archive.read(folder/PARTS[-1], reply['receipt'])
        self.budget.observe(reply['start'], reply['end'])
        archive.write(self.attempt/f'{i}.end.json.gz', reply)
        if reply['rss'] > self.budget.limits.worker_gib*guard.GIB:
            raise guard.Paused('worker-rss')
        if reply['end']-reply['start'] > self.budget.limits.job_minutes*60*1e9:
            raise guard.Paused('job-timeout')


def prepare(root, actors, jobs, opts, budget, *, create):
    """Check the entire existing slate before authorizing any work on missing positions."""
    schedule = dict(jobs=jobs, pool=actors.identity, entries=actors.entries, engine=actors.engine, settings=opts)
    path = root/'schedule.json.gz'
    if not path.exists():
        require(create and not (root/'games').exists() and not (root/'results.json.gz').exists(),
                'missing game schedule')
        archive.write(path, schedule)
    archive.read(path, digest(schedule))
    folders = [parents._folder(root, actors, j, opts) for j in jobs]
    require(len(set(folders)) == len(jobs) and len(jobs) in (8, 12)
            and set((root/'games').glob('*')) <= set(folders), 'foreign game')
    done = {i for i, folder in enumerate(folders, 1) if _prefix(folder) == len(PARTS)}
    if len(done) < len(jobs):
        require(create and not (root/'results.json.gz').exists(), 'missing published game')
        for i in sorted(done):
            budget.room()
            row, _ = parents._check(root, actors, jobs[i-1], opts)
            evidence.diagnostics(root, actors, [row], opts, budget)
        Dispatch(root, actors, jobs, opts, budget, done).run()
        require(all(_prefix(folder) == len(PARTS) for folder in folders), 'unfinished slate')
