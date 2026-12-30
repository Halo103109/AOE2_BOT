"""One Runner per scheduled job. Only an interrupted publication can require tape recovery."""
from functools import partial
import time

from four_net import standard_evidence, terminal
from pi_parallel.store import TEMP, _directory, _file, _sync
from pi_ppo import parents
from training.loop import archive, data, games, league
from training.loop.protocol import digest, require, unseal
from training.referee_data import replay, sampling

from . import domain, evidence, resources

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
    if not folder.exists() and not folder.is_symlink():
        return 0
    _directory(folder)
    names = {f.name for f in folder.iterdir() if not TEMP.fullmatch(f.name)}
    require(names == set(PARTS[:len(names)]), 'unexpected or incomplete game prefix')
    for name in names:
        _file(folder/name)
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


def _one(root, actors, opts, i, job):
    return _publish(root, actors, job, opts)


def _verify(root, actors, opts, i, job):
    folder = parents._folder(root, actors, job, opts)
    require(_prefix(folder) == len(PARTS), 'HOLD: missing published evidence')
    # The native receipt pins the summary, which pins the recording and evidence.
    # Recompute all three links, not just the worker's receipt hash.
    _, receipt = parents._check(root, actors, job, opts)
    return digest(receipt)


def _schedule(actors, jobs, opts):
    return dict(jobs=jobs, pool=actors.identity, entries=actors.entries, engine=actors.engine, settings=opts)


class Dispatch(resources.ResourceDispatch):
    def __init__(self, root, actors, jobs, opts, budget, done):
        self.actors, self.opts = actors, opts
        super().__init__(root, jobs, budget, done, binding=digest(_schedule(actors, jobs, opts)),
                         worker=partial(_one, root, actors, opts), verify=partial(_verify, root, actors, opts))


def prepare(root, actors, jobs, opts, budget, *, create):
    """Check the entire existing slate before authorizing any work on missing positions."""
    schedule = _schedule(actors, jobs, opts)
    path = root/'schedule.json.gz'
    if not path.exists():
        require(create and not (root/'games').exists() and not (root/'results.json.gz').exists(),
                'missing game schedule')
        archive.write(path, schedule)
    archive.read(path, digest(schedule))
    folders = [parents._folder(root, actors, j, opts) for j in jobs]
    require(len(set(folders)) == len(jobs) and len(jobs) in (8, 12)
            and set((root/'games').glob('*')) <= set(folders), 'foreign game')

    def checked():
        records = resources.verified(root, jobs, budget.limits, binding=digest(schedule),
                                     verify=partial(_verify, root, actors, opts))
        complete = {i for i, folder in enumerate(folders, 1) if _prefix(folder) == len(PARTS)}
        require(complete == set(records), 'HOLD: published game without matching resource qualification')
        return complete

    done = checked()
    if len(done) < len(jobs):
        require(create and not (root/'results.json.gz').exists(), 'missing published game')
        for i in sorted(done):
            budget.room()
            row, _ = parents._check(root, actors, jobs[i-1], opts)
            evidence.diagnostics(root, actors, [row], opts, budget)
        Dispatch(root, actors, jobs, opts, budget, done).run()
        require(len(checked()) == len(jobs), 'unfinished slate')
