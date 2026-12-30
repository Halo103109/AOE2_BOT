"""One spawn queue, with parent-owned, immutable resource qualification per position."""
from contextlib import ExitStack
import multiprocessing
import os
import re
import resource
import time
from types import SimpleNamespace

from pi_parallel import runner
from pi_parallel.store import POSITIONS, TEMP, _archive, _directory, _locked, _sync
from training.loop import archive
from training.loop.protocol import digest, fingerprint, require
from training.open_parallel import guard


def _limits(limits):
    require(isinstance(limits, runner.Limits) and limits.worker_gib <= 2 and limits.job_minutes <= 180,
            'invalid or relaxed worker limits')
    return vars(limits).copy()


def qualify(report, *, job, receipt, limits, observed_ns):
    """Check a worker report against independent parent digests. All clocks are monotonic ns.

    The observation was taken by the receiving parent, not the verifier's current boot.
    Persist the raw report too: a self-consistent qualification alone is not evidence.
    """
    caps = _limits(limits)
    require(type(report) is dict and set(report) == {'job', 'receipt', 'recovery', 'start', 'end', 'rss'}
            and fingerprint(job) and fingerprint(receipt) and report['job'] == job and report['receipt'] == receipt
            and type(report['recovery']) is bool, 'wrong worker acknowledgement or parent receipt')
    start, end, rss = report['start'], report['end'], report['rss']
    require(all(type(x) is int and x > 0 for x in (start, end, rss, observed_ns))
            and start < end <= observed_ns, 'invalid parent resource measurements')
    if rss > limits.worker_gib*guard.GIB:
        raise guard.Paused('worker-rss')
    if end-start > limits.job_minutes*60*10**9:
        raise guard.Paused('job-timeout')
    return dict(**report, observed_ns=observed_ns, limits=caps, report=digest(report))


def _binding(binding, jobs, limits):
    _limits(limits)
    require(fingerprint(binding) and len(jobs) in POSITIONS and len({digest(j) for j in jobs}) == len(jobs),
            'invalid manifest or job list')
    return dict(manifest=binding, jobs=digest(jobs))


def _run(attempt, bound, jobs, limits):
    run = _archive(attempt, 'run.json.gz')
    todo = run['todo']
    require(type(todo) is list and todo and all(type(i) is int and 1 <= i <= len(jobs) for i in todo)
            and todo == sorted(set(todo)) and digest(run) == digest(dict(
                binding=digest(bound), todo=todo, limits=_limits(limits))), 'wrong resource run or limits')
    return run


def _dispatch(attempt, run, binding, i, job, pid, launch_ns):
    require(i in run['todo'] and type(pid) is int and pid > 0 and type(launch_ns) is int and launch_ns > 0,
            'wrong worker identity')
    return dict(attempt=attempt.name, manifest=binding, run=digest(run), position=i,
                job=digest(job), pid=pid, launch_ns=launch_ns)


def _check(attempt, run, binding, i, job, limits, verify):
    start = _archive(attempt, f'{i}.start.json.gz')
    end = _archive(attempt, f'{i}.end.json.gz')
    expected = _dispatch(attempt, run, binding, i, job, start['pid'], start['launch_ns'])
    require(digest(start) == digest(expected) and set(end) == {'dispatch', 'pid', 'report', 'observed_ns', 'sampled_peak'}
            and end['dispatch'] == digest(start) and type(end['pid']) is int and end['pid'] == start['pid'],
            'mismatched resource dispatch or PID')
    result = qualify(end['report'], job=digest(job), receipt=verify(i, job), limits=limits,
                     observed_ns=end['observed_ns'])
    require(start['launch_ns'] <= result['start'] and type(end['sampled_peak']) is int
            and end['sampled_peak'] >= 0, 'invalid dispatch clock or sampled RSS')
    if end['sampled_peak'] > limits.worker_gib*guard.GIB:
        raise guard.Paused('worker-rss')
    if end['observed_ns']-start['launch_ns'] > limits.job_minutes*60*10**9:
        raise guard.Paused('job-timeout')
    return dict(**result, manifest=binding, attempt=attempt.name, position=i, pid=start['pid'],
                launch_ns=start['launch_ns'], sampled_peak=end['sampled_peak'],
                dispatch=digest(start), acknowledgement=digest(end), run=digest(run))


def _names(folder):
    if not folder.exists() and not folder.is_symlink():
        return set()
    _directory(folder)
    return {f.name for f in folder.iterdir() if not TEMP.fullmatch(f.name)}


def verified(root, jobs, limits, *, binding, verify):
    """Read-only. Rebuild qualifications from dispatches and independently checked evidence.

    The caller must also compare the returned positions to its own complete artifacts.
    An interrupted start alone is never done. No end or qualification is synthesized.
    """
    bound = _binding(binding, jobs, limits)
    with ExitStack() as stack:
        leases = _names(root/'workers')
        require(leases <= {str(i) for i in range(1, len(jobs)+1)}, 'invalid resource lease')
        for name in sorted(leases):
            stack.enter_context(_locked(root/'workers'/name, 'worker-still-running'))
        return _verified(root, jobs, limits, bound, binding, verify)


def _verified(root, jobs, limits, bound, binding, verify):
    result = {}
    for name in sorted(_names(root/'attempts')):
        require(re.fullmatch('[0-9a-f]{32}', name), 'invalid resource attempt')
        attempt = root/'attempts'/name
        names = _names(attempt)
        if not names:
            continue
        run = _run(attempt, bound, jobs, limits)
        allowed = {'run.json.gz', 'resources.json.gz'}
        for i in run['todo']:
            first, last = f'{i}.start.json.gz', f'{i}.end.json.gz'
            allowed.update((first, last))
            if last not in names:
                if first in names:
                    start = _archive(attempt, first)
                    expected = _dispatch(attempt, run, binding, i, jobs[i-1], start['pid'], start['launch_ns'])
                    require(digest(start) == digest(expected), 'invalid interrupted dispatch')
                continue
            require(first in names and i not in result, 'HOLD: missing dispatch or duplicate resource report')
            record = _check(attempt, run, binding, i, jobs[i-1], limits, verify)
            require((root/'qualified'/f'{i}.json.gz').is_file(), 'HOLD: missing resource qualification')
            result[i] = _archive(root/'qualified', f'{i}.json.gz', digest(record))
        require(names <= allowed, 'unexpected resource report')
    require(_names(root/'qualified') == {f'{i}.json.gz' for i in result},
            'HOLD: missing or foreign resource report')
    return result


def _worker(parent, worker, i, job, pipe, lease):
    guard.die_with(parent)
    archive._init_worker()
    # The parent must durably record the real spawn PID before any material can be written.
    with pipe, _locked(lease, 'worker-still-running'):
        require(pipe.recv() == (os.getpid(), i, digest(job)), 'wrong dispatch authorization')
        started = time.monotonic_ns()
        result = worker(i, job)
        require(type(result) is dict and set(result) == {'job', 'receipt', 'recovery'}
                and fingerprint(result['job']) and fingerprint(result['receipt'])
                and type(result['recovery']) is bool, 'invalid worker result')
        pipe.send((os.getpid(), dict(result, start=started, end=time.monotonic_ns(),
                                     rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))


class ResourceDispatch(runner.Coordinator):
    """Native bounded queue. Only worker(i, job) crosses the spawn boundary.

    verify(i, job) returns the SHA-256 of the local, independently checked receipt.
    publish(i, job, qualification) is an optional parent callback after durable acceptance.
    """
    def __init__(self, root, jobs, budget, done, *, binding, worker, verify, publish=None):
        bound = _binding(binding, jobs, budget.limits)
        require(all(type(i) is int and 1 <= i <= len(jobs) for i in done), 'invalid completed positions')
        self.root, self.jobs, self.binding = root, jobs, binding
        self.worker, self.verify, self.publish = worker, verify, publish
        self.pipes = {}
        store = SimpleNamespace(attempts=root/'attempts', binding=bound,
                                done=set(done) | {i for i in POSITIONS if i > len(jobs)})
        store.attempts.mkdir(exist_ok=True)
        _directory(store.attempts)
        super().__init__(store, budget, lambda event: None)

    def run(self):
        with _locked(self.store.attempts, 'dispatcher-busy'):
            prior = verified(self.root, self.jobs, self.budget.limits, binding=self.binding, verify=self.verify)
            require(set(prior) == {i for i in self.store.done if i <= len(self.jobs)},
                    'unverified completed positions')
            return super().run()

    def _start(self, i):
        require(i not in self.active and i not in self.store.done and len(self.active) < self.budget.limits.workers,
                'invalid resource dispatch')
        run = _run(self.attempt, self.store.binding, self.jobs, self.budget.limits)
        ctx = multiprocessing.get_context('spawn')
        lease = self.root/'workers'/str(i)
        lease.mkdir(parents=True, exist_ok=True)
        _directory(lease)
        reader, writer = ctx.Pipe()
        job = self.jobs[i-1]
        child = ctx.Process(target=_worker, args=(os.getpid(), self.worker, i, job, writer, lease))
        launch = time.monotonic_ns()
        with writer:
            child.start()
        child.started, child.peak_rss = launch/10**9, 0
        self.active[i], self.pipes[i] = child, reader
        start = _dispatch(self.attempt, run, self.binding, i, job, child.pid, launch)
        child.dispatch = archive.write(self.attempt/f'{i}.start.json.gz', start)
        _sync(self.attempt)
        _sync(self.store.attempts)
        reader.send((child.pid, i, digest(job)))

    def _reap(self, i, *, abort=None):
        child = self.active[i]
        child.peak_rss = max(child.peak_rss, guard.usage(child.pid)[1])
        if not abort and child.exitcode is None:
            return
        child.join()
        del self.active[i]
        with self.pipes.pop(i) as reader:
            if abort:
                return
            if child.exitcode:
                raise runner.ParentFailed(f'worker failed at position {i}')
            pid, reply = reader.recv()
        observed = time.monotonic_ns()
        require(type(pid) is int and pid == child.pid, 'wrong live worker PID')
        end = dict(dispatch=child.dispatch, pid=pid, report=reply, observed_ns=observed,
                   sampled_peak=child.peak_rss)
        archive.write(self.attempt/f'{i}.end.json.gz', end)
        _sync(self.attempt)
        job = self.jobs[i-1]
        run = _run(self.attempt, self.store.binding, self.jobs, self.budget.limits)
        record = _check(self.attempt, run, self.binding, i, job, self.budget.limits, self.verify)
        require(record['acknowledgement'] == digest(end), 'changed worker acknowledgement')
        self.budget.observe(record['start'], record['end'])
        self.budget.peak['worker_rss'] = max(self.budget.peak['worker_rss'], record['rss'], child.peak_rss)
        target = self.root/'qualified'
        target.mkdir(exist_ok=True)
        _directory(target)
        archive.write(target/f'{i}.json.gz', record)
        _sync(target)
        _sync(self.root)
        if self.publish is not None:
            self.publish(i, job, record)
