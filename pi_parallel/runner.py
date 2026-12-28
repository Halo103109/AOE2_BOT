"""Bounded Linux workers. One accepted CPU pool is inherited read-only, never copied to disk."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import signal
import time
from uuid import uuid4

from pi_match import contract
from training.loop import archive
from training.loop.protocol import digest, fingerprint, require
from training.open_parallel import guard

from .store import POSITIONS, _archive

POLL = .2
JOB_DISK = 64 << 20
INODE_RESERVE = 1024


@dataclass(frozen=True)
class Limits:
    workers: int = 4
    worker_gib: float = 2.
    reserve_gib: float = 1.
    disk_gib: float = 5.
    job_minutes: float = 180.

    def __post_init__(self):
        require(type(self.workers) is int and 1 <= self.workers <= 4, 'expected 1..4 parent workers')
        for n in (self.worker_gib, self.reserve_gib, self.disk_gib, self.job_minutes):
            require(math.isfinite(n) and n > 0, 'resource limits must be positive and finite')


class Budget:
    def __init__(self, root, limits):
        self.root, self.limits = root, limits
        self.peak = dict(active=0, overlap=0, worker_rss=0, sampled_workers_rss=0, coordinator_rss=0)
        self.intervals = []
        self.low = {}
        self.degraded = set()

    def room(self, active=None, *, start=False):
        """Hard floors while running. Charge memory still owed to live children before each start."""
        cpu, free, disk = guard.cpu_slots(), guard.memory(), os.statvfs(self.root)
        available = disk.f_bavail*disk.f_frsize
        for k, n in dict(cpu_slots=cpu, memory=free, disk=available).items():
            self.low[k] = min(n, self.low.get(k, n))
        self.peak['coordinator_rss'] = max(self.peak['coordinator_rss'], guard.usage(os.getpid())[1])
        if cpu < 1:
            raise guard.Paused('low-cpu')
        if free < self.limits.reserve_gib*guard.GIB:
            raise guard.Paused('low-memory')
        if available < self.limits.disk_gib*guard.GIB:
            raise guard.Paused('low-disk')
        if disk.f_files and disk.f_favail < INODE_RESERVE:
            raise guard.Paused('low-inodes')
        rss = []
        for child in (() if active is None else active):
            now, peak, _ = guard.usage(child.pid)
            rss.append(now)
            self.peak['worker_rss'] = max(self.peak['worker_rss'], peak)
            if peak > self.limits.worker_gib*guard.GIB:
                raise guard.Paused('worker-rss')
            if time.monotonic()-child.started > self.limits.job_minutes*60:
                raise guard.Paused('job-timeout')
        self.peak['sampled_workers_rss'] = max(self.peak['sampled_workers_rss'], sum(rss))
        if not start:
            return True
        worker = self.limits.worker_gib*guard.GIB
        owed = sum(max(0, worker-n) for n in rss)
        reasons = []
        if cpu <= len(rss):
            reasons.append('low-cpu')
        if free < self.limits.reserve_gib*guard.GIB + worker + owed:
            reasons.append('low-memory')
        if available < self.limits.disk_gib*guard.GIB + JOB_DISK*(len(rss)+1):
            reasons.append('low-disk')
        if disk.f_files and disk.f_favail < INODE_RESERVE+16*(len(rss)+1):
            reasons.append('low-inodes')
        self.degraded.update(reasons)
        if reasons and not rss:
            raise guard.Paused(reasons[0])
        # PPO supplies the live slots (even [] for synchronous work). A
        # bare room(start=True) is a preflight or fit. Only count grants.
        if not reasons and active is not None:
            self.peak['active'] = max(self.peak['active'], len(rss)+1)
            # Slots include spawn and unreaped time. Only observe() has
            # worker clocks. PPO supplies none, so overlap stays unknown.
            if not self.intervals:
                self.peak['overlap'] = None
        return not reasons

    def observe(self, start_ns, end_ns):
        # A dispatched slot can already be a zombie. Count overlap only inside
        # successful calls to the native game + proof path, never from queue size.
        require(type(start_ns) is type(end_ns) is int and 0 < start_ns <= end_ns <= time.monotonic_ns(),
                'invalid parent interval')
        self.intervals.append((start_ns, end_ns))
        self.peak['overlap'] = max(sum(a <= t < b for a, b in self.intervals) for t, _ in self.intervals)

    def describe(self):
        return dict(limits=vars(self.limits), peak=self.peak, minimum=self.low, degraded=sorted(self.degraded))


def _worker(parent, store, i, attempt):
    try:
        guard.die_with(parent)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        folder = store.check.prepare(store.stage/str(i), create=True)
        start_ns = time.monotonic_ns()
        result = store.check.one(folder, i)
        end_ns = time.monotonic_ns()
        receipt = {k: result[k] for k in ('receipt', 'played_now', 'replayed_now')}
        archive.write(attempt/f'{i}.result.json.gz', dict(receipt, start_ns=start_ns, end_ns=end_ns))
        return 0
    except BaseException as exc:
        # Do not dump model input, environment or a traceback into a public progress line.
        try:
            archive.write(attempt/f'{i}.error.json.gz', dict(error=type(exc).__name__, reason=str(exc)[:512]))
        except OSError as error:
            if guard.full(error):
                return 4
        return 4 if guard.full(exc) else 3


@dataclass
class Child:
    pid: int
    started: float


class ParentFailed(RuntimeError):
    """Stop new dispatch, let healthy siblings finish their proofs."""


class Coordinator:
    """One pending queue. Workers only own stage/I. Only this process can publish or issue another I."""
    def __init__(self, store, budget, say):
        self.store, self.budget, self.say = store, budget, say
        self.active, self.events = {}, []
        self.attempt = store.attempts/uuid4().hex
        self.stopped = False

    def stop(self, *_):
        self.stopped = True

    def _start(self, i):
        require(i not in self.active and i not in self.store.done and i in POSITIONS, 'duplicate dispatch')
        require(len(self.active) < self.budget.limits.workers, 'no available worker')
        require(guard.usage(os.getpid())[2] == 1, 'fork requires a single-threaded CPU coordinator')
        start = time.monotonic()
        parent = os.getpid()
        archive.write(self.attempt/f'{i}.start.json.gz', dict(position=i, job=digest(self.store.plan['jobs'][i-1]),
                                                             started_ns=time.time_ns()))
        pid = os.fork()
        if pid == 0:
            code = 3
            try:
                code = _worker(parent, self.store, i, self.attempt)
            finally:
                os._exit(code)
        self.active[i] = Child(pid, start)
        self.budget.peak['active'] = max(self.budget.peak['active'], len(self.active))
        self.say(dict(event='started', position=i, pid=pid, active=len(self.active)))

    def _reap(self, i, *, abort=None):
        child = self.active[i]
        pid, status, used = os.wait4(child.pid, 0 if abort else os.WNOHANG)
        if not pid:
            return
        del self.active[i]
        code = os.waitstatus_to_exitcode(status)
        peak = used.ru_maxrss*1024
        self.budget.peak['worker_rss'] = max(self.budget.peak['worker_rss'], peak)
        event = dict(position=i, pid=pid, exit=code, peak_rss=peak,
                     elapsed=round(time.monotonic()-child.started, 3),
                     cpu_seconds=round(used.ru_utime+used.ru_stime, 3))
        try:
            if abort:
                event.update(event='interrupted', reason=abort)
                return
            if code == 4:
                raise guard.Paused('low-disk')
            if code:
                raise ParentFailed(f'worker {i} exited {code}, inspect the attempt before resuming')
            if peak > self.budget.limits.worker_gib*guard.GIB:
                raise guard.Paused('worker-rss')
            result = _archive(self.attempt, f'{i}.result.json.gz')
            require(set(result) == {'receipt', 'played_now', 'replayed_now', 'start_ns', 'end_ns'}
                    and fingerprint(result['receipt']) and type(result['played_now']) is bool
                    and result['replayed_now'] is True, 'invalid worker result')
            self.budget.observe(result['start_ns'], result['end_ns'])
            if result['end_ns']-result['start_ns'] > self.budget.limits.job_minutes*60*1e9:
                raise guard.Paused('job-timeout')
            self.budget.room(self.active.values())
            self.store.publish(i, expected=result['receipt'])
            event.update(event='published', **result)
        except BaseException as exc:
            event.update(event='failed', reason=str(exc)[:512])
            raise
        finally:
            self.events.append(event)
            archive.write(self.attempt/f'{i}.end.json.gz', event)
            self.say(event)

    def _abort(self, why):
        # Only our own unreaped children, never another run or a process found by name.
        for child in self.active.values():
            try:
                os.kill(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for i in list(self.active):
            try:
                self._reap(i, abort=why)
            except OSError:
                pass  # e.g. disk full, still reap every other child

    def run(self):
        waiting = [i for i in POSITIONS if i not in self.store.done]
        if not waiting:
            return
        self.attempt.mkdir(mode=0o700)
        archive.write(self.attempt/'run.json.gz', dict(binding=digest(self.store.binding),
                                                       todo=waiting, limits=vars(self.budget.limits)))
        self.say(dict(event='run', attempt=self.attempt.name, todo=waiting, limits=vars(self.budget.limits)))
        signals = {s: signal.signal(s, self.stop) for s in (signal.SIGINT, signal.SIGTERM)}
        failed = None
        try:
            while waiting or self.active:
                if self.stopped:
                    raise guard.Paused('signal')
                for i in list(self.active):
                    try:
                        self._reap(i)
                    except ParentFailed as exc:
                        failed = failed or exc
                        waiting.clear()
                self.budget.room(self.active.values())
                while waiting and not self.stopped and len(self.active) < self.budget.limits.workers:
                    if not self.budget.room(self.active.values(), start=True):
                        break
                    self._start(waiting.pop(0))
                if self.active:
                    time.sleep(POLL)
            if failed:
                raise failed
        except BaseException as exc:
            self._abort(str(exc)[:256])
            raise
        finally:
            for sig, handler in signals.items():
                signal.signal(sig, handler)
            archive.write(self.attempt/'resources.json.gz', self.budget.describe())


def execute(store, budget, say, *, create):
    recovered = store.recover(create=create, poll=budget.room)
    cached = sorted(store.done)
    scheduler = Coordinator(store, budget, say)
    if create:
        scheduler.run()
    budget.room()
    report = store.finish(create=create, poll=budget.room)
    return dict(schema='ab.pi-parallel.run.v1', **contract.FLAGS, plan=store.check.binding['plan'],
                attempt=scheduler.attempt.name if scheduler.events else None, resources=budget.describe(),
                recovered=recovered, reused=cached, events=scheduler.events,
                report=report, comparison=digest(report))
