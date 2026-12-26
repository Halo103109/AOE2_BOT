"""The only writer of a study while several workers play.

Rules that make the study folder equal to that of the original one-process command:

1. Jobs are handed out in the frozen order. At most `ahead` of them lie beyond the first unsettled one.
2. A result is published only after every earlier job of the call is settled, and only if the producer's
   stop rule, asked about the published games alone, still wants that game. This is exactly the moment at
   which the original command would have started it.
3. As soon as the published and the staged games together satisfy the stop rule, nothing new starts.
   More games can never undo that rule.
4. A finished game that rule 2 does not admit stays in its staging folder, is reported as outside the
   boundary, and takes no part in any judgement.
5. A worker that died, was stopped or disagreed with the archive publishes nothing and ends the call
   like a crash of the original command. The next call plays that job again.
6. No label of a game counts before the producer's own checks found the frozen job in its recording: the
   controllers, seats, rules, opening, seed and mirror. That holds for staged games and for those already
   in the study. What the task, the result file or the summary say about themselves is never enough.
7. A game of the study that lacks one of its files is no played game. Such a call only plays those games
   again and adds the missing files. An existing file is compared and never replaced.
8. The rules of the sheet read every cell to name the next one. So rules 6 and 7 hold for all of them before
   those rules are asked, and before every start and publication the files must still be the checked ones,
   see evidence.py. A game that is wrong, incomplete or unchecked never fails, passes or skips a cell.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import zlib

from . import branching, cache, closure, guard, ledger, local, shard_branch, source, worker
from .evidence import CHECK, Evidence
from .source import FORKS, GAME, PARENT, require

TOOL = source.OWN/'tools/loop_open_parallel.py'
LAUNCH = [sys.executable, '-B', str(TOOL), 'worker']
RANK = ('schedule', 'evidence', 'recording', 'failed', 'summary')       # the summary makes a game exist
POLL = .1
INODE_RESERVE = 1024            # files that other programs may still create, as Limits.disk is for bytes
HELPER_MIN_BYTES = 256 * 1024   # avoid spawning helper Python processes for tiny <256 KiB payloads


def _disk_free(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def _inodes_free(path):
    """Files that may still be created, or None on a file system that does not count them."""
    st = os.statvfs(path)
    return st.f_favail if st.f_files else None


class Limits:
    """What this machine may be asked for. Every number is written down with the run."""
    def __init__(self, workers=2, *, ahead=None, worker_gib=2., reserve_gib=1., disk_gib=5., job_minutes=180.):
        most = max(2, guard.cpus()-1)
        require(type(workers) is int and 1 <= workers <= most, f'--workers takes 1 to {most} on this machine')
        ahead = (workers if workers > 1 else 0) if ahead is None else ahead
        require(type(ahead) is int and workers-1 <= ahead <= 4*workers, '--ahead takes workers-1 to 4*workers')
        require(min(worker_gib, job_minutes) > 0 and min(reserve_gib, disk_gib) >= 0, 'invalid resource limit')
        self.workers, self.ahead, self.job_minutes = workers, ahead, job_minutes
        self.worker, self.reserve, self.disk = (int(x*guard.GIB) for x in (worker_gib, reserve_gib, disk_gib))

    def describe(self):
        return dict(vars(self), cpus=guard.cpus(), memory=guard.memory())


class Worker:
    def __init__(self, attempt, process, *, worker_kind=None, run_dir=None):
        self.attempt, self.process, self.begun = attempt, process, time.monotonic()
        self.position, self.why, self.peak, self.now, self.threads = attempt.task['position'], None, 0, 0, 0
        self.worker_kind, self.run_dir = worker_kind, run_dir

    def watch(self):
        self.now, peak, threads = guard.usage(self.process.pid)
        self.peak, self.threads = max(self.peak, peak), max(self.threads, threads)

    def kill(self, why):
        """Ends this worker and its own process group, which nobody else belongs to."""
        self.why = self.why or why
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def ended(self):
        """(exit code, processor seconds) once the process is gone."""
        pid, status, used = os.wait4(self.process.pid, os.WNOHANG)
        if not pid:
            return None
        self.process.returncode = os.waitstatus_to_exitcode(status)
        self.peak = max(self.peak, used.ru_maxrss*1024)
        return self.process.returncode, used.ru_utime+used.ru_stime


class BranchWorker:
    """One isolated OS process running a single Q branch (collect or official replay)."""
    def __init__(self, attempt, position, probe_idx, choice_idx, action, run_dir, process, worker_kind):
        self.attempt, self.position = attempt, position
        self.probe_idx, self.choice_idx, self.action = probe_idx, choice_idx, action
        self.run_dir, self.process, self.worker_kind = Path(run_dir), process, worker_kind
        self.begun = time.monotonic()
        self.why, self.peak, self.now, self.threads = None, 0, 0, 0

    def watch(self):
        self.now, peak, threads = guard.usage(self.process.pid)
        self.peak, self.threads = max(self.peak, peak), max(self.threads, threads)

    def kill(self, why):
        self.why = self.why or why
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def ended(self):
        pid, status, used = os.wait4(self.process.pid, os.WNOHANG)
        if not pid:
            return None
        self.process.returncode = os.waitstatus_to_exitcode(status)
        self.peak = max(self.peak, used.ru_maxrss*1024)
        return self.process.returncode, used.ru_utime+used.ru_stime


class _BranchGame:
    """Coordinator state for one in-flight branch-parallel parent game or fork replay."""
    def __init__(self, attempt, position, job, kind, *, budget_charged=True,
                 probe_plan=None, source_files=None, schedule_desc=None):
        self.attempt, self.position, self.job, self.kind = attempt, position, job, kind
        self.budget_charged = budget_charged
        self.parent_run_dir = None
        self.parent_done = None
        self.probes = {}               # probe_idx -> verified probe manifest (collect) or entry (replay)
        self.probe_plan = probe_plan
        self.source_files = source_files
        self.schedule_desc = schedule_desc
        self.branches_done = {}        # (probe_idx, choice_idx) -> verified branch metadata
        self.recoverable_branches = {} # (probe_idx, choice_idx) -> Path to completed run_dir awaiting parent match
        self.pending_branches = []     # sorted [(probe_idx, choice_idx), ...] ready to run
        self.work_seconds = 0.
        self.cancelled = False
        if probe_plan is not None:
            for entry in probe_plan:
                self.probes[entry['probe_idx']] = entry
                for c_idx in range(len(entry['choices'])):
                    self.pending_branches.append((entry['probe_idx'], c_idx))
            self.pending_branches.sort()


class _Helper:
    """Isolated process for read-only checks, staged closure shards or one authoritative replay.

    A replay is `resumable`: nothing of it is published yet, so it may be given up even when it runs alone.
    """
    def __init__(self, folder, process, payload, *, resumable=False):
        self.folder, self.process, self.begun = folder, process, time.monotonic()
        self.payload, self.resumable = payload, resumable
        self.position, self.jobs = max(payload['positions']), len(payload['positions'])
        self.why, self.peak, self.now, self.threads, self.processor = None, 0, 0, 0, 0.

    def watch(self):
        self.now, peak, threads = guard.usage(self.process.pid)
        self.peak, self.threads = max(self.peak, peak), max(self.threads, threads)

    def kill(self, why=None):
        self.why = self.why or why
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def ended(self):
        pid, status, used = os.wait4(self.process.pid, os.WNOHANG)
        if not pid:
            return None
        self.process.returncode = os.waitstatus_to_exitcode(status)
        self.peak = max(self.peak, used.ru_maxrss*1024)
        return self.process.returncode, used.ru_utime+used.ru_stime


class Coordinator:
    space = None            # the bill of an import, see space.py. Only an import has one

    def __init__(self, part, select, kind, *, engine, profile, limits, upto=None, split=None, retry=False,
                 max_games=None, max_minutes=None, launch=None, say=None, branch_parallel=False):
        require(kind in source.KINDS, 'unknown kind of job')
        self.part, self.kind, self.limits, self.retry = part, kind, limits, retry
        self.launch, self.say = launch or LAUNCH, say or (lambda row: None)
        self.upto, self.split = upto, split
        self.branch_parallel_requested = bool(branch_parallel)
        self.branch_parallel = bool(branch_parallel and limits.workers >= 2 and kind in (GAME, FORKS))
        self.task = dict(select=select, engine=str(Path(engine).resolve()), profile=str(Path(profile).absolute()),
                         base=str(part.base), producer=str(part.source.root), source=part.source.describe(),
                         binding=part.binding(), parent=os.getpid())
        self.budget = part.source.tool.Budget(max_games, max_minutes, self._enough)
        self.desk = ledger.Desk(part.base, part.home)
        self.session = part.session
        self.stats = dict(checked_cached=0, checked_inspected=0, rows_cached=0, rows_computed=0,
                          inspect_workers=0, closure_workers=0)
        part.source.attach_session(self.session, read_cache=part._read_cache, stats=self.stats)
        if part.history is not None:
            self.stats['history'] = part.history.stats
        self.running, self.staged, self.rows, self.settled = {}, {}, {}, set()
        self.branch_running, self.active_games = {}, {}
        self.published, self.outside, self.lost, self.branch_lost = [], [], [], []
        self.halt, self.boundary, self.signals, self._asked = None, False, 0, {}
        self.repair, self.evidence = [], None
        self.reused, self.proofs_landed, self.proofs_waiting = set(), [], {}
        self.peak = dict(workers=0, parent_workers=0, branch_workers=0, together=0, one=0, coordinator=0,
                         total_rss=0, threads=0, memory_left=guard.memory(), disk_left=_disk_free(part.home))
        self.processor = 0.
        self.parent_processor = 0.
        self.branch_processor = 0.
        self.helper_processor = 0.
        self.degraded_count = 0
        self.degradation_reasons = set()
        self.worker_seconds = 0.
        self.parent_worker_seconds = 0.
        self.branch_worker_seconds = 0.
        self.branch_jobs_started = 0
        self.branch_jobs_completed = 0
        self.branch_jobs_reused = 0
        self.parent_jobs_reused = 0
        self.first_start = None
        self.last_publish = None
        self.phases = dict(survey=0., route=0., todo_recover=0., parent_active=0., branch_active=0.,
                           branch_overlap=0., parent_branch_overlap=0., assemble=0., staging=0.,
                           publish=0., closure=0., finish=0.)
        self._helpers = []

    # --- the stop rule ---

    def _finished(self, staged):
        """Asked again only after a game was published or staged."""
        if self.kind != GAME or self.part.watch is None or self.repair:
            return False
        key = len(self.published), tuple(sorted(staged))
        if key not in self._asked:
            self._unmoved()
            self._asked[key] = self.part.finished(staged)
        return self._asked[key]

    def _enough(self):
        return self._finished(self.rows)

    # --- one call ---

    def run(self):
        """Work until the scope is settled, a limit is reached or a worker is lost. Returns plain facts."""
        self.part.claim()
        self._alone()
        self.desk.open(f'{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}-{os.getpid()}', self.part.binding(),
                       recheck=self.part.check_migration)
        before = {s: signal.signal(s, self._signal) for s in (signal.SIGINT, signal.SIGTERM)}
        begun = time.monotonic()
        ru_start = resource.getrusage(resource.RUSAGE_SELF)
        try:
            self.desk.add('start', kind=self.kind, limits=self.limits.describe(), source=self.part.source.describe(),
                          upto=self.upto, split=self.split, retry=self.retry, max_games=self.budget.games,
                          branch_parallel=self.branch_parallel,
                          branch_parallel_requested=self.branch_parallel_requested)
            t0 = time.monotonic()
            self._survey()
            self.phases['survey'] += time.monotonic()-t0
            if self.kind == GAME and not self.repair:
                t0 = time.monotonic()
                self.part.allow()
                self.phases['route'] += time.monotonic()-t0
            t0 = time.monotonic()
            todo = self._todo()
            self._recover(todo)
            if self.kind == GAME:
                self.proofs_waiting = self._waiting_proofs()        # nobody else adds one while this desk is open
                for position in sorted(self.proofs_waiting):
                    self._land_proofs(position)
            self.phases['todo_recover'] += time.monotonic()-t0
            last_tick = time.monotonic()
            while True:
                now_tick = time.monotonic()
                dt = max(0., now_tick - last_tick)
                last_tick = now_tick
                if self.running:
                    self.phases['parent_active'] += dt
                if self.branch_running:
                    self.phases['branch_active'] += dt
                if len(self.branch_running) >= 2:
                    self.phases['branch_overlap'] += dt
                if self.running and self.branch_running:
                    self.phases['parent_branch_overlap'] += dt
                self._reap()
                self._scan_probes()
                self._assemble_ready()
                self._publish(todo)
                self._dispatch(todo)
                if not self.running and not self.branch_running:
                    break
                self._measure()
                time.sleep(POLL)
            self._leave(todo)
            t0 = time.monotonic()
            done = self._finish(todo)
            self.phases['finish'] += time.monotonic()-t0
            seconds = round(time.monotonic()-begun, 3)
            ru_end = resource.getrusage(resource.RUSAGE_SELF)
            coord_cpu = max(0., (ru_end.ru_utime - ru_start.ru_utime) + (ru_end.ru_stime - ru_start.ru_stime))
            sim_seconds = (round(self.last_publish - self.first_start, 3)
                           if self.first_start is not None and self.last_publish is not None else 0.)
            phase_cpu = dict(
                parent=round(self.parent_processor, 3),
                branch=round(self.branch_processor, 3),
                helper=round(self.helper_processor, 3),
                coordinator=round(coord_cpu, 3),
                total=round(self.processor + coord_cpu, 3),
            )
            facts = dict(
                done['parallel'], seconds=seconds, processor_seconds=round(self.processor, 3),
                peak=self.peak, requested_workers=self.limits.workers, observed_workers=self.peak['workers'],
                observed_parent_workers=self.peak['parent_workers'],
                observed_branch_workers=self.peak['branch_workers'],
                branch_parallel=self.branch_parallel,
                branch_parallel_requested=self.branch_parallel_requested,
                jobs_started=self.budget.started, jobs_completed=len(self.published)+len(self.outside),
                branch_jobs_started=self.branch_jobs_started,
                branch_jobs_completed=self.branch_jobs_completed,
                branch_jobs_reused=self.branch_jobs_reused,
                parent_jobs_reused=self.parent_jobs_reused,
                branch_jobs_lost=len(self.branch_lost),
                branch_lost=self.branch_lost,
                degraded=self.degraded_count > 0, degraded_events=self.degraded_count,
                degradation_reasons=sorted(self.degradation_reasons),
                simulation_seconds=sim_seconds, worker_seconds=round(self.worker_seconds, 3),
                parent_worker_seconds=round(self.parent_worker_seconds, 3),
                branch_worker_seconds=round(self.branch_worker_seconds, 3),
                parent_processor_seconds=round(self.parent_processor, 3),
                branch_processor_seconds=round(self.branch_processor, 3),
                phases={k: round(v, 3) for k, v in self.phases.items()},
                phase_cpu=phase_cpu,
                verification=dict(self.stats),
            )
            self.desk.add('end', **facts)
            return dict(done, parallel=facts)
        except BaseException as e:
            self.desk.add('error', error=type(e).__name__, reason=str(e)[:512])
            raise
        finally:
            self._end_helpers()
            for w in self.running.values():
                w.kill('coordinator-stopped')
                w.process.wait()
            for bw in self.branch_running.values():
                bw.kill('coordinator-stopped')
                bw.process.wait()
            for s, old in before.items():
                signal.signal(s, old)
            self.desk.close()

    def _signal(self, *_):
        """The first signal lets running games finish. The second one ends them."""
        self.signals += 1

    def _alone(self):
        found = guard.foreign(self.part.base)
        require(not found, 'an original command may be writing here, wait until it has ended: '
                + ', '.join(f'{tool} (pid {pid})' for pid, tool in found))

    def _helper_workers(self, n_items, total_bytes=None):
        """Bounded safe worker count for independent parallel verification/closure helpers."""
        if n_items <= 1 or self.limits.workers <= 1:
            return 1
        if total_bytes is not None and total_bytes < HELPER_MIN_BYTES:
            return 1
        cap = min(self.limits.workers, n_items, max(1, guard.cpus()))
        free = guard.memory()
        self.peak['memory_left'] = min(self.peak['memory_left'], free)
        if free <= self.limits.reserve:
            self.degraded_count += 1
            self.degradation_reasons.add('memory')
            return 1
        by_mem = max(1, (free - self.limits.reserve) // max(1, self.limits.worker))
        chosen = min(cap, by_mem)
        if chosen < cap:
            self.degraded_count += 1
            self.degradation_reasons.add('memory')
        return chosen

    def _launch_helper(self, name, payload, *, resumable=False):
        folder = self.desk.helper_dir(name)
        try:
            ledger.dump(folder/'task.json', payload)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(folder/'tmp'),
                       **dict.fromkeys(guard.THREADS, '1'))
            with open(folder/'worker.log', 'ab') as log:
                process = subprocess.Popen([*self.launch, str(folder/'task.json')], stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=log, env=env, start_new_session=True)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        helper = _Helper(folder, process, payload, resumable=resumable)
        self._helpers.append(helper)
        return helper

    def _reap_helper(self, helper):
        """Exit code of a helper that is gone, else None. What it used is booked exactly once."""
        ended = helper.ended()
        if ended is None:
            return None
        code, helper.processor = ended
        self._helpers.remove(helper)
        self.processor += helper.processor
        self.helper_processor += helper.processor
        self.peak['one'] = max(self.peak['one'], helper.peak)
        self.peak['threads'] = max(self.peak['threads'], helper.threads)
        return code

    def _helper_result(self, prefix, helper):
        """What a helper reported. One that was killed, failed or left no whole result has none, whatever is there."""
        path, error = helper.folder/'result.json', helper.folder/'error.json'
        if helper.why or helper.process.returncode != 0 or not path.is_file():
            detail, kind = helper.why or f'exit {helper.process.returncode}', None
            if not helper.why and error.is_file():
                facts = ledger.load(error)
                detail, kind = facts.get('reason', 'helper failed'), facts.get('error')
            text = f'{prefix} helper failed: {detail}'
            if kind not in (None, 'OSError', 'MemoryError'):
                raise ValueError(text)              # the helper itself judged its files
            raise guard.Paused(helper.why or ('worker-error' if kind else 'worker-died'), text)
        try:
            result = ledger.load(path)
        except (OSError, ValueError) as e:
            raise ValueError(f'{prefix} helper produced unreadable result: {e}') from e
        require(isinstance(result, dict) and result.get('kind') == prefix and isinstance(result.get('items'), list),
                f'{prefix} helper produced malformed result')
        return result

    def _end_helpers(self):
        """No helper outlives the work it was started for."""
        for h in self._helpers:
            h.kill('coordinator-stopped')
        for h in self._helpers:
            h.process.wait()
            shutil.rmtree(h.folder, ignore_errors=True)
        self._helpers.clear()

    def _run_helpers(self, prefix, tasks):
        """Run a small batch of isolated helper processes via self.launch and collect their results.

        They take the same slots, memory rule and deadline as games. These batches only read or write their own
        folder, and without them this process would do the same work itself, so one may always run. A batch that
        was given up for memory runs again later. The deadline counts per game of a batch.
        """
        waiting, done, folders = list(enumerate(tasks, 1)), {}, []
        number = {}
        handed_off = False
        try:
            while waiting or self._helpers:
                if self.signals:
                    raise guard.Paused('signal', f'stopped by a signal during {prefix}')
                self._spare()
                for h in list(self._helpers):
                    if self._reap_helper(h) is None:
                        continue
                    idx = number.pop(h.process.pid)
                    if h.why == 'low-memory':
                        shutil.rmtree(h.folder, ignore_errors=True)
                        waiting.append((idx, h.payload))
                        waiting.sort(key=lambda pair: pair[0])
                        continue
                    folders.append(h.folder)
                    done[idx] = (h.folder, self._helper_result(prefix, h), h.payload['positions'])
                while waiting and self._active_count() < self.limits.workers and (
                        not self._helpers or self._memory_left_over()):
                    idx, payload = waiting.pop(0)
                    number[self._launch_helper(f'{prefix}-{idx}', payload).process.pid] = idx
                if self._helpers:
                    self._measure()
                    time.sleep(POLL)
            handed_off = True
            return [done[idx] for idx in sorted(done)]
        finally:
            self._end_helpers()
            if not handed_off:
                for folder in folders:
                    shutil.rmtree(folder, ignore_errors=True)

    def _spare(self, size=0):
        """An import asks before every write whether it and the rest of the bill still fit. Other calls have none."""
        if self.space is not None:
            self.space.check(size)

    def _shortage(self, *, extra_disk=0, extra_inodes=0, replay=True):
        """Why this machine may not run even one more replay, or None. Starts and changes nothing."""
        avail, free = _disk_free(self.part.home), guard.memory()
        self.peak['disk_left'] = min(self.peak['disk_left'], avail)
        self.peak['memory_left'] = min(self.peak['memory_left'], free)
        if avail-extra_disk < self.limits.disk:
            return 'low-disk'
        inodes = _inodes_free(self.part.home)
        if inodes is not None and inodes-extra_inodes < INODE_RESERVE:
            return 'low-inodes'
        if replay and guard.cpu_slots() < 1:
            return 'low-cpu'
        if replay and free < self.limits.reserve+self.limits.worker:
            return 'low-memory'
        return None

    def _run_replays(self, prefix, tasks, accept, *, room=None, activity=None, **facts):
        """Authoritative replays of games that are not published, each in a process of its own.

        The rules are those of games: the same slots, every start asks for processor, memory and disk, the
        deadline counts per game, the first signal starts nothing new and the second one ends all. Too little of
        anything never means one replay in this process. It means that the rest waits, see self.halt.

        room() is asked before every start and names what is missing beyond that, or None.
        accept(payload, item, facts) gets each whole report and raises to refuse all of them. Returns
        (replays without a report, most replays at one time). A lost one says nothing about its game.
        """
        waiting, lost, most = list(tasks), [], 0
        try:
            while True:
                for h in list(self._helpers):
                    code = self._reap_helper(h)
                    if code is None:
                        continue
                    row = dict(facts, position=h.position, pid=h.process.pid, exit=code, peak=h.peak, threads=h.threads,
                               processor_seconds=round(h.processor, 3), seconds=round(time.monotonic()-h.begun, 3))
                    try:
                        if activity is not None:
                            row.update(activity.record(h.folder, h.payload, h.process.pid, h.processor))
                        items = self._helper_result(prefix, h)['items']
                        require(len(items) == 1 and isinstance(items[0], dict)
                                and items[0].get('position') == h.position, f'{prefix} helper answered for another game')
                    except ValueError as e:
                        why = h.why or ('worker-error' if (h.folder/'error.json').is_file() else 'worker-died')
                        row.update(why=why, reason=str(e)[:512])
                        self.desk.add('verify_lost', **row)
                        self.say(dict(stage='verify-lost', **row))
                        lost.append(row)
                        self.halt = self.halt or why
                    else:
                        ok = items[0].get('ok') is True
                        # A single fork is never a reusable replay, even after a clean exit.
                        event = 'verify_piece_done' if 'piece' in h.payload else 'verify_done'
                        if 'piece' in h.payload and ok:
                            row['report_digest'] = self.part.source.digest(items[0])
                            if 'row_digest' in items[0]:
                                row['row_digest'] = items[0]['row_digest']
                        self.desk.add(event, ok=ok, **row)
                        self.say(dict(stage=event.replace('_', '-'), ok=ok, **row))
                        accept(h.payload, items[0], row)
                    finally:
                        shutil.rmtree(h.folder, ignore_errors=True)
                if self.signals and not self.halt:
                    self.halt = 'signal'
                if self.signals > 1:
                    for h in self._helpers:
                        h.kill('signal')
                while waiting and not self.halt:
                    slots = min(self.limits.workers, guard.cpu_slots())
                    if slots < self.limits.workers:
                        self.degradation_reasons.add('cpu')
                    if slots < 1 and not self._active_count():
                        self.halt = 'low-cpu'
                    if self._active_count() >= slots or not self._room():
                        break
                    self.halt = self.halt or (room() if room else None)
                    if self.halt:
                        break
                    self._alone()
                    self.part.claim()
                    self._unmoved()
                    payload = waiting.pop(0)
                    h = self._launch_helper(prefix, payload, resumable=True)
                    most = max(most, len(self._helpers))
                    row = dict(facts, position=h.position, pid=h.process.pid)
                    if 'piece' in payload:
                        row['unit'] = shard_branch.piece_name(payload['piece'])
                    self.desk.add('verify_started', **row)
                    self.say(dict(stage='verify-started', **row))
                if not self._helpers:
                    return lost, most
                if activity is not None:
                    activity.sample(self._helpers)
                self._measure()
                time.sleep(POLL)
        finally:
            self._end_helpers()

    def _survey(self):
        """Rules 6 to 8 for everything that is already recorded, before any of its results is asked about."""
        if self.part.sheet is not None and self.part.name == self.part.source.tool.FORMAL:
            self.audit_key = local.key(self)
        history = self.part.history
        if history is not None:
            history.begin(self)
        recorded = self._survey_recordings()
        if history is not None and not self.repair:
            if self.kind == GAME:
                history.finish(self, recorded)
            else:
                history.replay(recorded, self.kind)
            self.say(dict(stage='history', **history.stats))
        return recorded

    def _survey_recordings(self):
        self.evidence = Evidence(self.part)
        recorded = self.part.recorded()
        broken = self.part.broken(recorded)
        require(self.kind == GAME or not broken, f'games {broken} lack files, run collect first')
        self.repair = broken
        if self.kind != GAME:
            return recorded         # the replay itself proves far more
        self._check(self.part, recorded, broken)
        for other in [] if broken else self.part.others():
            other_recorded = other.recorded()
            missing = other.broken(other_recorded)
            require(not missing, f'games {missing} of {other.name} lack files, so nobody knows which cell is next. '
                    f'Run collect --part {other.name} first')
            self._check(other, other_recorded)
        return recorded

    def _check(self, part, recorded, broken=()):
        """Rule 6 for every whole game of this study or of another cell, each one only once for the same bytes."""
        mine = part is self.part
        name = 'the study' if mine else part.name
        broken_set = set(broken)
        whole = [(pos, folder) for pos, folder in recorded.items() if pos not in broken_set]
        if not whole:
            return
        # Batch-hash all recorded game files in parallel (real SHA-256, GIL-free).
        to_hash = [folder/n for _, folder in whole for n in source.FILES]
        if not mine and part.source.proofs is None:
            to_hash.extend([part.home/'protocol.json.gz', part.home/'pilot/order.json.gz'])
            for pos, _ in whole:
                pf = part.home/part.proof_path(pos, FORKS)
                if pf.is_file():
                    to_hash.append(pf)
                    to_hash.append(part.home/'reference'/part.jobs[pos-1]['split']/source.SCHEDULE)
        self.evidence.prefetch(to_hash)

        unchecked = []
        files_by_pos = {}
        for pos, folder in whole:
            require(not self.signals, 'stopped by a signal while checking the study, nothing was started')
            files = self.evidence.files(folder)
            files_by_pos[pos] = files
            history = self.part.history
            if (history is None or history.match(part, pos, folder)) and self.evidence.holds(part, pos, folder):
                self.stats['checked_cached'] += 1
                if not mine:
                    if history is not None:
                        history.prime_legacy(part, pos, folder)
                    try:
                        part.trusted(pos, describe=self.evidence.describe_path)
                    except Exception as e:
                        raise ValueError(f'game {pos} of {name} is not the frozen one, nothing was changed. Look at '
                                         f'{folder} and move it away first: {e}') from e
                self.evidence.use(part, pos, folder, files)
            else:
                unchecked.append((pos, folder))
        if not unchecked:
            return

        want_row = part.watch is not None
        check_trusted = not mine
        payload_bytes = sum(files_by_pos[pos][n]['bytes'] for pos, _ in unchecked for n in ('evidence.json.gz', 'recording.json.gz'))
        w = self._helper_workers(len(unchecked), payload_bytes)
        if w >= 2:
            self.stats['inspect_workers'] = max(self.stats['inspect_workers'], w)
            select = dict(self.task['select']) if mine else dict(sheet=str(part.path), part=part.name)
            buckets = [[] for _ in range(w)]
            for idx, (pos, _) in enumerate(unchecked):
                buckets[idx % w].append(pos)
            helper_tasks = [
                dict(self.task, kind=worker.INSPECT, select=select, binding=part.binding(),
                     positions=batch, read_only=not mine)
                for batch in buckets if batch
            ]
            done = self._run_helpers('inspect', helper_tasks)
            by_pos = {}
            folders_to_clean = [h_folder for h_folder, _, _ in done]
            try:
                for _, payload, expected_batch in done:
                    seen_batch = []
                    for item in payload['items']:
                        require(isinstance(item, dict) and type(item.get('position')) is int,
                                'inspect helper returned malformed item')
                        pos = item['position']
                        require(pos in expected_batch and pos not in by_pos,
                                f'inspect helper returned unexpected position {pos}')
                        by_pos[pos] = item
                        seen_batch.append(pos)
                    require(set(seen_batch) == set(expected_batch),
                            'inspect helper omitted assigned positions')
                for pos, folder in unchecked:
                    require(not self.signals, 'stopped by a signal while checking the study, nothing was started')
                    item = by_pos.get(pos)
                    if item is None or item.get('ok') is not True:
                        err = item.get('error', 'missing inspection result') if item else 'missing inspection result'
                        raise ValueError(f'game {pos} of {name} is not the frozen one, nothing was changed. Look at '
                                         f'{folder} and move it away first: {err}')
                    cur_files = self.evidence.files(folder)
                    require(item.get('artifact') == folder.name and cur_files == item.get('files'),
                            f'game {pos} of {name} is not the frozen one, nothing was changed. Look at '
                            f'{folder} and move it away first: files changed during inspection')
                    if check_trusted:
                        try:
                            part.trusted(pos, describe=self.evidence.describe_path)
                        except Exception as e:
                            raise ValueError(f'game {pos} of {name} is not the frozen one, nothing was changed. Look at '
                                             f'{folder} and move it away first: {e}') from e
                    self.evidence.use(part, pos, folder, cur_files)
                    self.stats['checked_inspected'] += 1
                    facts = dict(kind=GAME, position=pos, **({} if mine else dict(study=part.home.name)))
                    self.desk.add('checked', check=CHECK, games=cur_files, **facts)
                    self.say(dict(stage='checked', **facts))
            finally:
                for hf in folders_to_clean:
                    shutil.rmtree(hf, ignore_errors=True)
            return

        # Single-process verified inspection (1 game, --workers 1, or memory-degraded to 1).
        able = part if mine else part.cell(part.name, engine=self.task['engine'], profile=self.task['profile'],
                                           read_only=True)
        study_files = (ledger.describe(part.home/'protocol.json.gz'),
                       ledger.describe(part.home/'pilot/order.json.gz'))
        for pos, folder in unchecked:
            require(not self.signals, 'stopped by a signal while checking the study, nothing was started')
            files = files_by_pos[pos]
            try:
                inputs_before = cache.game_inputs(
                    part.home, part.jobs[pos-1]['split'], part.keys[pos-1], folder,
                    describe=self.evidence.describe_path, study_files=study_files)
                row = able.inspect_and_row(
                    pos, part.home, check_trusted=check_trusted, want_row=want_row)
                if mine and self.part.history is not None:
                    self.part.history.verify(pos)
            except Exception as e:
                raise ValueError(f'game {pos} of {name} is not the frozen one, nothing was changed. Look at '
                                 f'{folder} and move it away first: {e}') from e
            self.evidence.use(part, pos, folder, files)
            self.stats['checked_inspected'] += 1
            try:
                inputs_after = cache.game_inputs(
                    part.home, part.jobs[pos-1]['split'], part.keys[pos-1], folder, study_files=study_files)
            except OSError:
                inputs_after = None
            if inputs_after == inputs_before and row is not None:
                self.session.remember_row(
                    part.home.name, part.binding(), pos, part.keys[pos-1],
                    part.jobs[pos-1]['split'], folder.name, inputs_before, row,
                )
                if mine and part.watch is not None:
                    part.watch.kept[pos] = deepcopy(row)
                    kept_inputs = getattr(part.watch, '_op_kept_inputs', None)
                    if kept_inputs is None:
                        kept_inputs = {}
                        part.watch._op_kept_inputs = kept_inputs
                    kept_inputs[pos] = deepcopy(inputs_before)
            facts = dict(kind=GAME, position=pos, **({} if mine else dict(study=part.home.name)))
            self.desk.add('checked', check=CHECK, games=files, **facts)
            self.say(dict(stage='checked', **facts))

    def _unmoved(self):
        """Rule 8. Nothing is judged, started or published on files that changed after their check."""
        lost = self.evidence.lost()
        self.part.check_migration()
        require(not lost, 'files changed after they were checked: '+', '.join(f'game {i} of {name}' for name, i in lost))

    def _todo(self):
        """Unsettled positions of this call, in the frozen order. The same ones the original command would take."""
        if self.repair:
            self.found = dict.fromkeys(self.repair, 'played')
            return self.repair
        self.found = {p: self.part.state(p) for p in self.part.scope(self.upto, self.split)}
        if self.kind != GAME:
            played = [p for p, state in self.found.items() if state == 'played']
            to_hash = []
            for p in played:
                pf = self.part.home/self.part.proof_path(p, self.kind)
                if pf.is_file():
                    folder = self.part.home/self.part.folder(p)
                    to_hash.append(pf)
                    for n in ('summary.json.gz', 'evidence.json.gz'):
                        if (folder/n).is_file():
                            to_hash.append(folder/n)
                    to_hash.append(self.part.home/'reference'/self.part.jobs[p-1]['split']/source.SCHEDULE)
            if to_hash:
                to_hash.extend([self.part.home/'protocol.json.gz', self.part.home/'pilot/order.json.gz'])
                self.evidence.prefetch(to_hash)
            return [p for p in played if not self.part.proved(p, self.kind, describe=self.evidence.describe_path)]
        todo = [p for p, state in self.found.items() if state is None or self.retry and state == 'failed']
        if self.part.sheet is not None and self.part.name == self.part.source.tool.FORMAL:
            from . import shard
            leased = shard.open_positions(self.desk, self.part.source.protocol, self.part.binding())
            overlap = sorted(set(todo) & set(leased))
            require(not overlap, f'positions {overlap} are leased by active offline shards '
                    f'({", ".join(sorted({leased[p] for p in overlap}))}); '
                    'use a non-overlapping --split/--upto or import/release those shards first')
        return todo

    def _check_sub_claims(self, attempt):
        """Ensure no parent or branch sub-worker of an earlier call is still running."""
        claims = [attempt.task['claim']] if 'claim' in attempt.task else []
        for pattern in ('parent/run-*/task.json', 'branches/*/run-*/task.json'):
            for tp in sorted(attempt.folder.glob(pattern)):
                try:
                    sub = ledger.load(tp)
                except (OSError, ValueError):
                    continue
                if isinstance(sub, dict) and 'claim' in sub:
                    claims.append(sub['claim'])
        for cpath in claims:
            lock_h = guard.lock(cpath)
            require(lock_h is not None, f'a worker of an earlier call still runs: {attempt.folder.name}')
            lock_h.close()

    @staticmethod
    def _run_dirs(folder):
        if not folder.is_dir():
            return []
        found = []
        for p in folder.glob('run-*'):
            tail = p.name.rpartition('-')[2]
            if p.is_dir() and tail.isdigit():
                found.append((int(tail), p))
        found.sort()
        return [p for _, p in found]

    def _recover_branch_game(self, attempt, known):
        """Verify and recover an unfinished branch-parallel attempt without repeating completed work."""
        name, position = attempt.folder.name, attempt.task['position']
        key = self.part.keys[position-1]
        if self.kind == GAME:
            state = _BranchGame(attempt, position, key, GAME, budget_charged=False)
            parent_runs = self._run_dirs(attempt.folder/'parent')
            completed_parent = next((p for p in reversed(parent_runs) if (p/'parent.done.json').is_file()), None)
            if completed_parent is not None:
                try:
                    done, _ = branching.verify_collect_parent(self.part, position, completed_parent)
                    state.parent_run_dir = completed_parent
                    state.parent_done = done
                    if done['status'] == 'ok':
                        for probe_idx in range(done['branched_count']):
                            ready_path = completed_parent/'probes'/f'probe-{probe_idx:03d}.ready.json'
                            pm = branching.verify_probe_ready(self.part, position, ready_path, completed_parent)
                            require(pm['desc'] == done['probes'][probe_idx]['desc']
                                    and pm['start_sha256'] == done['probes'][probe_idx]['start_sha256'],
                                    f'recovered probe {probe_idx} differs from parent manifest')
                            state.probes[probe_idx] = pm
                except Exception as e:
                    self.desk.add('refused', kind=self.kind, position=position, attempt=name, reason=str(e)[:512])
                    raise
                self.parent_jobs_reused += 1
                if done['status'] == 'ok':
                    for probe_idx, pm in sorted(state.probes.items()):
                        for choice_idx in range(len(pm['choices'])):
                            b_base = attempt.folder/'branches'/f'p{probe_idx:03d}-c{choice_idx:03d}'
                            done_run = next((p for p in reversed(self._run_dirs(b_base))
                                             if (p/'result.json').is_file()), None)
                            if done_run is not None:
                                try:
                                    meta, _ = branching.verify_collect_branch(self.part, position, pm, done_run)
                                except Exception as e:
                                    self.desk.add('branch_refused', kind=branching.GAME_BRANCH, position=position,
                                                  attempt=name, probe_idx=probe_idx, choice_idx=choice_idx,
                                                  branch_run=done_run.name, reason=str(e)[:512])
                                    self.desk.add('refused', kind=self.kind, position=position, attempt=name,
                                                  reason=str(e)[:512])
                                    raise
                                state.branches_done[(probe_idx, choice_idx)] = meta
                                self.branch_jobs_reused += 1
                            else:
                                state.pending_branches.append((probe_idx, choice_idx))
                    state.pending_branches.sort()
            else:
                if name not in known:
                    self.desk.add('lost', why='coordinator-gone', kind=self.kind, position=position, attempt=name)
                # Inspect any already-completed branches so corrupted files fail closed and valid ones can be reused.
                b_root = attempt.folder/'branches'
                if b_root.is_dir():
                    for slot in sorted(b_root.glob('p*-c*')):
                        done_run = next((p for p in reversed(self._run_dirs(slot))
                                         if (p/'result.json').is_file()), None)
                        if done_run is None:
                            continue
                        try:
                            res_path = branching.ordinary_file(done_run, done_run/'result.json')
                            res = ledger.load(res_path)
                            meta = res['branch']
                            p_idx, c_idx = meta['probe_idx'], meta['choice_idx']
                            require(res.get('kind') == branching.GAME_BRANCH
                                    and slot.name == f'p{p_idx:03d}-c{c_idx:03d}'
                                    and meta.get('binding') == self.part.binding()
                                    and meta.get('job') == key and meta.get('position') == position,
                                    f'malformed recovered branch in {slot.name}')
                            b_path = branching.ordinary_file(done_run, done_run/meta['file'])
                            require(ledger.describe(b_path) == meta['desc'], 'recovered branch changed')
                            self.part.source.archive.read(b_path)
                        except Exception as e:
                            self.desk.add('branch_refused', kind=branching.GAME_BRANCH, position=position,
                                          attempt=name, branch_run=done_run.name, reason=str(e)[:512])
                            self.desk.add('refused', kind=self.kind, position=position, attempt=name,
                                          reason=str(e)[:512])
                            raise
                        state.recoverable_branches[(p_idx, c_idx)] = done_run
        else:
            # FORKS replay recovery: reuse only if the recorded source files in home are byte-identical.
            plan = branching.plan_replay_branches(self.part, position)
            if (plan is None
                    or attempt.task.get('source_files') != plan['source_files']
                    or attempt.task.get('schedule_desc') != plan['schedule_desc']):
                self.desk.add('superseded', kind=self.kind, position=position, attempt=name, files={})
                return None
            source_files, schedule_desc, probe_plan = plan['source_files'], plan['schedule_desc'], plan['probes']
            if attempt.task.get('probe_plan') != probe_plan:
                self.desk.add('refused', kind=self.kind, position=position, attempt=name,
                              reason='replay attempt probe plan differs from recorded evidence')
                raise ValueError('replay attempt probe plan differs from recorded evidence')
            state = _BranchGame(attempt, position, key, FORKS, budget_charged=False,
                                probe_plan=probe_plan, source_files=source_files, schedule_desc=schedule_desc)
            parent_runs = self._run_dirs(attempt.folder/'parent')
            completed_parent = next(
                (p for p in reversed(parent_runs)
                 if (p/'parent.done.json').is_file() or (p/'result.json').is_file()), None)
            if completed_parent is not None:
                try:
                    done, _ = branching.verify_replay_parent(
                        self.part, position, completed_parent, source_files, schedule_desc, len(probe_plan))
                    if (completed_parent/'result.json').is_file():
                        res = ledger.load(branching.ordinary_file(completed_parent, completed_parent/'result.json'))
                        require(isinstance(res, dict) and res.get('kind') == branching.FORKS_PARENT
                                and res.get('job') == key and res.get('parent') == done,
                                'malformed replay parent worker result')
                except Exception as e:
                    self.desk.add('refused', kind=self.kind, position=position, attempt=name, reason=str(e)[:512])
                    raise
                state.parent_run_dir = completed_parent
                state.parent_done = done
                self.parent_jobs_reused += 1
            remaining = []
            for p_idx, c_idx in state.pending_branches:
                b_base = attempt.folder/'branches'/f'p{p_idx:03d}-c{c_idx:03d}'
                done_run = next((p for p in reversed(self._run_dirs(b_base))
                                 if (p/'result.json').is_file()), None)
                if done_run is not None:
                    try:
                        meta, _ = branching.verify_replay_branch(
                            self.part, position, state.probes[p_idx], done_run, source_files, schedule_desc)
                    except Exception as e:
                        self.desk.add('branch_refused', kind=branching.FORKS_BRANCH, position=position,
                                      attempt=name, probe_idx=p_idx, choice_idx=c_idx,
                                      branch_run=done_run.name, reason=str(e)[:512])
                        self.desk.add('refused', kind=self.kind, position=position, attempt=name,
                                      reason=str(e)[:512])
                        raise
                    state.branches_done[(p_idx, c_idx)] = meta
                    self.branch_jobs_reused += 1
                else:
                    remaining.append((p_idx, c_idx))
            state.pending_branches = remaining

        # If parent + all branches were already finished before an earlier crash, assemble immediately!
        if state.parent_done is not None and not state.pending_branches:
            self._assemble_one(state)
            return None
        return state

    def _recover(self, todo=()):
        """Complete attempts of earlier calls are used as they are, whatever became of their coordinator."""
        rows = ledger.events(self.desk.folder)[0]
        closed = {r['attempt'] for r in rows if r['event'] in ('published', 'refused', 'superseded')}
        known = {r['attempt'] for r in rows if r['event'] == 'lost'}
        todo_set = set(todo)
        unfinished_branch = {}
        for a in self.desk.attempts(skip_closed=closed):
            name, position = a.folder.name, a.task['position']
            facts = dict(kind=a.task['kind'], position=position, attempt=name)
            if a.result is None:
                self._check_sub_claims(a)
                if name in closed:
                    continue
                if a.task.get('branch_parallel'):
                    if a.task['kind'] == self.kind:
                        settled = (self.part.proved(position, self.kind, describe=self.evidence.describe_path)
                                   if self.kind != GAME else
                                   self.part.state(position) == 'played' and position not in self.repair)
                        if settled:
                            self.desk.add('superseded', files={}, **facts)
                        elif (self.branch_parallel and position in todo_set
                              and a.task.get('binding') == self.part.binding()
                              and a.task.get('job') == self.part.keys[position-1]):
                            if position in unfinished_branch:
                                prev = unfinished_branch[position]
                                self.desk.add('superseded', kind=prev.task['kind'], position=position,
                                              attempt=prev.folder.name, files={})
                            unfinished_branch[position] = a
                        elif not self.branch_parallel and name not in known:
                            self.desk.add('lost', why='coordinator-gone', **facts)
                else:
                    if name not in known:
                        self.desk.add('lost', why='coordinator-gone', **facts)
            elif name in closed:
                continue
            elif a.installed(self.part.home) and self._ours(a):
                # Its coordinator ended between the last file and the event.
                self._published(a, recovered=True)
            elif a.task['kind'] != self.kind:
                continue
            elif self.kind != GAME and self.part.state(position) != 'played':
                continue            # verified before its game may be published, see _proof_facts
            elif (self.part.proved(position, self.kind, describe=self.evidence.describe_path) if self.kind != GAME else
                  self.part.state(position) == 'played' and position not in self.repair):
                self.desk.add('superseded', files=a.files, **facts)
            else:
                self._stage(a, recovered=True)
                self.reused.add(position)

        for position, a in sorted(unfinished_branch.items()):
            if position in self.staged:
                self.desk.add('superseded', kind=a.task['kind'], position=position, attempt=a.folder.name, files={})
                continue
            state = self._recover_branch_game(a, known)
            if state is not None:
                self.active_games[position] = state

    # --- results ---

    def _stage(self, attempt, **facts):
        """Check what a worker left. A wrong file is never published and stops the call."""
        t0 = time.monotonic()
        position, name = attempt.task['position'], attempt.folder.name
        try:
            self._unchanged(attempt)
            require(self._ours(attempt), 'result of another study')
            if self.kind == GAME:
                row = self.part.check_game(position, attempt.stage, attempt.files)
                facts.update({k: row[k] for k in ('state', 'status', 'ending') if k in row})
            else:
                require(list(attempt.files) == [self.part.proof_path(position, self.kind).as_posix()]
                        and self.part.proved(position, self.kind, attempt.stage), 'no proof was written')
                row = None
        except Exception as e:
            self.phases['staging'] += time.monotonic()-t0
            self.desk.add('refused', kind=self.kind, position=position, attempt=name, reason=str(e)[:512])
            raise
        self.staged[position], self.rows[position] = attempt, row
        secs = attempt.result.get('seconds')
        if isinstance(secs, (int, float)):
            self.worker_seconds += secs
        self.desk.add('staged', kind=self.kind, position=position, attempt=name, files=attempt.files,
                      seconds=secs, **facts)
        self.phases['staging'] += time.monotonic()-t0

    def _ours(self, attempt):
        return (attempt.task['binding'] == self.part.binding() and attempt.result.get('job') == attempt.task['job']
                == self.part.keys[attempt.task['position']-1])

    @staticmethod
    def _unchanged(attempt):
        bad = attempt.changed()
        require(not bad, f'staged files changed: {", ".join(bad)}')

    def _register_probe(self, state, probe_idx, ready_path, run_dir):
        """Verify a newly emitted probe checkpoint and enqueue its uncompleted branches."""
        try:
            pm = branching.verify_probe_ready(self.part, state.position, ready_path, run_dir)
        except Exception as e:
            self.desk.add('refused', kind=self.kind, position=state.position,
                          attempt=state.attempt.folder.name, reason=str(e)[:512])
            raise
        state.probes[probe_idx] = pm
        self.desk.add('probe_ready', kind=self.kind, position=state.position, attempt=state.attempt.folder.name,
                      probe_idx=probe_idx, tick=pm['tick'], start=pm['start_sha256'], choices=pm['choices'])
        for choice_idx in range(len(pm['choices'])):
            bkey = (probe_idx, choice_idx)
            if bkey in state.branches_done:
                continue
            if bkey in state.recoverable_branches:
                done_run = state.recoverable_branches.pop(bkey)
                try:
                    meta, _ = branching.verify_collect_branch(self.part, state.position, pm, done_run)
                except Exception as e:
                    self.desk.add('branch_refused', kind=branching.GAME_BRANCH, position=state.position,
                                  attempt=state.attempt.folder.name, probe_idx=probe_idx, choice_idx=choice_idx,
                                  branch_run=done_run.name, reason=str(e)[:512])
                    self.desk.add('refused', kind=self.kind, position=state.position,
                                  attempt=state.attempt.folder.name, reason=str(e)[:512])
                    raise
                state.branches_done[bkey] = meta
                self.branch_jobs_reused += 1
                continue
            if bkey not in state.pending_branches and (state.position, probe_idx, choice_idx) not in self.branch_running:
                state.pending_branches.append(bkey)
        state.pending_branches.sort()

    def _scan_probes(self):
        """Discover newly emitted immutable probe checkpoints from running collect parents."""
        for position, state in sorted(self.active_games.items()):
            if state.kind != GAME or state.parent_run_dir is None or state.cancelled:
                continue
            probes_dir = state.parent_run_dir/'probes'
            if not probes_dir.is_dir():
                continue
            for ready_path in sorted(probes_dir.glob('probe-*.ready.json')):
                stem = ready_path.name.removeprefix('probe-').removesuffix('.ready.json')
                if not stem.isdigit():
                    continue
                probe_idx = int(stem)
                if probe_idx in state.probes:
                    continue
                self._register_probe(state, probe_idx, ready_path, state.parent_run_dir)

    def _assemble_one(self, state):
        """Verify all parent/branch artifacts for one game, write staged files, and stage normally."""
        t0 = time.monotonic()
        position, name = state.position, state.attempt.folder.name
        try:
            if state.kind == GAME:
                branching.assemble_collect_attempt(
                    self.part, position, state.attempt.folder, state.parent_run_dir,
                    state.probes, state.branches_done, total_seconds=state.work_seconds)
            else:
                branching.assemble_replay_attempt(
                    self.part, position, state.attempt.folder, state.parent_run_dir,
                    state.probe_plan, state.branches_done, state.source_files, state.schedule_desc,
                    total_seconds=state.work_seconds)
        except Exception as e:
            self.phases['assemble'] += time.monotonic()-t0
            self.desk.add('refused', kind=self.kind, position=position, attempt=name, reason=str(e)[:512])
            raise
        self.phases['assemble'] += time.monotonic()-t0
        self._stage(ledger.Attempt(state.attempt.folder), branch_parallel=True)

    def _assemble_ready(self):
        """Assemble any branch-parallel game whose parent pass and all branches have verified."""
        for position in sorted(list(self.active_games)):
            state = self.active_games[position]
            if state.parent_done is None:
                continue
            active_for_pos = any(k[0] == position for k in self.branch_running)
            if state.cancelled:
                if active_for_pos:
                    continue
                self._assemble_one(state)
                del self.active_games[position]
                continue
            if active_for_pos or state.pending_branches:
                continue
            if state.kind == GAME:
                expected = sum(len(pm['choices']) for pm in state.probes.values())
                if len(state.probes) != state.parent_done['branched_count'] or len(state.branches_done) != expected:
                    continue
            else:
                expected = sum(len(p['choices']) for p in state.probe_plan)
                if len(state.branches_done) != expected:
                    continue
            self._assemble_one(state)
            del self.active_games[position]

    def _reap(self):
        for position, w in sorted(self.running.items()):
            ended = w.ended()
            if ended is None:
                continue
            del self.running[position]
            code, processor = ended
            self.processor += processor
            self.parent_processor += processor
            self.peak['one'] = max(self.peak['one'], w.peak)
            self.peak['threads'] = max(self.peak['threads'], w.threads)
            facts = dict(exit=code, peak=w.peak, threads=w.threads, processor_seconds=round(processor, 3))
            if w.worker_kind is None:
                attempt = ledger.Attempt(w.attempt.folder)
                if attempt.result is not None:          # written last, so it is whole however the process ended
                    secs = attempt.result.get('seconds')
                    if isinstance(secs, (int, float)):
                        self.parent_worker_seconds += secs
                    self._stage(attempt, **facts)
                    continue
                error = attempt.folder/'error.json'
                why = w.why or 'worker-error' if error.is_file() or w.why else 'worker-died'
                facts.update(ledger.load(error) if error.is_file() else {})
                row = dict(kind=self.kind, position=position, attempt=attempt.folder.name, why=why, **facts)
                self.desk.add('lost', **row)
                self.lost.append(row)
                self.halt = self.halt or why
                self.say(dict(stage='lost', **row))
                continue

            # Branch-parallel parent worker (GAME_PARENT or FORKS_PARENT).
            state = self.active_games[position]
            res_path = w.run_dir/'result.json'
            if res_path.is_file():
                try:
                    res = ledger.load(branching.ordinary_file(w.run_dir, res_path))
                    secs = res.get('seconds', 0.)
                    if isinstance(secs, (int, float)):
                        self.parent_worker_seconds += secs
                        state.work_seconds += secs
                    if w.worker_kind == branching.GAME_PARENT:
                        done, _ = branching.verify_collect_parent(self.part, position, w.run_dir)
                        if done['status'] == 'ok':
                            for probe_idx in range(done['branched_count']):
                                if probe_idx not in state.probes:
                                    ready_path = w.run_dir/'probes'/f'probe-{probe_idx:03d}.ready.json'
                                    self._register_probe(state, probe_idx, ready_path, w.run_dir)
                                pm = state.probes[probe_idx]
                                require(pm['desc'] == done['probes'][probe_idx]['desc']
                                        and pm['start_sha256'] == done['probes'][probe_idx]['start_sha256'],
                                        f'probe {probe_idx} differs from parent completion manifest')
                            state.parent_done = done
                        else:
                            state.parent_done = done
                            state.cancelled = True
                            state.pending_branches.clear()
                            for bkey, bw in list(self.branch_running.items()):
                                if bkey[0] == position:
                                    bw.kill('parent-failed')
                    else:
                        done, _ = branching.verify_replay_parent(
                            self.part, position, w.run_dir, state.source_files, state.schedule_desc,
                            len(state.probe_plan))
                        require(isinstance(res, dict) and res.get('kind') == branching.FORKS_PARENT
                                and res.get('job') == state.job and res.get('parent') == done,
                                'malformed replay parent worker result')
                        state.parent_done = done
                except Exception as e:
                    self.desk.add('refused', kind=self.kind, position=position,
                                  attempt=w.attempt.folder.name, reason=str(e)[:512])
                    raise
                self.desk.add('parent_staged', kind=w.worker_kind, position=position,
                              attempt=w.attempt.folder.name, parent_run=w.run_dir.name,
                              status=state.parent_done['status'],
                              branched_count=state.parent_done.get('branched_count', 0), **facts)
                continue

            error = w.run_dir/'error.json'
            why = w.why or 'worker-error' if error.is_file() or w.why else 'worker-died'
            facts.update(ledger.load(error) if error.is_file() else {})
            row = dict(kind=w.worker_kind, position=position, attempt=w.attempt.folder.name,
                       parent_run=w.run_dir.name, why=why, **facts)
            self.desk.add('parent_lost', **row)
            self.lost.append(row)
            self.halt = self.halt or why
            self.say(dict(stage='lost', **row))

        for bkey, bw in sorted(self.branch_running.items()):
            ended = bw.ended()
            if ended is None:
                continue
            del self.branch_running[bkey]
            position, probe_idx, choice_idx = bkey
            code, processor = ended
            self.processor += processor
            self.branch_processor += processor
            self.peak['one'] = max(self.peak['one'], bw.peak)
            self.peak['threads'] = max(self.peak['threads'], bw.threads)
            facts = dict(exit=code, peak=bw.peak, threads=bw.threads, processor_seconds=round(processor, 3))
            state = self.active_games.get(position)
            if state is None or state.cancelled:
                continue
            res_path = bw.run_dir/'result.json'
            if res_path.is_file():
                try:
                    if bw.worker_kind == branching.GAME_BRANCH:
                        meta, _ = branching.verify_collect_branch(
                            self.part, position, state.probes[probe_idx], bw.run_dir)
                    else:
                        meta, _ = branching.verify_replay_branch(
                            self.part, position, state.probes[probe_idx], bw.run_dir,
                            state.source_files, state.schedule_desc)
                except Exception as e:
                    self.desk.add('branch_refused', kind=bw.worker_kind, position=position,
                                  attempt=bw.attempt.folder.name, probe_idx=probe_idx, choice_idx=choice_idx,
                                  action=bw.action, branch_run=bw.run_dir.name, reason=str(e)[:512])
                    self.desk.add('refused', kind=self.kind, position=position,
                                  attempt=bw.attempt.folder.name, reason=str(e)[:512])
                    raise
                secs = meta.get('seconds', 0.)
                if isinstance(secs, (int, float)):
                    self.branch_worker_seconds += secs
                    state.work_seconds += secs
                state.branches_done[(probe_idx, choice_idx)] = meta
                self.branch_jobs_completed += 1
                self.desk.add('branch_staged', kind=bw.worker_kind, position=position,
                              attempt=bw.attempt.folder.name, probe_idx=probe_idx, choice_idx=choice_idx,
                              action=bw.action, branch_run=bw.run_dir.name, seconds=secs, **facts)
                self.say(dict(stage='branch_staged', kind=bw.worker_kind, position=position,
                              probe_idx=probe_idx, choice_idx=choice_idx, action=bw.action))
                continue

            error = bw.run_dir/'error.json'
            why = bw.why or 'worker-error' if error.is_file() or bw.why else 'worker-died'
            facts.update(ledger.load(error) if error.is_file() else {})
            row = dict(kind=bw.worker_kind, position=position, attempt=bw.attempt.folder.name,
                       probe_idx=probe_idx, choice_idx=choice_idx, action=bw.action,
                       branch_run=bw.run_dir.name, why=why, **facts)
            self.desk.add('branch_lost', **row)
            self.branch_lost.append(row)
            self.lost.append(row)
            self.halt = self.halt or why
            self.say(dict(stage='branch_lost', **row))

    def _publish(self, todo):
        """Rules 2 and 4, for as many games as are ready in the frozen order."""
        for position in todo:
            if position in self.settled:
                continue
            if position not in self.staged or self.boundary:
                break
            if self._finished({}):
                self.boundary = True
                break
            self._install(position)
            if any(p not in self.settled for p in todo) and self._finished({}):
                self.boundary = True
                break

    def _install(self, position):
        """All files or none that counts: everything is compared before the first link and before the last one."""
        t0 = time.monotonic()
        attempt, home = self.staged[position], self.part.home
        self.part.claim()
        require(self.part.state(position) == self.found[position], f'somebody else settled game {position}')
        self._unchanged(attempt)                    # it may have waited here for hours
        self._unmoved()
        names = sorted(attempt.files, key=lambda n: [r in Path(n).name for r in RANK].index(True)
                       if self.kind == GAME else 0)
        for name in names:
            if (home/name).exists():
                self._same(attempt.stage/name, home/name)
        for name in names:
            if name == names[-1]:                   # the file that makes the result exist
                for other in names[:-1]:
                    self._same(attempt.stage/other, home/other)
            self._link(attempt.stage/name, home/name)
            self._same(attempt.stage/name, home/name)
        row = self.rows.pop(position)
        self._published(attempt, verified_row=row)
        del self.staged[position]
        self.settled.add(position)
        self.published.append(position)
        self.last_publish = time.monotonic()
        self.phases['publish'] += self.last_publish - t0
        self.say(dict(stage='published', kind=self.kind, position=position, job=self.part.keys[position-1],
                      **({k: row[k] for k in ('state', 'status', 'ending') if k in row} if row else {})))
        if self.kind == GAME:
            self._land_proofs(position)

    # --- proofs that came with imported games ---

    def _waiting_proofs(self):
        if self.part.sheet is None or self.part.name != self.part.source.tool.FORMAL:
            return {}
        from . import shard
        return shard.waiting_proofs(self.desk, self.part)

    def _land_proofs(self, position):
        """Give verified proofs of imported games their place as soon as the study holds their game.

        shard-import replayed those games here and staged the proofs. Whoever closes the gap before such a game
        publishes the game, so the proof follows it at once and no later replay has to play it again.
        """
        if position not in self.proofs_waiting or self.repair or self.part.state(position) != 'played':
            return
        from . import shard
        for role, attempt in sorted(self.proofs_waiting.pop(position).items()):
            shard.install_proof_attempt(self, self.part, position, role, attempt)
            self.proofs_landed.append(dict(position=position, kind=role, attempt=attempt.folder.name))

    def _proof_facts(self):
        """Proofs this call put into the study, and verified ones that still wait for their game or its replay."""
        return dict(landed=self.proofs_landed, pending=[
            dict(position=pos, kind=role, attempt=a.folder.name, game=self.part.state(pos) or 'not-published')
            for pos, by_role in sorted(self._waiting_proofs().items()) for role, a in sorted(by_role.items())])

    def _published(self, attempt, *, verified_row=None, **facts):
        """Note a result whose files are all in place, a game with the bytes that rule 6 was asked about."""
        position, kind = attempt.task['position'], attempt.task['kind']
        if self.part.history is not None:
            self.part.history.published(attempt.files)
        # A recovered game was asked by the survey of this call, and only a call for games has one.
        if kind == self.kind == GAME and self.part.state(position) == 'played':
            folder = self.part.home/self.part.folder(position)
            game_files = self.evidence.files(folder)
            facts.update(check=CHECK, games=game_files)
            self.evidence.use(self.part, position, folder, game_files)
            if verified_row is not None and verified_row.get('state') == 'played':
                # Only reuse the staged row directly when home has no extra failed records or proofs.
                if (not cache.failed_files(folder)
                        and not (self.part.home/self.part.proof_path(position, PARENT)).is_file()
                        and not (self.part.home/self.part.proof_path(position, FORKS)).is_file()):
                    try:
                        inputs = cache.game_inputs(
                            self.part.home, self.part.jobs[position-1]['split'],
                            self.part.keys[position-1], folder, describe=self.evidence.describe_path)
                    except OSError:
                        inputs = None
                    if inputs is not None:
                        if self.part.watch is not None:
                            self.session.remember_row(
                                self.part.home.name, self.part.binding(), position, self.part.keys[position-1],
                                self.part.jobs[position-1]['split'], folder.name, inputs, verified_row,
                            )
                            self.part.watch.kept[position] = deepcopy(verified_row)
                            kept_inputs = getattr(self.part.watch, '_op_kept_inputs', None)
                            if kept_inputs is None:
                                kept_inputs = {}
                                self.part.watch._op_kept_inputs = kept_inputs
                            kept_inputs[position] = deepcopy(inputs)
        elif kind == self.kind and kind in (PARENT, FORKS):
            folder = self.part.home/self.part.folder(position)
            if all((folder/n).is_file() for n in source.FILES):
                try:
                    p_inputs = cache.proof_inputs(
                        self.part.home, self.part.jobs[position-1]['split'],
                        self.part.keys[position-1], folder, kind, describe=self.evidence.describe_path)
                except OSError:
                    p_inputs = None
                if p_inputs is not None:
                    self.session.remember_proof(
                        self.part.home.name, self.part.binding(), position, self.part.keys[position-1],
                        self.part.jobs[position-1]['split'], folder.name, kind, p_inputs,
                    )
        self.desk.add('published', kind=kind, position=position, attempt=attempt.folder.name, files=attempt.files, **facts)
        self._drop(attempt)

    def _drop(self, attempt):
        """The study holds the same files now. Remove their second names here, never a last one."""
        for name in attempt.files:
            staged = attempt.stage/name
            if staged.exists() and os.path.samefile(staged, self.part.home/name):
                os.unlink(staged)

    def _same(self, staged, final):
        """The place holds what was checked. Equal content in other bytes is the producer's own file."""
        read, digest = self.part.source.archive.read, self.part.source.digest
        try:
            same = os.path.samefile(staged, final) or ledger.describe(staged) == ledger.describe(final) or (
                digest(read(final)) == digest(read(staged)))
        except (OSError, EOFError, ValueError, zlib.error) as e:
            raise ValueError(f'{final} is damaged ({type(e).__name__}). Look at it and move it away first') from e
        require(same, f'{final} exists with other content')

    def _link(self, staged, final):
        """Give the finished file its place, as the archive does: whole, and only if nothing is there."""
        self.part.check_migration()
        final.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(staged, final)
        except FileExistsError:
            pass                                    # compared by the caller, never replaced
        folder = os.open(final.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)

    # --- new work ---

    def _active_workers(self):
        """Every process that takes a slot: games, branches, and helpers for this study or for an imported pack."""
        return [*self.running.values(), *getattr(self, 'branch_running', {}).values(), *getattr(self, '_helpers', ())]

    def _active_count(self):
        return len(self._active_workers())

    def _record_peaks(self):
        total = self._active_count()
        self.peak['workers'] = max(self.peak['workers'], total)
        if 'parent_workers' in self.peak:
            self.peak['parent_workers'] = max(self.peak['parent_workers'], len(self.running))
        if 'branch_workers' in self.peak:
            self.peak['branch_workers'] = max(self.peak['branch_workers'], len(getattr(self, 'branch_running', {})))

    def _use_branch_parallel_for(self, position):
        if not self.branch_parallel:
            return False
        if self.kind == GAME:
            return branching.has_q_branches(self.part, position)
        return self.kind == FORKS

    def _next_ready_branch(self):
        for position in sorted(self.active_games):
            state = self.active_games[position]
            if state.cancelled:
                continue
            for idx, (p_idx, c_idx) in enumerate(state.pending_branches):
                if (position, p_idx, c_idx) not in self.branch_running and (p_idx, c_idx) not in state.branches_done:
                    return state, idx, p_idx, c_idx
        return None

    def _next_resumed_parent(self):
        for position in sorted(self.active_games):
            state = self.active_games[position]
            if not state.cancelled and state.parent_done is None and position not in self.running:
                return state
        return None

    def _dispatch(self, todo):
        """Rules 1 and 3 and the limits of the machine, before every single start."""
        while True:
            if self.signals and not self.halt:
                self.halt = 'signal'
            if self.signals > 1:
                for w in self._active_workers():
                    w.kill('signal')
            if self.halt or self.boundary or self._active_count() >= self.limits.workers:
                return

            # Priority 1: ready branches of already-started parents (earliest unsettled position first).
            ready = self._next_ready_branch()
            if ready is not None:
                state, idx, p_idx, c_idx = ready
                if not self._room():
                    return
                if not state.budget_charged:
                    if self.budget():
                        return
                    state.budget_charged = True
                self._alone()
                self.part.claim()
                self._unmoved()
                state.pending_branches.pop(idx)
                self._start_branch(state, p_idx, c_idx)
                continue

            # Priority 2: resumed unfinished branch-parallel game whose parent pass needs to run.
            resumed = self._next_resumed_parent()
            if resumed is not None:
                if not self._room():
                    return
                if not resumed.budget_charged:
                    if self.budget():
                        return
                    resumed.budget_charged = True
                self._alone()
                self.part.claim()
                self._unmoved()
                self._start_parent(resumed)
                continue

            # Priority 3: start the next new parent game in frozen order.
            open_ = [p for p in todo if p not in self.settled]
            free = [p for p in open_ if p not in self.staged and p not in self.running and p not in self.active_games]
            if not free or open_.index(free[0]) > self.limits.ahead:
                return
            if self.budget.why is None and not self._room():
                return
            if self.budget():
                return
            self._alone()
            self.part.claim()
            self._unmoved()
            pos = free[0]
            if self._use_branch_parallel_for(pos):
                if self.kind == FORKS:
                    plan = branching.plan_replay_branches(self.part, pos)
                    if plan is None:
                        self._start(pos)
                        continue
                    job = self.part.keys[pos-1]
                    attempt = self.desk.new(
                        self.kind, pos, job, self.task, branch_parallel=True,
                        source_files=plan['source_files'], schedule_desc=plan['schedule_desc'],
                        probe_plan=plan['probes'])
                    self.desk.add('started', kind=self.kind, position=pos, attempt=attempt.folder.name,
                                  job=job, branch_parallel=True, probes=len(plan['probes']))
                    state = _BranchGame(attempt, pos, job, FORKS, budget_charged=True,
                                        probe_plan=plan['probes'], source_files=plan['source_files'],
                                        schedule_desc=plan['schedule_desc'])
                    self.active_games[pos] = state
                    self._start_parent(state)
                else:
                    job = self.part.keys[pos-1]
                    attempt = self.desk.new(self.kind, pos, job, self.task, branch_parallel=True)
                    self.desk.add('started', kind=self.kind, position=pos, attempt=attempt.folder.name,
                                  job=job, branch_parallel=True)
                    state = _BranchGame(attempt, pos, job, GAME, budget_charged=True)
                    self.active_games[pos] = state
                    self._start_parent(state)
            else:
                self._start(pos)

    def _memory_left_over(self):
        """Whether one more worker fits beside the reserve and what the running ones may still take."""
        active = self._active_workers()
        for w in active:
            w.watch()
        owed = sum(max(0, self.limits.worker-w.now) for w in active)
        free = guard.memory()
        self.peak['memory_left'] = min(self.peak['memory_left'], free)
        return free >= self.limits.reserve+self.limits.worker+owed

    def _room(self):
        """Enough disk, and enough memory for one more worker beside what the running ones may still take."""
        avail = _disk_free(self.part.home)
        if 'disk_left' in self.peak:
            self.peak['disk_left'] = min(self.peak['disk_left'], avail)
        if avail < self.limits.disk:
            self.halt = 'low-disk'
            reasons = getattr(self, 'degradation_reasons', None)
            if reasons is not None:
                reasons.add('low-disk')
            return False
        if self._memory_left_over():
            return True
        active = self._active_workers()
        reasons = getattr(self, 'degradation_reasons', None)
        if not active:
            self.halt = 'low-memory'
            if reasons is not None:
                reasons.add('low-memory')
        elif hasattr(self, 'degraded_count'):
            self.degraded_count += 1
            if reasons is not None:
                reasons.add('memory')
        return False

    def _start(self, position):
        job = self.part.keys[position-1]
        attempt = self.desk.new(self.kind, position, job, self.task)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(attempt.folder/'tmp'),
                   **dict.fromkeys(guard.THREADS, '1'))
        self.desk.add('started', kind=self.kind, position=position, attempt=attempt.folder.name, job=job)
        with open(attempt.folder/'worker.log', 'ab') as log:
            process = subprocess.Popen([*self.launch, str(attempt.folder/'task.json')], stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=log, env=env, start_new_session=True)
        if self.first_start is None:
            self.first_start = time.monotonic()
        self.running[position] = Worker(attempt, process)
        self._record_peaks()
        self.say(dict(stage='started', kind=self.kind, position=position, attempt=attempt.folder.name, pid=process.pid))

    def _start_parent(self, state):
        position, job = state.position, state.job
        parent_kind = branching.GAME_PARENT if state.kind == GAME else branching.FORKS_PARENT
        extra = {}
        if state.kind == FORKS:
            extra.update(source_files=state.source_files, schedule_desc=state.schedule_desc,
                         probe_count=len(state.probe_plan))
        run_dir = self.desk.new_parent_run(state.attempt.folder, parent_kind, position, job, self.task, **extra)
        state.parent_run_dir = run_dir
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(run_dir/'tmp'),
                   **dict.fromkeys(guard.THREADS, '1'))
        with open(run_dir/'worker.log', 'ab') as log:
            process = subprocess.Popen([*self.launch, str(run_dir/'task.json')], stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=log, env=env, start_new_session=True)
        if self.first_start is None:
            self.first_start = time.monotonic()
        self.running[position] = Worker(state.attempt, process, worker_kind=parent_kind, run_dir=run_dir)
        self._record_peaks()
        self.desk.add('parent_started', kind=parent_kind, position=position, attempt=state.attempt.folder.name,
                      parent_run=run_dir.name, job=job, pid=process.pid)
        self.say(dict(stage='started', kind=parent_kind, position=position, attempt=state.attempt.folder.name,
                      parent_run=run_dir.name, pid=process.pid))

    def _start_branch(self, state, probe_idx, choice_idx):
        position, job = state.position, state.job
        pm = state.probes[probe_idx]
        action = pm['choices'][choice_idx]
        if state.kind == GAME:
            branch_kind = branching.GAME_BRANCH
            extra = dict(
                action=action,
                probe_root=pm['probe_root'],
                probe_file=pm['path'],
                probe_desc=pm['desc'],
                start_sha256=pm['start_sha256'],
                tick=pm['tick'],
                tape_frames=pm['tape_frames'],
                preview_digest=pm['preview_digest'],
            )
        else:
            branch_kind = branching.FORKS_BRANCH
            extra = dict(
                action=action,
                start_sha256=pm['start_sha256'],
                tick=pm['tick'],
                tape_frames=pm['tape_frames'],
                source_files=state.source_files,
                schedule_desc=state.schedule_desc,
            )
        run_dir = self.desk.new_branch_run(
            state.attempt.folder, branch_kind, position, job, probe_idx, choice_idx, self.task, **extra)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(run_dir/'tmp'),
                   **dict.fromkeys(guard.THREADS, '1'))
        with open(run_dir/'worker.log', 'ab') as log:
            process = subprocess.Popen([*self.launch, str(run_dir/'task.json')], stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=log, env=env, start_new_session=True)
        if self.first_start is None:
            self.first_start = time.monotonic()
        self.branch_running[(position, probe_idx, choice_idx)] = BranchWorker(
            state.attempt, position, probe_idx, choice_idx, action, run_dir, process, branch_kind)
        self.branch_jobs_started += 1
        self._record_peaks()
        self.desk.add('branch_started', kind=branch_kind, position=position, attempt=state.attempt.folder.name,
                      probe_idx=probe_idx, choice_idx=choice_idx, action=action, branch_run=run_dir.name,
                      job=job, pid=process.pid)
        self.say(dict(stage='branch_started', kind=branch_kind, position=position, attempt=state.attempt.folder.name,
                      probe_idx=probe_idx, choice_idx=choice_idx, action=action, pid=process.pid))

    def _measure(self):
        active = self._active_workers()
        for w in active:
            w.watch()
            if time.monotonic()-w.begun > 60*self.limits.job_minutes*getattr(w, 'jobs', 1):
                w.kill('timeout')
        mine, free = guard.usage(os.getpid())[1], guard.memory()
        together = sum(w.now for w in active)
        self.peak.update(together=max(self.peak['together'], together),
                         one=max([self.peak['one'], *(w.peak for w in active)]),
                         threads=max([self.peak['threads'], *(w.threads for w in active)]),
                         coordinator=max(self.peak['coordinator'], mine),
                         memory_left=min(self.peak['memory_left'], free))
        if 'total_rss' in self.peak:
            self.peak['total_rss'] = max(self.peak['total_rss'], mine + together)
        if 'disk_left' in self.peak:
            self.peak['disk_left'] = min(self.peak['disk_left'], _disk_free(self.part.home))
        if free < self.limits.reserve/2 and (len(active) > 1 or any(getattr(w, 'resumable', False) for w in active)):
            # Give up the worker needed last (highest position; branches before their parent),
            # before the OS picks a process of its own choice.
            candidates = [((pos, 0, -1, -1), w) for pos, w in self.running.items()]
            candidates.extend(((pos, 1, p_idx, c_idx), bw)
                              for (pos, p_idx, c_idx), bw in getattr(self, 'branch_running', {}).items())
            candidates.extend(((h.position, 2, 0, 0), h) for h in getattr(self, '_helpers', ()))
            _, victim = max(candidates, key=lambda pair: pair[0])
            victim.kill('low-memory')
            if hasattr(self, 'degraded_count'):
                self.degraded_count += 1
            reasons = getattr(self, 'degradation_reasons', None)
            if reasons is not None:
                reasons.add('low-memory-evict')

    # --- the end ---

    def _leave(self, todo):
        """Whatever was finished and is not wanted keeps its files and is named."""
        if self.boundary or any(p not in self.settled for p in todo) and self._finished({}):
            self.boundary = True
            for position, attempt in sorted(self.staged.items()):
                row = self.rows[position]
                self.outside.append(dict(position=position, attempt=attempt.folder.name,
                                         **{k: row[k] for k in ('state', 'status', 'ending') if k in row}))
                self.desk.add('outside', kind=self.kind, files=attempt.files, **self.outside[-1])
            for position, state in sorted(self.active_games.items()):
                self.desk.add('superseded', kind=state.kind, position=position,
                              attempt=state.attempt.folder.name, why='cell-decided', files={})

    def _close_partition(self, split):
        """Close one completed partition with single-read shard building and strict coordinator publishing."""
        t0 = time.monotonic()
        part = self.part
        positions = part._split_positions[split]
        tasks = closure.split_tasks(split)
        part.claim()
        self._unmoved()
        avail = _disk_free(part.home)
        self.peak['disk_left'] = min(self.peak['disk_left'], avail)
        if avail < self.limits.disk:
            raise guard.Paused('low-disk', 'insufficient disk to close partition')
        self._spare()

        payload_bytes = 0
        for pos in positions:
            folder = part.home/part.folder(pos)
            for n in ('evidence.json.gz', 'recording.json.gz'):
                try:
                    payload_bytes += (folder/n).stat().st_size
                except OSError:
                    pass
        w = self._helper_workers(len(positions), payload_bytes)
        results_by_pos, shard_roots, folders_to_clean = {}, {}, []
        try:
            if w >= 2:
                self.stats['closure_workers'] = max(self.stats['closure_workers'], w)
                buckets = [[] for _ in range(w)]
                for idx, pos in enumerate(positions):
                    buckets[idx % w].append(pos)
                helper_tasks = [
                    dict(self.task, kind=worker.CLOSURE, split=split, tasks=list(tasks), positions=batch)
                    for batch in buckets if batch
                ]
                done = self._run_helpers('closure', helper_tasks)
                folders_to_clean.extend(h_folder for h_folder, _, _ in done)
                for h_folder, payload, expected_batch in done:
                    seen_batch = []
                    for item in payload['items']:
                        require(isinstance(item, dict) and type(item.get('position')) is int,
                                'closure helper returned malformed item')
                        pos = item['position']
                        require(pos in expected_batch and pos not in results_by_pos,
                                f'closure helper returned unexpected position {pos}')
                        results_by_pos[pos] = item
                        shard_roots[pos] = h_folder/'shards'
                        seen_batch.append(pos)
                    require(set(seen_batch) == set(expected_batch),
                            'closure helper omitted assigned positions')
                closure.publish_partition(
                    self, part, split, tasks, results_by_pos, shard_roots, trusted_local=False)
            else:
                stage_dir = self.desk.helper_dir('closure-local')
                folders_to_clean.append(stage_dir)
                shard_root = stage_dir/'shards'
                shard_root.mkdir(parents=True, exist_ok=True)
                part._check_schedule_file(part.home/'reference'/split, split)
                for pos in positions:
                    if self.signals:
                        raise guard.Paused('signal', 'stopped by a signal while closing partition')
                    self._spare(2*os.path.getsize(part.home/part.folder(pos)/'recording.json.gz'))
                    results_by_pos[pos] = closure.build_game_shards(part, split, tasks, pos, shard_root)
                    shard_roots[pos] = shard_root
                closure.publish_partition(
                    self, part, split, tasks, results_by_pos, shard_roots, trusted_local=True)
        finally:
            for hf in folders_to_clean:
                shutil.rmtree(hf, ignore_errors=True)
            self.phases['closure'] += time.monotonic()-t0

    def _finish(self, todo):
        """Close finished partitions (single-read, parallelized) and return plain progress and verdict."""
        part = self.part
        broken = self.repair and part.broken()
        unknown = [] if part.watch is None or broken else self.evidence.gaps(part)[1]
        if self.kind == GAME and not broken:
            part.claim()
            splits = source.SPLITS if self.split is None else (self.split,)
            for name in splits:
                if (part.home/'reference'/name/'counts.json.gz').is_file():
                    continue
                if all(part.state(p) == 'played' for p in part._split_positions[name]):
                    self._close_partition(name)
        done = part.progress()
        if part.watch is not None:
            # Recreate Watch so newly published proofs (for replay) are reflected, reusing only
            # this process's in-memory verified rows for games whose real input hashes are unchanged.
            part.refresh_watch()
        why = self.halt or self.budget.why or ('cell-decided' if self.boundary else 'repaired' if self.repair else None)
        verdict = None if broken or unknown else part.verdict()
        return dict(done, started=self.budget.started, stopped=why, verdict=verdict, parallel=dict(
            kind=self.kind, workers=self.limits.workers, published=self.published, outside=self.outside, lost=self.lost,
            waiting=sorted(self.staged) if not self.boundary else [],
            reused=[p for p in self.published if p in self.reused], proofs=self._proof_facts(),
            unverified=unknown, repaired=[p for p in self.published if p in self.repair],
            next=next((p for p in todo if p not in self.settled), None), stopped=why))
