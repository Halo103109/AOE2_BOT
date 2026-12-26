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
import shutil
import signal
import subprocess
import sys
import time
import zlib

from . import cache, closure, guard, ledger, source, worker
from .evidence import CHECK, Evidence
from .source import FORKS, GAME, PARENT, require

TOOL = source.OWN/'tools/loop_open_parallel.py'
LAUNCH = [sys.executable, '-B', str(TOOL), 'worker']
RANK = ('schedule', 'evidence', 'recording', 'failed', 'summary')       # the summary makes a game exist
POLL = .1
HELPER_MIN_BYTES = 256 * 1024   # avoid spawning helper Python processes for tiny <256 KiB payloads


def _disk_free(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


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
    def __init__(self, attempt, process):
        self.attempt, self.process, self.begun = attempt, process, time.monotonic()
        self.position, self.why, self.peak, self.now, self.threads = attempt.task['position'], None, 0, 0, 0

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


class _Helper:
    """Short-lived isolated batch worker for read-only verification or staged closure shards."""
    def __init__(self, folder, process):
        self.folder, self.process, self.begun = folder, process, time.monotonic()
        self.peak, self.now, self.threads = 0, 0, 0

    def watch(self):
        self.now, peak, threads = guard.usage(self.process.pid)
        self.peak, self.threads = max(self.peak, peak), max(self.threads, threads)

    def kill(self):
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
    def __init__(self, part, select, kind, *, engine, profile, limits, upto=None, split=None, retry=False,
                 max_games=None, max_minutes=None, launch=None, say=None):
        require(kind in source.KINDS, 'unknown kind of job')
        self.part, self.kind, self.limits, self.retry = part, kind, limits, retry
        self.launch, self.say = launch or LAUNCH, say or (lambda row: None)
        self.upto, self.split = upto, split
        self.task = dict(select=select, engine=str(Path(engine).resolve()), profile=str(Path(profile).resolve()),
                         base=str(part.base), producer=str(part.source.root), source=part.source.describe(),
                         binding=part.binding(), parent=os.getpid())
        self.budget = part.source.tool.Budget(max_games, max_minutes, self._enough)
        self.desk = ledger.Desk(part.base, part.home)
        self.session = part.session
        self.stats = dict(checked_cached=0, checked_inspected=0, rows_cached=0, rows_computed=0,
                          inspect_workers=0, closure_workers=0)
        part.source.attach_session(self.session, read_cache=part._read_cache, stats=self.stats)
        self.running, self.staged, self.rows, self.settled = {}, {}, {}, set()
        self.published, self.outside, self.lost = [], [], []
        self.halt, self.boundary, self.signals, self._asked = None, False, 0, {}
        self.repair, self.evidence = [], None
        self.peak = dict(workers=0, together=0, one=0, coordinator=0, total_rss=0, threads=0,
                         memory_left=guard.memory(), disk_left=_disk_free(part.home))
        self.processor = 0.
        self.degraded_count = 0
        self.worker_seconds = 0.
        self.first_start = None
        self.last_publish = None
        self.phases = dict(survey=0., route=0., todo_recover=0., staging=0., publish=0., closure=0., finish=0.)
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
        self.desk.open(f'{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}-{os.getpid()}', self.part.binding())
        before = {s: signal.signal(s, self._signal) for s in (signal.SIGINT, signal.SIGTERM)}
        begun = time.monotonic()
        try:
            self.desk.add('start', kind=self.kind, limits=self.limits.describe(), source=self.part.source.describe(),
                          upto=self.upto, split=self.split, retry=self.retry, max_games=self.budget.games)
            t0 = time.monotonic()
            self._survey()
            self.phases['survey'] += time.monotonic()-t0
            if self.kind == GAME and not self.repair:
                t0 = time.monotonic()
                self.part.allow()
                self.phases['route'] += time.monotonic()-t0
            t0 = time.monotonic()
            todo = self._todo()
            self._recover()
            self.phases['todo_recover'] += time.monotonic()-t0
            while True:
                self._reap()
                self._publish(todo)
                self._dispatch(todo)
                if not self.running:
                    break
                self._measure()
                time.sleep(POLL)
            self._leave(todo)
            t0 = time.monotonic()
            done = self._finish(todo)
            self.phases['finish'] += time.monotonic()-t0
            seconds = round(time.monotonic()-begun, 3)
            sim_seconds = (round(self.last_publish - self.first_start, 3)
                           if self.first_start is not None and self.last_publish is not None else 0.)
            facts = dict(
                done['parallel'], seconds=seconds, processor_seconds=round(self.processor, 3),
                peak=self.peak, requested_workers=self.limits.workers, observed_workers=self.peak['workers'],
                jobs_started=self.budget.started, jobs_completed=len(self.published)+len(self.outside),
                degraded=self.degraded_count > 0, degraded_events=self.degraded_count,
                simulation_seconds=sim_seconds, worker_seconds=round(self.worker_seconds, 3),
                phases={k: round(v, 3) for k, v in self.phases.items()},
                verification=dict(self.stats),
            )
            self.desk.add('end', **facts)
            return dict(done, parallel=facts)
        except BaseException as e:
            self.desk.add('error', error=type(e).__name__, reason=str(e)[:512])
            raise
        finally:
            for h in self._helpers:
                h.kill()
                h.process.wait()
            self._helpers.clear()
            for w in self.running.values():
                w.kill('coordinator-stopped')
                w.process.wait()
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
            return 1
        by_mem = max(1, (free - self.limits.reserve) // max(1, self.limits.worker))
        chosen = min(cap, by_mem)
        if chosen < cap:
            self.degraded_count += 1
        return chosen

    def _run_helpers(self, prefix, tasks):
        """Run a small batch of isolated helper processes via self.launch and collect their results."""
        launched = []
        handed_off = False
        try:
            for idx, payload in enumerate(tasks, 1):
                folder = self.desk.helper_dir(f'{prefix}-{idx}')
                ledger.dump(folder/'task.json', payload)
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(folder/'tmp'),
                           **dict.fromkeys(guard.THREADS, '1'))
                with open(folder/'worker.log', 'ab') as log:
                    proc = subprocess.Popen([*self.launch, str(folder/'task.json')], stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=log, env=env, start_new_session=True)
                helper = _Helper(folder, proc)
                launched.append((helper, payload))
                self._helpers.append(helper)
            live = [h for h, _ in launched]
            while live:
                if self.signals:
                    for h in live:
                        h.kill()
                    for h in live:
                        h.process.wait()
                    raise ValueError(f'stopped by a signal during {prefix}')
                still = []
                for h in live:
                    ended = h.ended()
                    if ended is None:
                        h.watch()
                        still.append(h)
                    else:
                        _, proc_s = ended
                        self.processor += proc_s
                        self.peak['one'] = max(self.peak['one'], h.peak)
                        self.peak['threads'] = max(self.peak['threads'], h.threads)
                if still:
                    mine, free = guard.usage(os.getpid())[1], guard.memory()
                    together = sum(h.now for h in still)
                    self.peak['together'] = max(self.peak['together'], together)
                    self.peak['coordinator'] = max(self.peak['coordinator'], mine)
                    self.peak['total_rss'] = max(self.peak.get('total_rss', 0), mine + together)
                    self.peak['memory_left'] = min(self.peak['memory_left'], free)
                    self.peak['disk_left'] = min(self.peak.get('disk_left', _disk_free(self.part.home)),
                                                 _disk_free(self.part.home))
                    time.sleep(POLL)
                live = still
            out = []
            for h, task_payload in launched:
                res_path = h.folder/'result.json'
                if h.process.returncode != 0 or not res_path.is_file():
                    err_path = h.folder/'error.json'
                    detail = ledger.load(err_path).get('reason', 'helper failed') if err_path.is_file() else f'exit {h.process.returncode}'
                    raise ValueError(f'{prefix} helper failed: {detail}')
                try:
                    result = ledger.load(res_path)
                except (OSError, ValueError) as e:
                    raise ValueError(f'{prefix} helper produced unreadable result: {e}') from e
                require(isinstance(result, dict) and result.get('kind') == prefix
                        and isinstance(result.get('items'), list),
                        f'{prefix} helper produced malformed result')
                out.append((h.folder, result, task_payload['positions']))
            handed_off = True
            return out
        finally:
            for h, _ in launched:
                if h in self._helpers:
                    self._helpers.remove(h)
                if h.process.poll() is None:
                    h.kill()
                    h.process.wait()
                if not handed_off:
                    shutil.rmtree(h.folder, ignore_errors=True)

    def _survey(self):
        """Rules 6 to 8 for everything that is already recorded, before any of its results is asked about."""
        self.evidence = Evidence(self.part)
        recorded = self.part.recorded()
        broken = self.part.broken(recorded)
        require(self.kind == GAME or not broken, f'games {broken} lack files, run collect first')
        self.repair = broken
        if self.kind != GAME:
            return                  # the replay itself proves far more
        self._check(self.part, recorded, broken)
        for other in [] if broken else self.part.others():
            recorded = other.recorded()
            missing = other.broken(recorded)
            require(not missing, f'games {missing} of {other.name} lack files, so nobody knows which cell is next. '
                    f'Run collect --part {other.name} first')
            self._check(other, recorded)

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
            if self.evidence.holds(part, pos, folder):
                self.stats['checked_cached'] += 1
                if not mine:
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

    def _recover(self):
        """Complete attempts of earlier calls are used as they are, whatever became of their coordinator."""
        rows = ledger.events(self.desk.folder)[0]
        closed = {r['attempt'] for r in rows if r['event'] in ('published', 'refused', 'superseded')}
        known = {r['attempt'] for r in rows if r['event'] == 'lost'}
        for a in self.desk.attempts(skip_closed=closed):
            name, position = a.folder.name, a.task['position']
            facts = dict(kind=a.task['kind'], position=position, attempt=name)
            if a.result is None:
                claim = guard.lock(a.task['claim'])
                require(claim is not None, f'a worker of an earlier call still runs: {name}')
                claim.close()
                if name not in known:
                    self.desk.add('lost', why='coordinator-gone', **facts)
            elif name in closed:
                continue
            elif a.installed(self.part.home) and self._ours(a):
                # Its coordinator ended between the last file and the event.
                self._published(a, recovered=True)
            elif a.task['kind'] != self.kind:
                continue
            elif (self.part.proved(position, self.kind, describe=self.evidence.describe_path) if self.kind != GAME else
                  self.part.state(position) == 'played' and position not in self.repair):
                self.desk.add('superseded', files=a.files, **facts)
            else:
                self._stage(a, recovered=True)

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

    def _reap(self):
        for position, w in sorted(self.running.items()):
            ended = w.ended()
            if ended is None:
                continue
            del self.running[position]
            code, processor = ended
            self.processor += processor
            self.peak['one'] = max(self.peak['one'], w.peak)
            facts = dict(exit=code, peak=w.peak, threads=w.threads, processor_seconds=round(processor, 3))
            attempt = ledger.Attempt(w.attempt.folder)
            if attempt.result is not None:          # written last, so it is whole however the process ended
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

    def _published(self, attempt, *, verified_row=None, **facts):
        """Note a result whose files are all in place, a game with the bytes that rule 6 was asked about."""
        position, kind = attempt.task['position'], attempt.task['kind']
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

    def _dispatch(self, todo):
        """Rules 1 and 3 and the limits of the machine, before every single start."""
        while True:
            open_ = [p for p in todo if p not in self.settled]
            free = [p for p in open_ if p not in self.staged and p not in self.running]
            if self.signals and not self.halt:
                self.halt = 'signal'
            if self.signals > 1:
                for w in self.running.values():
                    w.kill('signal')
            if (self.halt or self.boundary or not free or len(self.running) >= self.limits.workers
                    or open_.index(free[0]) > self.limits.ahead):
                return
            if self.budget.why is None and not self._room():
                return
            if self.budget():
                return
            self._alone()
            self.part.claim()
            self._unmoved()
            self._start(free[0])

    def _room(self):
        """Enough disk, and enough memory for one more worker beside what the running ones may still take."""
        avail = _disk_free(self.part.home)
        if 'disk_left' in self.peak:
            self.peak['disk_left'] = min(self.peak['disk_left'], avail)
        if avail < self.limits.disk:
            self.halt = 'low-disk'
            return False
        for w in self.running.values():
            w.watch()
        owed = sum(max(0, self.limits.worker-w.now) for w in self.running.values())
        free = guard.memory()
        self.peak['memory_left'] = min(self.peak['memory_left'], free)
        if free >= self.limits.reserve+self.limits.worker+owed:
            return True
        if not self.running:
            self.halt = 'low-memory'
        elif hasattr(self, 'degraded_count'):
            self.degraded_count += 1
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
        self.peak['workers'] = max(self.peak['workers'], len(self.running))
        self.say(dict(stage='started', kind=self.kind, position=position, attempt=attempt.folder.name, pid=process.pid))

    def _measure(self):
        for w in self.running.values():
            w.watch()
            if time.monotonic()-w.begun > 60*self.limits.job_minutes:
                w.kill('timeout')
        mine, free = guard.usage(os.getpid())[1], guard.memory()
        together = sum(w.now for w in self.running.values())
        self.peak.update(together=max(self.peak['together'], together),
                         one=max([self.peak['one'], *(w.peak for w in self.running.values())]),
                         threads=max([self.peak['threads'], *(w.threads for w in self.running.values())]),
                         coordinator=max(self.peak['coordinator'], mine),
                         memory_left=min(self.peak['memory_left'], free))
        if 'total_rss' in self.peak:
            self.peak['total_rss'] = max(self.peak['total_rss'], mine + together)
        if 'disk_left' in self.peak:
            self.peak['disk_left'] = min(self.peak['disk_left'], _disk_free(self.part.home))
        if free < self.limits.reserve/2 and len(self.running) > 1:
            # Give up the game that is needed last, before the system picks a process of its own choice.
            self.running[max(self.running)].kill('low-memory')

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
        require(avail >= self.limits.disk, 'insufficient disk to close partition')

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
                    require(not self.signals, 'stopped by a signal while closing partition')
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
            part.watch = part.source.tool.Watch(part.sheet, part.name, part.home)
        why = self.halt or self.budget.why or ('cell-decided' if self.boundary else 'repaired' if self.repair else None)
        verdict = None if broken or unknown else part.verdict()
        return dict(done, started=self.budget.started, stopped=why, verdict=verdict, parallel=dict(
            kind=self.kind, workers=self.limits.workers, published=self.published, outside=self.outside, lost=self.lost,
            waiting=sorted(self.staged) if not self.boundary else [],
            unverified=unknown, repaired=[p for p in self.published if p in self.repair],
            next=next((p for p in todo if p not in self.settled), None), stopped=why))
