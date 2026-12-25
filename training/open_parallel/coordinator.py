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

import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zlib

from . import guard, ledger, source
from .evidence import CHECK, Evidence
from .source import GAME, require

TOOL = source.OWN/'tools/loop_open_parallel.py'
LAUNCH = [sys.executable, '-B', str(TOOL), 'worker']
RANK = ('schedule', 'evidence', 'recording', 'failed', 'summary')       # the summary makes a game exist
POLL = .5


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
        os.killpg(self.process.pid, signal.SIGKILL)

    def ended(self):
        """(exit code, processor seconds) once the process is gone."""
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
        self.running, self.staged, self.rows, self.settled = {}, {}, {}, set()
        self.published, self.outside, self.lost = [], [], []
        self.halt, self.boundary, self.signals, self._asked = None, False, 0, {}
        self.repair, self.evidence = [], None
        self.peak = dict(workers=0, together=0, one=0, coordinator=0, threads=0, memory_left=guard.memory())
        self.processor = 0.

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
            self._survey()
            if self.kind == GAME and not self.repair:
                self.part.allow()
            todo = self._todo()
            self._recover()
            while True:
                self._reap()
                self._publish(todo)
                self._dispatch(todo)
                if not self.running:
                    break
                self._measure()
                time.sleep(POLL)
            self._leave(todo)
            done = self._finish(todo)
            seconds = round(time.monotonic()-begun, 3)
            facts = dict(done['parallel'], seconds=seconds, processor_seconds=round(self.processor, 3), peak=self.peak)
            self.desk.add('end', **facts)
            return dict(done, parallel=facts)
        except BaseException as e:
            self.desk.add('error', error=type(e).__name__, reason=str(e)[:512])
            raise
        finally:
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
        name, able = 'the study' if mine else part.name, part if mine else None
        for position, folder in recorded.items():
            require(not self.signals, 'stopped by a signal while checking the study, nothing was started')
            if position in broken:
                continue
            files, known = self.evidence.files(folder), self.evidence.holds(part, position, folder)
            try:
                if not known:
                    able = able or part.cell(part.name, engine=self.task['engine'], profile=self.task['profile'])
                    able.inspect(position, part.home)
                if not mine:
                    part.trusted(position)
            except Exception as e:
                raise ValueError(f'game {position} of {name} is not the frozen one, nothing was changed. Look at '
                                 f'{folder} and move it away first: {e}') from e
            self.evidence.use(part, position, folder, files)
            if not known:
                facts = dict(kind=GAME, position=position, **({} if mine else dict(study=part.home.name)))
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
            return [p for p, state in self.found.items() if state == 'played' and not self.part.proved(p, self.kind)]
        return [p for p, state in self.found.items() if state is None or self.retry and state == 'failed']

    def _recover(self):
        """Complete attempts of earlier calls are used as they are, whatever became of their coordinator."""
        rows = ledger.events(self.desk.folder)[0]
        closed = {r['attempt'] for r in rows if r['event'] in ('published', 'refused', 'superseded')}
        known = {r['attempt'] for r in rows if r['event'] == 'lost'}
        for a in self.desk.attempts():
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
            elif (self.part.proved(position, self.kind) if self.kind != GAME else
                  self.part.state(position) == 'played' and position not in self.repair):
                self.desk.add('superseded', files=a.files, **facts)
            else:
                self._stage(a, recovered=True)

    # --- results ---

    def _stage(self, attempt, **facts):
        """Check what a worker left. A wrong file is never published and stops the call."""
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
            self.desk.add('refused', kind=self.kind, position=position, attempt=name, reason=str(e)[:512])
            raise
        self.staged[position], self.rows[position] = attempt, row
        self.desk.add('staged', kind=self.kind, position=position, attempt=name, files=attempt.files,
                      seconds=attempt.result.get('seconds'), **facts)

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
        self._published(attempt)
        row = self.rows.pop(position)
        del self.staged[position]
        self.settled.add(position)
        self.published.append(position)
        self.say(dict(stage='published', kind=self.kind, position=position, job=self.part.keys[position-1],
                      **({k: row[k] for k in ('state', 'status', 'ending') if k in row} if row else {})))

    def _published(self, attempt, **facts):
        """Note a result whose files are all in place, a game with the bytes that rule 6 was asked about."""
        position, kind = attempt.task['position'], attempt.task['kind']
        # A recovered game was asked by the survey of this call, and only a call for games has one.
        if kind == self.kind == GAME and self.part.state(position) == 'played':
            folder = self.part.home/self.part.folder(position)
            facts.update(check=CHECK, games=self.evidence.files(folder))
            self.evidence.use(self.part, position, folder, facts['games'])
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
        disk = os.statvfs(self.part.home)
        if disk.f_bavail*disk.f_frsize < self.limits.disk:
            self.halt = 'low-disk'
            return False
        owed = sum(max(0, self.limits.worker-w.now) for w in self.running.values())
        if guard.memory() >= self.limits.reserve+self.limits.worker+owed:
            return True
        if not self.running:
            self.halt = 'low-memory'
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
        self.running[position] = Worker(attempt, process)
        self.peak['workers'] = max(self.peak['workers'], len(self.running))
        self.say(dict(stage='started', kind=self.kind, position=position, attempt=attempt.folder.name, pid=process.pid))

    def _measure(self):
        for w in self.running.values():
            w.watch()
            if time.monotonic()-w.begun > 60*self.limits.job_minutes:
                w.kill('timeout')
        mine, free = guard.usage(os.getpid())[1], guard.memory()
        self.peak.update(together=max(self.peak['together'], sum(w.now for w in self.running.values())),
                         one=max([self.peak['one'], *(w.peak for w in self.running.values())]),
                         threads=max([self.peak['threads'], *(w.threads for w in self.running.values())]),
                         coordinator=max(self.peak['coordinator'], mine), memory_left=min(self.peak['memory_left'], free))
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

    def _finish(self, todo):
        """Let the original command close finished partitions. It is told to stop before any new game."""
        part, pilot = self.part, self.part.source.pilot
        broken = self.repair and part.broken()
        unknown = [] if part.watch is None or broken else self.evidence.gaps(part)[1]
        if self.kind == GAME and not broken:
            count = len(part.scope(None, self.split)) if self.upto is None else self.upto
            done = pilot.collect(part.run, count, retry=self.retry, split=self.split, stop=lambda: True, brief=True)
        else:
            done = pilot.progress(part.home, part.frozen)
        if part.watch is not None:
            part.watch = part.source.tool.Watch(part.sheet, part.name, part.home)
        why = self.halt or self.budget.why or ('cell-decided' if self.boundary else 'repaired' if self.repair else None)
        verdict = None if broken or unknown else part.verdict()
        return dict(done, started=self.budget.started, stopped=why, verdict=verdict, parallel=dict(
            kind=self.kind, workers=self.limits.workers, published=self.published, outside=self.outside, lost=self.lost,
            waiting=sorted(self.staged) if not self.boundary else [],
            unverified=unknown, repaired=[p for p in self.published if p in self.repair],
            next=next((p for p in todo if p not in self.settled), None), stopped=why))
