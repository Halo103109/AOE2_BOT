"""What was started, finished, lost and published, beside the study and never inside it.

    <data root>/training/rl-loop-parallel/<study folder>/
        coordinator.lock        held by the one coordinator
        binding.json            study and code that this folder belongs to
        events.jsonl            append-only, one line per event
        claims/                 one lock per job, held by the living worker
        attempts/<job>-<n>/     task.json, worker.log, study/ (staged files) and, written last, result.json

An attempt with a result is complete and never repeated. One without is lost, kept for inspection and
never published. Which of the two it is depends on the files alone, not on the events.
"""
from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from . import guard, safeio, source

ROOT = 'rl-loop-parallel'
remote_room = ContextVar('remote_room', default=None)


def dump(path, value):
    """Write a whole file or none."""
    path = Path(path)
    room = remote_room.get()
    if room is not None:
        room.check(room.costs.file(len(json.dumps(value, indent=1).encode())))
    pending = path.with_name('.pending-'+path.name)
    try:
        with pending.open('w', encoding='utf8') as f:
            json.dump(value, f, sort_keys=True, indent=1, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(pending, path)
    except OSError:
        pending.unlink(missing_ok=True)
        raise


def load(path):
    return json.loads(safeio.read(path))


def describe(path):
    return safeio.describe(path)


def events(folder):
    """(all readable events, number of torn lines). A killed writer leaves at most one torn line."""
    path, rows, torn = Path(folder)/'events.jsonl', [], 0
    for line in safeio.read(path).splitlines() if path.is_file() else ():
        try:
            rows.append(json.loads(line))
        except ValueError:
            torn += bool(line)
    return rows, torn


def checked(base, check, studies=None):
    """{(study folder, position): every set of files that passed this check}, as all desks of the data root noted it.

    A call that starts a cell also checks the cells before it, and notes that on its own desk with their study.
    """
    out = {}
    root = Path(base).parent/ROOT
    paths = (root/name/'events.jsonl' for name in studies) if studies is not None else root.glob('*/events.jsonl')
    for path in sorted(paths):
        for r in events(path.parent)[0]:
            if r.get('check') == check:
                out.setdefault((r.get('study', path.parent.name), r['position']), []).append(r['games'])
    return out


class Attempt:
    def __init__(self, folder):
        self.folder, self.stage = Path(folder), Path(folder)/'study'
        self.task = load(self.folder/'task.json')
        done = self.folder/'result.json'
        self.result = load(done) if done.is_file() else None
        files = self.result.get('files') if isinstance(self.result, dict) else None
        self.files = files if isinstance(files, dict) else {}

    def changed(self):
        """Names of staged files that are not what the worker reported."""
        return sorted(rel for rel, facts in self.files.items()
                      if not (self.stage/rel).is_file() or describe(self.stage/rel) != facts)

    def whole(self):
        """Whether the result names all files that a job of this kind leaves. Says nothing about their content."""
        names = sorted(Path(rel).name for rel in self.files)
        if self.task['kind'] != source.GAME:
            return len(names) == 1
        return names == sorted((source.SCHEDULE, *source.FILES)) or (
            len(names) == 2 and names[0].startswith('failed-') and names[1] == source.SCHEDULE)

    def installed(self, home, *, describe=None):
        """Whether the study holds everything that this job leaves, exactly as the worker reported it."""
        desc = describe or globals()['describe']
        return self.whole() and all((home/rel).is_file() and desc(home/rel) == facts
                                    for rel, facts in self.files.items())


class Desk:
    """The folder of one study. Only the coordinator opens it for writing."""
    def __init__(self, base, home):
        self.home = Path(home)
        self.folder = Path(base).parent/ROOT/self.home.name
        self.held = self.log = None

    def open(self, run, binding, *, recheck=None):
        self.held = guard.lock(self.folder/'coordinator.lock')
        if self.held is None:
            raise ValueError(f'another coordinator works on {self.home.name}')
        try:
            if recheck is not None:
                recheck()
            return self._open(run, binding)
        except BaseException:
            self.close()
            raise

    def _open(self, run, binding):
        if os.stat(self.folder).st_dev != os.stat(self.home).st_dev:
            raise ValueError('staging and study need one file system')
        path = self.folder/'binding.json'
        if not path.exists():
            dump(path, binding)
        if load(path) != binding:
            raise ValueError(f'{self.folder} belongs to another study or other code')
        self.run = run
        self.log = open(self.folder/'events.jsonl', 'ab')
        if self.log.tell():
            with open(self.folder/'events.jsonl', 'rb') as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b'\n':
                    self.log.write(b'\n')
        return self

    def close(self):
        """A line that found no room on the disk is lost as if this process had died, and the lock is free anyway."""
        try:
            if self.log is not None:
                self.log.close()
        except OSError as e:
            if not guard.full(e):
                raise
        finally:
            if self.held is not None:
                self.held.close()

    def add(self, event, **facts):
        row = dict(time=datetime.now(timezone.utc).isoformat(timespec='milliseconds'), run=self.run, event=event, **facts)
        self.log.write(json.dumps(row, sort_keys=True, allow_nan=False).encode()+b'\n')
        self.log.flush()
        os.fsync(self.log.fileno())
        return row

    def attempts(self, *, skip_closed=None):
        """Every attempt whose task was written completely, in the order of their names.

        When skip_closed is provided, already-closed attempts that have result.json on disk are skipped
        without parsing their JSON again.
        """
        out = []
        for p in sorted((self.folder/'attempts').glob('*/task.json')):
            folder = p.parent
            if folder.name.startswith('.pending-'):
                continue  # shard-import has not atomically installed this attempt yet
            if skip_closed and folder.name in skip_closed and (folder/'result.json').is_file():
                continue
            out.append(Attempt(folder))
        return out

    def helper_dir(self, prefix):
        """A fresh helper staging directory beside attempts/, on the same file system as the study."""
        base = self.folder/'helpers'
        known = [int(p.name.rpartition('-')[2]) for p in base.glob(prefix+'-*') if p.name.rpartition('-')[2].isdigit()]
        folder = base/f'{prefix}-{max(known, default=0)+1}'
        try:
            (folder/'tmp').mkdir(parents=True)
        except OSError:
            if folder.is_dir():
                folder.rmdir()
            raise
        return folder

    def claim(self, kind, job, *, suffix=None):
        extra = f'-{suffix}' if suffix else ''
        return self.folder/'claims'/f'{kind}-{job}{extra}.lock'

    def new(self, kind, position, job, task, **extra):
        """A fresh staging folder. The task names everything the worker may do."""
        name = f'{kind}-{position:04}-{job[:16]}'
        known = [int(p.name.rpartition('-')[2]) for p in (self.folder/'attempts').glob(name+'-*')]
        folder = self.folder/'attempts'/f'{name}-{max(known, default=0)+1}'
        (folder/'tmp').mkdir(parents=True)
        dump(folder/'task.json', dict(task, kind=kind, position=position, job=job,
                                      claim=str(self.claim(kind, job)), **extra))
        return Attempt(folder)

    def new_parent_run(self, attempt_folder, parent_kind, position, job, task, **extra):
        """A fresh parent-pass run folder inside an existing branch-parallel attempt (never overwrites)."""
        base = Path(attempt_folder)/'parent'
        known = [int(p.name.rpartition('-')[2]) for p in base.glob('run-*') if p.name.rpartition('-')[2].isdigit()]
        folder = base/f'run-{max(known, default=0)+1}'
        (folder/'tmp').mkdir(parents=True)
        dump(folder/'task.json', dict(
            task, kind=parent_kind, position=position, job=job,
            claim=str(self.claim(parent_kind, job)), **extra))
        return folder

    def new_branch_run(self, attempt_folder, branch_kind, position, job, probe_idx, choice_idx, task, **extra):
        """A fresh branch run folder inside an existing branch-parallel attempt (never overwrites)."""
        base = Path(attempt_folder)/'branches'/f'p{probe_idx:03d}-c{choice_idx:03d}'
        known = [int(p.name.rpartition('-')[2]) for p in base.glob('run-*') if p.name.rpartition('-')[2].isdigit()]
        folder = base/f'run-{max(known, default=0)+1}'
        (folder/'tmp').mkdir(parents=True)
        suffix = f'p{probe_idx:03d}-c{choice_idx:03d}'
        dump(folder/'task.json', dict(
            task, kind=branch_kind, position=position, job=job,
            probe_idx=probe_idx, choice_idx=choice_idx,
            claim=str(self.claim(branch_kind, job, suffix=suffix)), **extra))
        return folder
