"""A private work directory per position. Only a complete, proved parent is renamed into view."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import stat
from uuid import uuid4

from pi_match import contract, metrics
from pi_match.runtime import _safe_path
from training.loop import archive
from training.loop.protocol import digest, fingerprint, require
from training.open_parallel import guard

PLAN = '32a4d7add602288526bc51168d93c1581b9207edca990becd3fd8e1f6faecc50'
POSITIONS = range(1, 13)
GAME = {'summary.json.gz', 'recording.json.gz', 'evidence.json.gz'}
PROJECT = Path(__file__).resolve().parents[1]
TEMP = re.compile(r'\.partial-[a-z0-9_]{8}')


def registration(smoke):
    plan = contract.registration()
    require(digest(plan) == PLAN, 'changed pi_match source or registration')
    return contract.registration(smoke=True, fixtures=True) if smoke else plan


def _directory(path):
    require(_safe_path(path).is_dir(), 'expected a plain directory')


def _file(path):
    require(stat.S_ISREG(_safe_path(path).stat().st_mode), 'expected a regular file')


def _sync(folder):
    fd = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _locked(folder, busy):
    """Use the rolling store's directory flock. Never unlock a fork's shared file description."""
    _directory(folder)
    fd = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise guard.Paused(busy) from exc
        require(os.path.samestat(os.fstat(fd), folder.lstat()), 'lock directory changed')
        yield fd
    finally:
        os.close(fd)


def _domain(seal):
    # This is a fixed shared mount, deliberately independent of the output,
    # checkout, cwd, HOME, TMPDIR and any CLI/environment override.
    require(fingerprint(seal), 'invalid plan identity')
    return Path('/tmp')/f'aoe2-pi-{os.geteuid()}-{seal}'


def _owner(root, seal):
    st = root.stat()
    return '.pi-owner-'+digest([seal, os.geteuid(), str(root), st.st_dev, st.st_ino])


@contextmanager
def _authorized(root, seal, *, bind):
    """Exactly one primary directory per schedule, also between invocations.

    Two matching empty directories are the durable binding. mkdir is atomic.
    A crash between the two requires repeating bind on the original root.
    Neither running nor reporting may create, replace or repair a binding.
    """
    domain = _safe_path(_domain(seal))
    require(not root.is_relative_to(domain) and not domain.is_relative_to(root),
            'output overlaps the plan lock')
    if bind:
        domain.mkdir(mode=0o700, exist_ok=True)
    require(domain.is_dir(), 'missing plan lock domain, Dot must bind the primary output first')
    with _locked(domain, 'plan-busy') as lock:
        st = os.fstat(lock)
        require(st.st_uid == os.geteuid() and stat.S_IMODE(st.st_mode) == 0o700,
                'unsafe plan lock ownership or permissions')
        entries = os.listdir(lock)
        new = bind and not entries
        if new:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(root.is_dir(), 'missing primary output, cannot change or recreate it')
        with _locked(root, 'output-busy') as output:
            st = os.fstat(output)
            require(st.st_uid == os.geteuid() and not st.st_mode & 0o022, 'unsafe primary output permissions')
            name = _owner(root, seal)
            if new and not os.listdir(output):
                os.mkdir(name, 0o700, dir_fd=output)
                os.fsync(output)
            require(new or entries == [name], 'different primary output or missing plan binding')
            _directory(root/name)
            require(not any((root/name).iterdir()), 'invalid primary marker')
            if new:
                os.mkdir(name, 0o700, dir_fd=lock)
                os.fsync(lock)
            _directory(domain/name)
            require(not any((domain/name).iterdir()) and os.listdir(lock) == [name]
                    and os.path.samestat(os.fstat(lock), domain.lstat())
                    and os.path.samestat(os.fstat(output), root.lstat()), 'changed plan binding')
            yield root


@contextmanager
def exclusive(out, plan, protected, *, create, bind=False):
    root = _safe_path(out)
    require(not {p.casefold() for p in root.parts}.intersection(('.git', 'rl-loop', 'rl-loop-parallel'))
            and all(not root.is_relative_to(p) and not p.is_relative_to(root)
                    for p in [PROJECT, *(Path(x).resolve() for x in protected)]),
            'use a dedicated output outside the checkout, study and inputs')
    if not plan['smoke']:
        require(digest(plan) == PLAN and Path(out).is_absolute(), 'need registered plan and absolute primary path')
        with _authorized(root, PLAN, bind=bind):
            yield root
        return
    require(not bind, 'cannot bind a smoke fixture')
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _locked(root, 'output-busy'):
        require(not any(root.glob('.pi-owner-*')), 'primary output reserved for the registered plan')
        yield root


def _recover(folder, known, lost):
    """Handle SIGKILL inside archive.write. Never repair a damaged final name.

    A crash between link and unlink leaves the native file with two names.
    Only drop the extra temporary name of that exact inode. Preserve all
    uncommitted single-link temporaries separately, outside the archive.
    """
    for temp in folder.glob('.partial-*'):
        st = temp.lstat()
        require(TEMP.fullmatch(temp.name) and stat.S_ISREG(st.st_mode),
                'unexpected archive temporary')
        if st.st_nlink == 1:
            temp.rename(lost/uuid4().hex)
        else:
            require(st.st_nlink == 2 and any(
                p.name in known and not p.is_symlink() and p.samefile(temp) for p in folder.iterdir()),
                'foreign link to archive temporary')
            temp.unlink()


def _contents(folder, allowed, *, lost=None):
    _directory(folder)
    if lost is not None:
        _recover(folder, allowed, lost)
    names = {p.name for p in folder.iterdir()}
    require(names <= allowed, f'unexpected files in {folder.name}')
    return names


def _archive(folder, name, expected=None):
    path = folder/name
    _file(path)
    return archive.read(path, expected)


class Store:
    def __init__(self, root, check, *, create):
        self.root, self.check = root, check
        self.plan = check.plan
        self.binding = dict(schema='ab.pi-parallel.binding.v1', **contract.FLAGS, diagnostic=check.binding)
        self.stage, self.parents = root/'stage', root/'parents'
        self.attempts, self.pins = root/'attempts', root/'verified'
        self.final = root/'comparison.json.gz'
        self.schedule = digest(dict(jobs=self.plan['jobs'], pool=check.pool.identity,
                                    entries=check.pool.entries, engine=check.pool.engine, settings=check.settings))
        names = {'binding.json.gz', 'stage', 'parents', 'attempts', 'verified', self.final.name}
        owner = None if self.plan['smoke'] else _owner(root, PLAN)
        if owner is not None:
            _directory(root/owner)
            names.add(owner)
        marker = root/'binding.json.gz'
        # Even the very first write can be interrupted before the final
        # name exists. Only unlinked archive temporaries may accompany it.
        if create and all(TEMP.fullmatch(p.name) and stat.S_ISREG(p.lstat().st_mode)
                          and p.lstat().st_nlink == 1 for p in root.iterdir() if p.name != owner):
            archive.write(marker, self.binding)
        if create and marker.is_file() and not marker.is_symlink() and marker.stat().st_nlink == 2:
            # Interrupted initial publication: both names must be in this root.
            for twin in root.glob('.partial-*'):
                if (TEMP.fullmatch(twin.name) and not twin.is_symlink()
                        and twin.samefile(marker)):
                    archive.read(marker, digest(self.binding))
                    twin.unlink()
                    break
        _archive(root, marker.name, digest(self.binding))
        for folder in (self.stage, self.parents, self.attempts, self.pins):
            if create:
                folder.mkdir(mode=0o700, exist_ok=True)
            _directory(folder)
            require(folder.stat().st_dev == root.stat().st_dev, 'cross-device output')
        _contents(root, names, lost=self.attempts if create else None)
        if os.path.lexists(self.final):
            _file(self.final)
        slots = set(map(str, POSITIONS))
        staged, done = (_contents(folder, slots) for folder in (self.stage, self.parents))
        require(not staged.intersection(done), 'position is both staged and published')
        for folder, slots_present in ((self.stage, staged), (self.parents, done)):
            for name in slots_present:
                _directory(folder/name)
        require(not os.path.lexists(self.final) or done == slots, 'incomplete published comparison')
        verified = _contents(self.pins, {f'{i}.json.gz' for i in POSITIONS},
                             lost=self.attempts if create else None)
        pinned = {name.split('.')[0] for name in verified}
        require(done <= pinned <= done | staged, 'missing verified evidence or parent directory')
        if create:
            _sync(root)
        self.done = {}

    def _inspect(self, folder, i, *, published):
        """Derive the expected receipt from native evidence, never from a worker's status."""
        lost = None if published else self.attempts
        check = self.check
        job = self.plan['jobs'][i-1]
        key = digest(dict(pool=check.pool.identity, job=job, options=check.settings))
        marker, schedule = 'pi-match.json.gz', 'schedule.json.gz'
        pin = f'{i}.json.gz'
        verified = published or os.path.lexists(self.pins/pin)
        names = _contents(folder, {marker, schedule, 'games', 'proofs'}, lost=lost)
        if not names and not verified:
            return None
        _archive(folder, marker, digest(check.binding))
        if schedule not in names:
            require(not verified and names == {marker}, 'missing staged schedule')
            return None
        _archive(folder, schedule, self.schedule)
        # Recover a native write interrupted between link and unlink *before*
        # Diagnostic._position correctly rejects any remaining hard links.
        proofs = _contents(folder/'proofs', {f'{i}.json.gz'}, lost=lost) if 'proofs' in names else set()
        games = _contents(folder/'games', {key}, lost=lost) if 'games' in names else set()
        game = folder/'games'/key
        failures = []
        files = set()
        if games:
            _directory(game)
            failures = sorted(p.name for p in game.glob('failed-*.json.gz'))
            files = _contents(game, GAME.union(failures), lost=lost)
            for name in files:
                _file(game/name)
            for name in failures:
                failed = _archive(game, name)
                require(name == f'failed-{digest(failed)}.json.gz' and digest(failed['job']) == digest(job)
                        and failed['pool'] == check.pool.identity, 'unrelated failure record')
        _, _, receipt = check._position(folder, i)
        if not proofs:
            require(not verified, 'missing published proof')
            if 'summary.json.gz' in files:
                check._read(folder, i)  # complete game, only physical proof is missing
            else:
                for name in files & GAME:
                    _archive(game, name)  # immutable partial, refuse corruption before playing
            return None
        _, record, _ = check._read(folder, i)
        _archive(receipt.parent, receipt.name, digest(record))
        commit = dict(schema='ab.pi-parallel.position.v1', **contract.FLAGS, position=i, job=digest(job),
                      schedule=self.schedule, binding=digest(self.binding), receipt=digest(record),
                      failures=failures)
        if verified:
            _archive(self.pins, pin, digest(commit))
        return commit, dict(record['row'], receipt=digest(record), replay=record['replay'],
                            prior_failures=failures)

    def publish(self, i, *, expected=None):
        source, target = self.stage/str(i), self.parents/str(i)
        require(type(i) is int and i in POSITIONS and not os.path.lexists(target), 'refuse to overwrite a parent')
        result = self._inspect(source, i, published=False)
        require(result is not None, 'worker did not produce a parent proof')
        commit, row = result
        require(expected is None or row['receipt'] == expected, 'worker reported a different receipt')
        require(all(r['match'] != row['match'] for r in self.done.values()), 'duplicate match')
        for folder in (source/'proofs', self.check._position(source, i)[1], source/'games', source, self.stage):
            _sync(folder)
        # Anchor the proof outside the directory. A lost committed parent must
        # never be mistaken for a missing game, even before the final report.
        archive.write(self.pins/f'{i}.json.gz', commit)
        _sync(self.pins)
        source.rename(target)  # same filesystem, one writer, complete directory or nothing
        _sync(self.parents)
        _sync(self.stage)
        self.done[i] = row

    def recover(self, *, create, poll):
        """No simulator calls. Proved but unpublished positions are recovered before any new work."""
        ready = []
        for i in POSITIONS:
            poll()
            target, source = self.parents/str(i), self.stage/str(i)
            if target.exists():
                _, row = self._inspect(target, i, published=True)
                self.done[i] = row
            elif create and source.exists():
                if self._inspect(source, i, published=False) is not None:
                    ready.append(i)
            else:
                require(create, 'missing published parent')
        require(len({r['match'] for r in self.done.values()}) == len(self.done), 'duplicate stored match')
        for i in ready:
            poll()
            self.publish(i)
        return ready

    def finish(self, *, create, poll):
        require(set(self.done) == set(POSITIONS) and not any(self.stage.iterdir()), 'incomplete run')
        require(_contents(self.parents, set(map(str, POSITIONS))) == set(map(str, POSITIONS)),
                'unexpected final position set')
        _archive(self.root, 'binding.json.gz', digest(self.binding))
        if create and not self.final.exists():
            # A run may span hours. Refresh the evidence, not just cached rows,
            # before publishing the unique comparison. Never replay here.
            for i in POSITIONS:
                poll()
                _, row = self._inspect(self.parents/str(i), i, published=True)
                require(digest(row) == digest(self.done[i]), 'parent changed during run')
        report = dict(metrics.compare(self.plan, [self.done[i] for i in POSITIONS]), binding=self.check.binding)
        if create and not self.final.exists():
            poll()
            archive.write(self.final, report)
            _sync(self.root)
        _archive(self.root, self.final.name, digest(report))
        return report
