"""Locks, limits and measurements of processes. Linux only, like the hard links of the archive."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import ctypes
import errno
import fcntl
import os
from pathlib import Path
import re
import signal

GIB = 1 << 30
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')
# Original commands that may write a study, and their stages that never do.
WRITERS = ('loop_open_study', 'loop_reference_pilot', 'loop_reference', 'training.loop')
READING = {'preview', 'status', 'quality', 'report', 'plan', 'schema'}


class Paused(ValueError):
    """This machine cannot go on now: `why`. Says nothing about the work itself, which may go on later."""
    def __init__(self, why, message=None):
        super().__init__(message or f'paused: {why}')
        self.why = why


def full(error):
    """Whether a write failed because the file system or a quota has no blocks or no inodes left."""
    return isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT)


def block(path):
    """Bytes that even the smallest file takes on this file system."""
    return max(512, os.statvfs(path).f_frsize)


def lock(path):
    """An open file that holds this lock until it is closed or its process dies, or None if it is held."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, 'ab')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def held(path):
    """Whether some process holds this lock. Only looks, so it never gets in the way of one."""
    try:
        inode = os.stat(path).st_ino
        rows = [line.split() for line in Path('/proc/locks').read_text().splitlines()]
    except OSError:
        return False
    return any('FLOCK' in r and r[r.index('FLOCK')+4].rpartition(':')[2] == str(inode) for r in rows)


def die_with(parent):
    """The kernel kills this process when its coordinator dies, however that happens."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0):      # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), 'no parent death signal')
    if os.getppid() != parent:                      # it died before the call above
        raise SystemExit('the coordinator of this task is gone')


def _number(path):
    try:
        text = Path(path).read_text().split()[0]
    except (OSError, IndexError):
        return None
    return int(text) if text.isdigit() else None


def _field(path, name):
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(name):
                return int(line.split()[1])
    except (OSError, IndexError, ValueError):
        pass
    return None


def memory():
    """Bytes that new work may still use, by the machine and by the limit of a container."""
    free = (_field('/proc/meminfo', 'MemAvailable:') or 0)*1024
    for limit, used, stat, cache in (
            ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory.stat', 'inactive_file '),
            ('/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/memory/memory.usage_in_bytes',
             '/sys/fs/cgroup/memory/memory.stat', 'total_inactive_file ')):
        most, now = _number(limit), _number(used)
        if most is not None and now is not None:
            free = min(free, most-now+(_field(stat, cache) or 0))
    return max(0, free)


def cpu_slots():
    """Whole processors that work may be given, by affinity and by the quota of a container. 0 is possible."""
    count = len(os.sched_getaffinity(0))
    try:
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        count = min(count, int(quota)//int(period))
    except (OSError, ValueError):
        pass
    return max(0, count)


def cpus():
    """Processors this process may use, never less than the one it runs on."""
    return max(1, cpu_slots())


def usage(pid):
    """(resident bytes, peak resident bytes, threads) of a live process, or zeros."""
    path = f'/proc/{pid}/status'
    return tuple((_field(path, name) or 0)*unit for name, unit in (('VmRSS:', 1024), ('VmHWM:', 1024), ('Threads:', 1)))


def _command(args):
    """(tool, the arguments after it) of an original command that may write, or None."""
    if not args or not Path(args[0]).name.startswith('python'):
        return None
    for i, arg in enumerate(args[1:], 1):
        name = Path(arg).stem if arg.endswith('.py') else arg.removeprefix('tools.')
        if arg.endswith('training/loop/__main__.py'):
            name = 'training.loop'
        if name in WRITERS and (arg.endswith('.py') or args[i-1] == '-m'):
            rest = args[i+1:]
            return None if rest and rest[0] in READING or name == 'training.loop' and not rest else (name, rest)
    return None


def _elsewhere(name, rest, base, cwd=None):
    """Whether this command certainly works on another data root. cwd is known only for `python -m`."""
    for i, arg in enumerate(rest):
        if arg.startswith('--data-root'):
            value = arg.partition('=')[2] or next(iter(rest[i+1:]), '')
            root = Path(cwd, value) if cwd and value else Path(value)
            return root.is_absolute() and (root/'training'/base.name).resolve() != base
    study = Path(cwd or '', rest[0]) if name == 'loop_reference' and rest else None
    return study is not None and study.is_absolute() and study.resolve().parent != base


def foreign(base):
    """[(pid, tool)] of running original commands that may write below this folder.

    Those commands take no lock, so they can only be seen among the processes of this machine. One that
    does not name its data root counts, because its folder is unknown.
    """
    base, found = Path(base).resolve(), []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            args = [a for a in (entry/'cmdline').read_bytes().decode(errors='replace').split('\0') if a]
        except OSError:
            continue
        command = _command(args)
        try:
            # `python -m tools...` runs in its checkout, and that is where it looks for a relative root.
            cwd = os.readlink(entry/'cwd') if command and '-m' in args else None
        except OSError:
            cwd = None
        if command and not _elsewhere(*command, base, cwd):
            found.append((int(entry.name), command[0]))
    return sorted(found)


def idle_claims(folder, jobs, *, remote):
    """Called under the runner/desk lock before any recovery, including a mode change.

    The remote runner names claims unit-job, the desk names them kind-job-unit.
    Inspect the claims directory independently of potentially torn attempt manifests.
    """
    jobs = set(jobs)
    claims = defaultdict(list)
    for path in folder.glob('*.lock'):
        if remote:
            job = path.stem.rpartition('-')[2]
        else:
            match = re.fullmatch(r'shard-verify-([0-9a-f]{64})(?:-.*)?', path.stem)
            if not match:
                continue
            job = match[1]
        if job in jobs:
            claims[job].append(path)
    # Hold one whole group at a time, even on a desk with thousands of closed jobs.
    for group in claims.values():
        with ExitStack() as held:
            for path in sorted(group):
                if path.is_symlink() or not path.is_file():
                    raise ValueError('invalid worker claim')
                handle = lock(path)
                if handle is None:
                    raise Paused('worker-held', 'a worker of an earlier run still holds this job')
                held.enter_context(handle)
