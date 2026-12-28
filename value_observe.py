"""Opt-in Linux CPython 3.12+ pre-binding timings. Start only in place of a future V command.

python3 -B -m value_observe adapt value ... 3>>new-private-log-outside-the-store
"""
from collections import Counter
from contextlib import contextmanager
import json
import os
import stat
import sys
import time


class Unavailable(Exception):
    """The observer could not be installed, before the command was entered."""


def _targets():
    # No learner import. The normal command still decides when to load torch.
    from continuity import learning, source
    from training.loop import data, shards
    from value_adapt import run, study
    return {fn.__code__: name for name, fn in (
        ('study', study.Study.__init__), ('pretraining_json', study._read),
        ('prefix', source.Prefix.__init__), ('review', source.Prefix.review),
        ('parents', source.Prefix.game), ('support', learning.support),
        ('index', source.Stream.__init__), ('loads', source.Stream._load),
        ('validate', shards.DiskData.validate), ('compatible', data.compatible),
        ('verify_pretraining', learning._verify), ('vocabulary', shards.Rows.stream),
        ('optimizer_check', study.optimizer), ('transfer', learning.transplant),
        ('code', study.code), ('inputs', study.Study.check),
        # run.run enters its first arm loader only after saving AND reading back the binding.
        ('binding_verified', run._load),
    )}


@contextmanager
def observe(write):
    """Local events only. No function replacements, frame inspection, data reads or extra threads."""
    mon = sys.monitoring
    tool = next((n for n in (3, 4) if mon.get_tool(n) is None), None)
    if tool is None:
        raise Unavailable('no free monitoring tool for V progress')
    names, counts, started = _targets(), Counter(), {}
    start, finish = mon.events.PY_START, mon.events.PY_RETURN
    birth = last = time.monotonic()
    active = True

    def emit(phase, action, now, **extra):
        nonlocal last, active
        last = now
        row = dict(phase=phase, event=action, elapsed_s=round(now-birth, 3),
                   parents=counts['parents'], loads=counts['loads'], **extra)
        try:
            write((json.dumps(row, separators=(',', ':'))+'\n').encode('ascii'))
        except OSError:
            active = False  # Optional telemetry never changes a guard result or retries work.

    def stop():
        nonlocal active
        active = False
        while installed:
            mon.set_local_events(tool, installed.pop(), 0)

    def enter(code, offset):
        if code not in names:
            return
        key, now = names[code], time.monotonic()
        if key == 'binding_verified':
            if active:
                emit(key, 'reached', now)
            stop()
            return
        if not active:
            return
        counts[key] += 1
        started[key] = now
        emit(key, 'start', now, call=counts[key])

    def leave(code, offset, unused):
        if not active or code not in names:
            return
        key, now = names[code], time.monotonic()
        if key in ('parents', 'loads'):
            counts[key] += 1
            if now-last >= 60:
                emit(key, 'progress', now)
        elif key in started:
            emit(key, 'end', now, call=counts[key], duration_s=round(now-started.pop(key), 3))

    previous, installed = {}, []
    mon.use_tool_id(tool, 'V pre-binding progress')
    try:
        if mon.get_events(tool) or any(mon.get_local_events(tool, c) for c in names):
            raise Unavailable('monitoring tool has residual events')
        for event, callback in ((start, enter), (finish, leave)):
            previous[event] = mon.register_callback(tool, event, callback)
        for code, name in names.items():
            mask = start | finish
            if name in ('parents', 'loads'):
                mask = finish
            elif name == 'binding_verified':
                mask = start
            mon.set_local_events(tool, code, mask)
            installed.append(code)
        yield
    finally:
        stop()
        for event, callback in previous.items():
            mon.register_callback(tool, event, callback)
        mon.free_tool_id(tool)


def _writer(fd):
    import fcntl
    info = os.fstat(fd)
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    if (not stat.S_ISREG(info.st_mode) or info.st_size or info.st_nlink != 1
            or info.st_uid != os.geteuid() or info.st_mode & 0o077
            or not flags & os.O_APPEND or (flags & os.O_ACCMODE) == os.O_RDONLY
            or any(os.path.samestat(info, os.fstat(other)) for other in (1, 2))):
        raise ValueError('use a fresh private append log')
    return lambda record: os.write(fd, record)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args[:2] != ['adapt', 'value'] or sys.platform != 'linux' or not hasattr(sys, 'monitoring'):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        write = _writer(3)
    except (OSError, ValueError) as exc:
        print(f'Cannot use V progress fd 3 ({exc}). Nothing started.', file=sys.stderr)
        return 2
    from training.open_parallel import guard
    os.environ.update(dict.fromkeys(guard.THREADS, '1'))
    from value_adapt import __main__ as cli
    try:
        with observe(write):
            return cli.main(args)
    except Unavailable as exc:
        print(f'{exc}. Nothing started.', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
