"""Linux CPU coordinator for the 12 registered pi parents. Only run can start a long game."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import zlib

from training.loop.protocol import digest, encode, require, sealed


def execute(args):
    require(sys.platform == 'linux', 'Linux required for process guards and directory locks')
    from training.open_parallel import guard
    os.environ.update(dict.fromkeys(guard.THREADS, '1'))
    from .runner import Budget, Limits, execute as dispatch
    from .store import PLAN, Store, exclusive, registration

    smoke = args.command == 'smoke'
    plan = registration(smoke)
    if not smoke:
        require(args.plan == PLAN == digest(plan), 'wrong preregistered plan')
    if args.command == 'bind':
        from pi_match.contract import FLAGS
        with exclusive(args.out, plan, [], create=False, bind=not args.check) as root:
            return dict(schema='ab.pi-parallel.primary.v1', **FLAGS, plan=PLAN,
                        output=digest(str(root)), checked_only=args.check)
    create = args.command != 'report'
    limits = Limits(args.workers, args.worker_gib, args.reserve_gib, args.disk_gib, args.job_minutes)
    inputs = [args.engine, args.profile]
    if not smoke and args.result != '-':
        inputs.append(args.result)
    with exclusive(args.out, plan, inputs, create=create) as root:
        budget = Budget(root, limits)
        budget.room(start=True)
        from pi_match.runtime import Diagnostic
        check = Diagnostic(plan, args.engine, args.profile, None if smoke else args.result)
        require(check.binding['device'] == 'cpu' and check.binding['threads'] == 1,
                'expected one-thread CPU workers')
        budget.room()
        store = Store(root, check, create=create)

        def progress(row):
            print(json.dumps(row, sort_keys=True), file=sys.stderr, flush=True)

        return dispatch(store, budget, progress, create=create)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m pi_parallel', description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='command', required=True)
    bind = commands.add_parser('bind', help='Dot only: pin one primary output, without a model or game',
                               allow_abbrev=False)
    bind.add_argument('--out', type=Path, required=True, help='unique absolute primary output directory')
    bind.add_argument('--plan', required=True, metavar='SHA256')
    bind.add_argument('--check', action='store_true', help='verify the shared binding without creating it')
    for name, help_text in (
            ('smoke', '18 s software-only QA with separate public opening and untrained fixtures'),
            ('run', 'Dot only: resume the 12 registered 5400 s parents and missing replays'),
            ('report', 'read-only audit of the 12 published parents, no simulation')):
        cmd = commands.add_parser(name, help=help_text, allow_abbrev=False)
        cmd.add_argument('--engine', type=Path, required=True)
        cmd.add_argument('--profile', type=Path, required=True)
        cmd.add_argument('--out', type=Path, required=True, help='dedicated local Linux output directory')
        if name != 'smoke':
            cmd.add_argument('--result', required=True, help='accepted adaptation JSON or - for stdin')
            cmd.add_argument('--plan', required=True, metavar='SHA256')
        cmd.add_argument('--workers', type=int, default=4, choices=range(1, 5))
        cmd.add_argument('--worker-gib', type=float, default=2.)
        cmd.add_argument('--reserve-gib', type=float, default=1.)
        cmd.add_argument('--disk-gib', type=float, default=5.)
        cmd.add_argument('--job-minutes', type=float, default=180., help='wall limit for play + replay')
    try:
        result = execute(parser.parse_args(argv))
        sys.stdout.buffer.write(encode(sealed(result))+b'\n')
        return 0
    except (ValueError, OSError, ImportError, KeyError, IndexError, TypeError, EOFError,
            RuntimeError, OverflowError, AttributeError, zlib.error) as exc:
        paused = getattr(exc, 'why', None)
        if isinstance(exc, OSError):
            import errno
            if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                paused = 'low-disk'
        print(json.dumps(dict(status='PAUSED' if paused else 'BLOCKED',
                              reason=paused or f'{type(exc).__name__}: {exc}')), file=sys.stderr)
        return 4 if paused else 3


if __name__ == '__main__':
    sys.exit(main())
