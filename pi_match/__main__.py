"""One public family, two frozen opponents, mirrored. Independent diagnosis only.

plan prints the preregistration without reading any model or starting a simulator.
smoke uses a separate short opening and defaults to untrained fixtures.
Only run and replay can advance a 5400 s game. Dot coordinates each position.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zlib

from training.loop.protocol import digest, encode, require, sealed

from .contract import registration


def execute(args):
    registered = registration()
    if args.command == 'plan':
        return registered
    smoke = args.command == 'smoke'
    fixtures = smoke and args.result is None
    if fixtures:
        require(args.plan is None, 'supply both --result and --plan for accepted-model QA')
    else:
        require(digest(registered) == args.plan, 'unrecognized preregistration')
    plan = registration(smoke=True, fixtures=fixtures) if smoke else registered
    from .runtime import Diagnostic
    check = Diagnostic(plan, args.engine, args.profile, args.result)
    if smoke:
        with TemporaryDirectory(prefix='pi-match-smoke-') as out:
            root = check.prepare(out, create=True)
            for i in range(1, len(plan['jobs'])+1):
                check.one(root, i)
            return check.report(root)
    if args.command == 'check':
        return check.preview()
    root = check.prepare(args.out, create=args.command == 'run')
    if args.command == 'report':
        return check.report(root)
    return check.one(root, args.position, replay_only=args.command == 'replay')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m pi_match', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('plan', help='public schedule and acceptance pins only')
    for name, help_text in (
            ('smoke', '18 s public QA, use --result and --plan together for the accepted pair'),
            ('check', 'validate the accepted pair and frozen study without playing'),
            ('run', 'Dot only: play and prove one missing position, resume intact evidence'),
            ('replay', 'Dot only: physically reverify one archived parent, read-only'),
            ('report', 'reconcile all 12 parent receipts and compare matched traces, no simulation')):
        command = commands.add_parser(name, help=help_text)
        command.add_argument('--engine', required=True, type=Path, help='clean pinned AOE2_sim directory')
        command.add_argument('--profile', required=True, type=Path, help='explicit public siege-course-v4 profile')
        command.add_argument('--result', required=name != 'smoke',
                             help='original continuity adapt clone JSON or - for stdin')
        command.add_argument('--plan', required=name != 'smoke', metavar='SHA256')
        if name in ('run', 'replay', 'report'):
            command.add_argument('--out', required=True, type=Path, help='dedicated diagnostic directory')
        if name in ('run', 'replay'):
            command.add_argument('position', type=int, choices=range(1, 13))
    try:
        result = execute(parser.parse_args(argv))
        sys.stdout.buffer.write(encode(sealed(result))+b'\n')
        return 0
    except (ValueError, OSError, ImportError, KeyError, IndexError, TypeError, EOFError,
            RuntimeError, OverflowError, AttributeError, zlib.error) as exc:
        print(json.dumps(dict(status='BLOCKED', reason=f'{type(exc).__name__}: {exc}')), file=sys.stderr)
        return 3


if __name__ == '__main__':
    sys.exit(main())
