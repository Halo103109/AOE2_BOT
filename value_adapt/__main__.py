"""Independent CPU V research on accepted open prefixes. Only adapt performs updates."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import zlib

from training.loop.protocol import encode, fingerprint, require, sealed


def parser():
    root = argparse.ArgumentParser(prog='python -m value_adapt', description=__doc__, allow_abbrev=False)
    commands = root.add_subparsers(dest='command', required=True)
    adapt = commands.add_parser('adapt', allow_abbrev=False, help='resume warm, then cold')
    adapt.add_argument('head', choices=('value',))
    adapt.add_argument('--store', type=Path, required=True, help='dedicated private directory outside data roots')
    adapt.add_argument('--max-epochs', type=int, help='additional whole epochs across BOTH arms before exit 75')
    compare = commands.add_parser('compare', allow_abbrev=False, help='recheck a sealed continuity adapt.v2 report')
    compare.add_argument('--report', nargs=2, required=True, metavar=('FILE', 'SHA256'))
    for sub in (adapt, compare):
        sub.add_argument('--device', choices=('cpu',), required=True)
        for folder in ('old', 'new'):
            sub.add_argument('--'+folder, type=Path, required=True)
        for role in ('history', 'target', 'evaluate', 'calibrate'):
            sub.add_argument('--'+role, nargs=2, required=True, metavar=('FAMILIES', 'SHA256'))
        sub.add_argument('--checkpoint', nargs=2, required=True, metavar=('FILE', 'SHA256'))
    verify = commands.add_parser('verify', allow_abbrev=False, help='offline archive verification, no source data')
    verify.add_argument('archive', type=Path)
    verify.add_argument('sha256')
    verify.add_argument('--emit-report', action='store_true', help='write the verified adapt.v2 report to stdout')
    return root


def run(args):
    if args.command == 'verify':
        from .archive import verify
        return verify(args.archive, args.sha256, emit_report=args.emit_report)
    if args.command == 'compare':
        from continuity.__main__ import _read
        from .study import Study
        path, key = args.report
        require(fingerprint(key), 'adapt report sha256 required')
        report = _read(path, key)
        return Study(args).compare(report)
    from .run import run as adapt
    return adapt(args)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        from training.open_parallel import guard
        result = run(args)
        sys.stdout.buffer.write(encode(sealed(result))+b'\n')
        return 75 if result.get('status') == 'INCOMPLETE' else 0
    except (ValueError, KeyError, TypeError, IndexError, OSError, EOFError, ImportError,
            AttributeError, RuntimeError, MemoryError, OverflowError, zlib.error) as error:
        paused = isinstance(error, MemoryError) or ('guard' in locals() and (
            isinstance(error, guard.Paused) or guard.full(error)))
        print(json.dumps(dict(status='PAUSED' if paused else 'BLOCKED',
                              reason=f'{type(error).__name__}: {error}')), file=sys.stderr)
        return 75 if paused else 3


if __name__ == '__main__':
    if sys.platform == 'linux':
        from training.open_parallel import guard
        os.environ.update(dict.fromkeys(guard.THREADS, '1'))
    sys.exit(main())
