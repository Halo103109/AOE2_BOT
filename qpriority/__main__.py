"""Plan and audit train-only Q forks. Only run with explicit authorization can execute a pair."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zlib

from training.loop.protocol import encode, require, sealed
from . import selection


def command(args):
    if args.mode == 'plan':
        return dict(selection.protocol(), status='PLAN_ONLY')
    require(sys.platform == 'linux', 'verified prefix reads require Linux')
    from . import batch, report, source

    limits = selection.budget(**{key: getattr(args, key) for key in selection.LIMITS})
    if args.mode == 'run':
        batch.constrain(limits)
    train = source.Train(args.home, args.families, args.accepted)
    plan = train.proposal(limits)
    if args.mode == 'select':
        return plan
    require(args.store is not None or args.checkpoint is None, 'checkpoint without store')
    if args.store is None:
        return report.analyze(train, plan, [])
    return batch.process(train, plan, args.store, args.checkpoint, authorize=getattr(args, 'authorize', None))


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m qpriority', description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest='mode', required=True)
    modes.add_parser('plan', help='public protocol only')
    for name in ('select', 'replay', 'run'):
        cmd = modes.add_parser(name, allow_abbrev=False)
        cmd.add_argument('--home', required=True, type=Path, help='v2 full target study')
        cmd.add_argument('--families', required=True, type=int)
        cmd.add_argument('--accepted', required=True, help='independent target acceptance sha256')
        for key in selection.LIMITS:
            cmd.add_argument('--'+key.replace('_', '-'), required=True, type=int)
        if name in ('run', 'replay'):
            cmd.add_argument('--store', type=Path, required=name == 'run', help='dedicated private output directory')
            cmd.add_argument('--checkpoint', required=name == 'run', help='retained receipt sha256 or new for first run')
        if name == 'run':
            cmd.add_argument('--authorize', required=True, help='approved select sha256 for one native pair')
    args = parser.parse_args(argv)
    try:
        body = command(args)
        sys.stdout.buffer.write(encode(sealed(body))+b'\n')
        return 3 if body['status'] == 'BLOCKED' else 0
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError, MemoryError,
            IndexError, AttributeError, EOFError, OverflowError, zlib.error) as exc:
        paused = isinstance(exc, MemoryError)
        if sys.platform == 'linux':
            from training.open_parallel import guard
            paused |= isinstance(exc, guard.Paused)
        print(json.dumps(dict(status='PAUSED' if paused else 'BLOCKED', reason=str(exc),
                              **selection.FLAGS)), file=sys.stderr)
        return 75 if paused else 3


if __name__ == '__main__':
    sys.exit(main())
