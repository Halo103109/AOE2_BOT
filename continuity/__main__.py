"""Independent continuity research. Outputs one sealed JSON document to stdout.

Only arm and recheck simulate. Only pretrain and adapt fit. All inputs read-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zlib

from training.loop.protocol import encode, fingerprint, require, sealed, unseal
from training.open_parallel import safeio

from . import bridge, learning
from .source import HEADS, ROLES, Prefix


def _accepted(home, role, spec):
    count, key = spec
    require(fingerprint(key), role+' acceptance sha256 required')
    part = Prefix(home, role, int(count))
    part.review(key)
    return part


def _read(path, expected=None):
    require(safeio.info(path).st_nlink == 1, 'linked input')
    return unseal(json.loads(safeio.read(path)), expected)


def run(args):
    if args.command == 'plan':
        return bridge.plan()
    if args.command == 'arm':
        return bridge.run_arm(args.arm, args.position, args.engine, args.profile, args.plan)
    if args.command == 'compare':
        def reports(folder):
            names = safeio.children(folder)
            require(set(names) == {f'{i+1}.json' for i in range(len(names))}, 'unexpected arm report files')
            for i in range(1, len(names)+1):
                yield _read(folder/f'{i}.json')
        return bridge.compare(reports(args.old), reports(args.new), args.plan)
    if args.command == 'review':
        return Prefix(args.home, args.role, args.families).review()
    history = _accepted(args.old, 'history', args.history)
    if args.command == 'recheck':
        return bridge.recheck(history, args.seed, args.engine, args.profile, args.plan)
    if args.command == 'pretrain':
        return learning.pretrain(history, args.head, device=args.device)
    require((args.head == 'value') == bool(args.calibrate), 'value alone requires --calibrate')
    path, expected = args.checkpoint
    require(fingerprint(expected), 'pretraining checkpoint sha256 required')
    return learning.adapt(history, _accepted(args.new, 'target', args.target),
                          _accepted(args.new, 'evaluate', args.evaluate),
                          _accepted(args.new, 'calibrate', args.calibrate) if args.calibrate else None,
                          args.head, _read(path, expected), device=args.device)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m continuity', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('plan', help='public diagnostic preregistration, no simulator')
    arm = sub.add_parser('arm', help='Dot only, simulate and replay one diagnostic job')
    arm.add_argument('arm', choices=bridge.ARMS)
    arm.add_argument('position', type=int)
    compare = sub.add_parser('compare', help='verify the two complete ordered sets of diagnostic reports')
    check = sub.add_parser('recheck', help='Dot only, shadow one approved historical train family')
    check.add_argument('--seed', type=int, required=True)
    for p in (arm, check, compare):
        p.add_argument('--plan', required=True, metavar='SHA256')
    for p in (arm, check):
        p.add_argument('--engine', type=Path, required=True)
        p.add_argument('--profile', type=Path, required=True)
    review = sub.add_parser('review', help='read one open prefix for independent acceptance')
    review.add_argument('home', type=Path)
    review.add_argument('role', choices=ROLES)
    review.add_argument('families', type=int)
    pre = sub.add_parser('pretrain', help='fit a history-only research checkpoint')
    adapt = sub.add_parser('adapt', help='fit and evaluate warm and cold target arms')
    for p in (pre, adapt):
        p.add_argument('head', choices=HEADS)
        p.add_argument('--device', choices=('cpu', 'cuda'),
                       help='fit device for pretraining and both target arms (default: frozen learner setting)')
    for p in (pre, adapt, check, compare):
        p.add_argument('--old', type=Path, required=True)
    for p in (compare, adapt):
        p.add_argument('--new', type=Path, required=True)
    for p in (pre, adapt, check):
        p.add_argument('--history', nargs=2, required=True, metavar=('FAMILIES', 'SHA256'))
    for name in ('target', 'evaluate', 'calibrate'):
        adapt.add_argument('--'+name, nargs=2, required=name != 'calibrate', metavar=('FAMILIES', 'SHA256'))
    adapt.add_argument('--checkpoint', nargs=2, required=True, metavar=('FILE', 'SHA256'))
    try:
        result = run(parser.parse_args(argv))
        sys.stdout.buffer.write(encode(sealed(result))+b'\n')
        return 3 if result.get('status') in ('BLOCKED', 'DIFFERENT') else 0
    except (ValueError, KeyError, TypeError, IndexError, OSError, EOFError, ImportError,
            AttributeError, RuntimeError, zlib.error) as error:
        print(json.dumps(dict(status='BLOCKED', reason=f'{type(error).__name__}: {error}')), file=sys.stderr)
        return 3


if __name__ == '__main__':
    sys.exit(main())
