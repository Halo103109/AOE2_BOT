"""Offline snapshots and single-head research fits. No simulator, formal admission or promotion."""
from __future__ import annotations

import argparse
import json
from math import isfinite
import os
from pathlib import Path
import sys
import zlib

from training.open_parallel import guard
from training.loop.protocol import digest, encode, require, sealed
from . import fit, snapshot
from .store import Limits, Store


def run(args):
    require(all(isfinite(x) for x in (args.worker_gib, args.reserve_gib, args.disk_gib, args.job_minutes)),
            'invalid limits')
    limits = Limits(workers=1, worker_gib=args.worker_gib, reserve_gib=args.reserve_gib,
                    disk_gib=args.disk_gib, job_minutes=args.job_minutes)
    store = Store(args.store, limits=limits)
    with store.open(source=getattr(args, 'home', None)):
        if args.command == 'fit':
            return fit.run(store, args.snapshot, args.head, device=args.device, max_epochs=args.max_epochs)
        if args.command == 'snapshot':
            specs = {}
            for split in snapshot.ROLES:
                if getattr(args, split):
                    count, accepted = getattr(args, split)
                    specs[split] = [int(count), accepted]
            body = snapshot.create(store, args.home, specs)
        else:
            body, _ = snapshot.verify(store, args.snapshot)
        return dict(status='VERIFIED', snapshot=digest(body), formal_admission=False, study=body['study'],
                    selected=body['selected'], heads=body['heads'], coverage=body['coverage'])


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m rolling', description=__doc__)
    parser.add_argument('--store', type=Path, required=True, help='existing private directory outside data roots')
    parser.add_argument('--worker-gib', type=float, default=2.)
    parser.add_argument('--reserve-gib', type=float, default=1.)
    parser.add_argument('--disk-gib', type=float, default=5.)
    parser.add_argument('--job-minutes', type=float, default=180.)
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('snapshot', help='freeze independently accepted continuity prefixes')
    create.add_argument('home', type=Path)
    for split in snapshot.ROLES:
        create.add_argument('--'+split, nargs=2, metavar=('FAMILIES', 'ACCEPTANCE'), required=split != 'calibration')
    sub.add_parser('verify', help='audit one immutable snapshot offline').add_argument('snapshot')
    train = sub.add_parser('fit', help='Dot only, resume or evaluate one research head')
    train.add_argument('snapshot')
    train.add_argument('head', choices=snapshot.HEADS)
    train.add_argument('--device', required=True, choices=('cpu', 'cuda'))
    train.add_argument('--max-epochs', type=int, help='pause after this many additional complete epochs')
    args = parser.parse_args(argv)
    try:
        result = run(args)
        sys.stdout.buffer.write(encode(sealed(result))+b'\n')
        return 75 if result['status'] == 'INCOMPLETE' else 0
    except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, RuntimeError, AttributeError,
            ImportError, OverflowError, MemoryError, zlib.error) as exc:
        paused = isinstance(exc, (guard.Paused, MemoryError)) or guard.full(exc)
        print(json.dumps(dict(status='PAUSED' if paused else 'BLOCKED',
                              reason=f'{type(exc).__name__}: {exc}')), file=sys.stderr)
        return 75 if paused else 3


if __name__ == '__main__':
    os.environ.update(dict.fromkeys(guard.THREADS, '1'))
    sys.exit(main())
