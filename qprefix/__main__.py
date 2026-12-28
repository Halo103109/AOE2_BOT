"""Explore Q on one externally accepted v2 rolling snapshot. Never collect, promote or deploy."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import zlib

from training.loop.protocol import digest, encode, fingerprint, require, sealed, unseal
from .plan import RESEARCH, proposal

if sys.platform == 'linux':
    from training.open_parallel import guard


def run(args):
    if args.command == 'plan':
        return proposal()
    require(sys.platform == 'linux', 'verified rolling reads require Linux')
    from rolling.store import Store
    from . import evidence, research

    with Store(args.store).open() as store:
        audit, parts, datasets = evidence.inspect(store, args.snapshot)
        if args.command == 'audit' or audit['reasons']:
            return audit
        require(fingerprint(args.audit) and args.audit == digest(audit), 'audit digest mismatch')
        if args.command == 'fit':
            out = research.train(store, audit, parts, datasets, max_epochs=args.max_epochs,
                                 checkpoint=args.checkpoint)
        else:
            require(fingerprint(args.report), 'externally retained report sha256 required')
            prior = unseal(json.load(sys.stdin), args.report)
            checked = research.result(audit, datasets, prior['fit'], prior['scores'], prior['previous_updates'])
            require(digest(checked) == args.report, 'dev report differs from legal scores')
            out = dict(schema='ab.qprefix.check.v1', status='SCORES_VERIFIED',
                       snapshot=args.snapshot, audit=args.audit, report=args.report,
                       dev=digest(checked['dev']), new_updates=0, **RESEARCH)
        for part in parts.values():
            part.inputs.check()
        store.room()
        return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m qprefix', description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('plan', help='public v2 review boundary and budget, no private reads')
    for name, purpose in [('audit', 'recheck train/dev, report holds without fitting'),
                          ('fit', 'one authorized CPU Q fit, emit a score receipt'),
                          ('verify', 'recompute dev metrics from a pinned receipt on stdin')]:
        cmd = sub.add_parser(name, help=purpose, allow_abbrev=False)
        cmd.add_argument('--store', type=Path, required=True, help='existing private rolling store')
        cmd.add_argument('--snapshot', required=True, help='accepted train+dev snapshot sha256')
        if name != 'audit':
            cmd.add_argument('--audit', required=True, help='independently retained audit sha256')
        if name == 'fit':
            cmd.add_argument('--max-epochs', type=int, help='pause after this many additional complete epochs')
            cmd.add_argument('--checkpoint', help='require a retained checkpoint sha256 in the current history')
        if name == 'verify':
            cmd.add_argument('--report', required=True, help='independently retained fit result sha256')
    args = parser.parse_args(argv)
    try:
        result = run(args)
        sys.stdout.buffer.write(encode(sealed(result))+b'\n')
        return {'BLOCKED': 3, 'INCOMPLETE': 75}.get(result['status'], 0)
    except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, RuntimeError, AttributeError,
            ImportError, OverflowError, MemoryError, zlib.error) as exc:
        paused = sys.platform == 'linux' and (isinstance(exc, (guard.Paused, MemoryError)) or guard.full(exc))
        print(json.dumps(dict(status='PAUSED' if paused else 'BLOCKED',
                              reason=f'{type(exc).__name__}: {exc}', **RESEARCH)), file=sys.stderr)
        return 75 if paused else 3


if __name__ == '__main__':
    if sys.platform == 'linux':
        os.environ.update(dict.fromkeys(guard.THREADS, '1'))
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.exit(main())
