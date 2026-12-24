"""Export replay-checked referee data (aoe2.referee.v1). Never trains, never feeds a player.

    python tools/referee_export.py verify PACKAGE [PACKAGE ...]
    python tools/referee_export.py export --engine ENGINE --request REQUEST.json --output NEW_DIRECTORY [--registry ROOT]
    python tools/referee_export.py accept --engine ENGINE --output NEW_DIRECTORY [--long]

export and accept replay real games on the pinned simulator. Run them on Dot. See docs/referee-export-v1.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.referee_data import package, replay  # noqa: E402

CODES = dict(EXPORTED=0, VERIFIED=0, PASSED=0, FAILED=1, MISMATCH=1, INVALID=2, REFUSED=3, BLOCKED=3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('verify')
    check.add_argument('packages', nargs='+', type=Path)
    for name in ('export', 'accept'):
        c = commands.add_parser(name)
        c.add_argument('--engine', required=True, type=Path, help='pristine checkout of the pinned AOE2_sim')
        c.add_argument('--output', required=True, type=Path, help='new directory, never replaced')
        c.add_argument('--timeout', type=int, default=7200, help='seconds for one worker process')
        if name == 'export':
            c.add_argument('--request', required=True, type=Path)
            c.add_argument('--registry', type=Path, help='study registry holding the receipt for sealed test games')
        else:
            c.add_argument('--long', action='store_true', help='add one public game of up to 30 game minutes')
    args = parser.parse_args(argv)
    try:
        if args.command == 'verify':
            report = dict(status='VERIFIED', packages=[package.verify(p) for p in args.packages])
            if len(args.packages) > 1:
                report['together'] = package.compatible(args.packages)
        elif args.command == 'export':
            report = replay.export(args.engine, json.loads(args.request.read_bytes()), args.output,
                                   base=args.request.resolve().parent, timeout=args.timeout,
                                   registry=args.registry)
        else:
            from training.referee_data import acceptance
            report = acceptance.run(args.engine, args.output, long=args.long, timeout=args.timeout)
    except replay.Refused as exc:
        report = dict(status=exc.status, reason=exc.reason)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report = dict(status='INVALID', reason=f'{type(exc).__name__}: {exc}'[:300])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return CODES[report['status']]


if __name__ == '__main__':
    raise SystemExit(main())
