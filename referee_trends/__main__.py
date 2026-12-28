"""Offline G diagnostics, explicit open-only measurement and an isolated experiment."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import zlib

from training.loop.protocol import fingerprint, require

from . import ROLES, plan


def _review(args, accepted, retained):
    require(sys.platform == 'linux', 'audit needs the Linux continuity reader')
    from .audit import review
    return review(args.study, accepted, cache=args.cache, retained=retained)


def run(args):
    if args.mode == 'plan':
        return plan()
    if args.mode == 'synthetic':
        from .synthetic import compare
        return compare()
    if args.mode == 'verify':
        from .checkpoints import verify
        return verify(args.out, args.seal, device=args.device)
    accepted = {s: getattr(args, s) for s in ROLES if getattr(args, s) is not None}
    require(all(map(fingerprint, accepted.values())) and len(set(accepted.values())) == len(accepted),
            'distinct, independently accepted SHA-256 values required')
    if args.mode == 'measure':
        from .measure import coordinate
        return coordinate(args, accepted)
    if args.mode == 'audit':
        return _review(args, accepted, None)
    from .trial import run as experiment
    retained = []
    report = _review(args, accepted, retained)
    return experiment(args, report, retained)


def main(argv=None):
    parser = ArgumentParser(prog=f'python -m {__package__}', description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest='mode', required=True)
    stages.add_parser('plan', help='scope and minimum shortfalls, no evidence read')
    stages.add_parser('synthetic', help='public controlled CPU forward passes and probability checks')
    for name, description in [('audit', 'read accepted open-study-v2 prefixes on Linux'),
                              ('measure', 'review missing open parents, optionally measure them on Dot'),
                              ('prepare', 'check all three open prefixes and pre-existing V4 measurements'),
                              ('fit', 'run the fixed research experiment on reviewed evidence only')]:
        p = stages.add_parser(name, help=description, allow_abbrev=False)
        p.add_argument('study', type=Path, help='registered open-reference-v2 study directory')
        for split, role in ROLES.items():
            p.add_argument('--'+split, required=name == 'measure' or split != 'calibration', metavar='SHA256',
                           help='previously accepted continuity '+role+' prefix (first eight families)')
        if name == 'measure':
            p.add_argument('--cache', type=Path, required=True, help='dedicated private V4 cache outside inputs')
            action = p.add_mutually_exclusive_group()
            action.add_argument('--benchmark', action='store_true', help='measure only the original first missing parent')
            action.add_argument('--fill', action='store_true', help='measure only checked remaining missing parents')
            p.add_argument('--engine', type=Path, help='pinned simulator checkout, only for explicit measurement')
            p.add_argument('--workers', type=int, choices=range(1, 5), default=1)
            p.add_argument('--timeout', type=int, default=7200, help='per parent, seconds')
        else:
            p.add_argument('--cache', type=Path, help='existing V4 measurement cache, read only')
        if name == 'fit':
            p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu',
                           help='fit and evaluate on this device (default cpu, no fallback)')
            p.add_argument('--out', type=Path, required=True, help='new experiment directory outside inputs')
            p.add_argument('--evidence', metavar='SHA256', help='independently retained prepare digest, required to fit')
            p.add_argument('--resume', action='store_true', help='verify and continue this exact run')
            p.add_argument('--expect-tip', metavar='SHA256', help='pin the last externally retained pause digest')
            p.add_argument('--limit-checkpoints', type=int, help='pause after this many new checkpoints')
    p = stages.add_parser('verify', help='verify a sealed experiment without reading games', allow_abbrev=False)
    p.add_argument('out', type=Path)
    p.add_argument('--seal', required=True, metavar='SHA256', help='retained report digest from fit')
    p.add_argument('--device', choices=('cpu', 'cuda'),
                   help='also restore weights and AdamW state on this device, without fitting')
    args = parser.parse_args(argv)
    try:
        report = run(args)
    except (ValueError, OSError, KeyError, TypeError, IndexError, EOFError, zlib.error, ImportError,
            RuntimeError, OverflowError) as exc:
        report = dict(status='BLOCKED', reason=str(exc)[:300])
    result = dict(schema='aoe2.referee.trends.v1', mode=args.mode, formal_admission=False,
                  training_eligible=False, real_fit=False, parents_replayed=0)
    if args.mode in ('prepare', 'fit', 'verify'):
        result['research_only'] = True
    result.update(report)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 3 if result['status'] == 'BLOCKED' else 0


if __name__ == '__main__':
    raise SystemExit(main())
