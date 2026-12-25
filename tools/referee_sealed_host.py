"""Record the referee's own sealed games on the trusted host, only under an approved permit.

    python tools/referee_sealed_host.py preview STUDY --sealed-schedule FILE
    python tools/referee_sealed_host.py create-root NEW_FOLDER
    python tools/referee_sealed_host.py approve STUDY --sealed-schedule FILE --registry ROOT --root HOST
                                        --collection COLLECTION --out RESULTS [--plan PLAN] --approval TEXT [--confirm PERMIT]
    python tools/referee_sealed_host.py record STUDY --sealed-schedule FILE --registry ROOT --root HOST
                                        --collection COLLECTION --out RESULTS [--plan PLAN] --engine ENGINE
                                        --limit GAMES --max-minutes N [--retry-failed]
    python tools/referee_sealed_host.py status STUDY --sealed-schedule FILE --registry ROOT --root HOST
    python tools/referee_sealed_host.py mapping STUDY --sealed-schedule FILE --registry ROOT --root HOST --output NEW_FILE
    python tools/referee_sealed_host.py qa --engine ENGINE --output NEW_FOLDER [--version v3]

record and qa play real games on the pinned simulator. Run them on Dot. record needs the written approval of a
person for this very schedule and selection. A preregistered study must also still be registered, proved and
admitted, for approve and for every record. preview, status and mapping only read files. No command prints a
result. See docs/referee-sealed-host.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.loop.protocol import encode, load, require  # noqa: E402
from training.loop.sim_evidence import Refused  # noqa: E402
from training.referee_data import registry as studies, schema, sealed_host  # noqa: E402

CODES = dict(PREVIEW=0, CREATED=0, APPROVED=0, COMPLETE=0, WRITTEN=0, PASSED=0, FAILED=1, MISMATCH=1, INVALID=2,
             APPROVAL_NEEDED=3, INCOMPLETE=3, BLOCKED=3)


def _progress(row):
    print(json.dumps(row, sort_keys=True), file=sys.stderr, flush=True)


def _model_study(args, sources=None):
    """The real model study with its published comparison. There is no way to describe one by hand."""
    from training.referee_value import study
    return study.Study(args.collection/'package', study.load_plan(args.plan or study.DEFAULT), args.out,
                       registry=args.registry, collection=args.collection, sources=sources)


def run(args):
    if args.command == 'create-root':
        host = sealed_host.create_root(args.folder)
        return dict(status='CREATED', host=host.id, root=str(host.root))
    if args.command == 'qa':
        from training.referee_data.sealed_host import qa
        return qa.run(args.engine, args.output, version=args.version, timeout=args.timeout, progress=_progress)
    plan = load(args.sealed_schedule)
    if args.command == 'preview':
        return sealed_host.preview(args.study, plan)
    places = dict(registry=args.registry, root=args.root)
    if args.command == 'status':
        return sealed_host.status(args.study, plan, **places)
    if args.command == 'mapping':
        given = sealed_host.mapping(args.study, plan, **places)
        with args.output.open('xb') as f:
            f.write(encode(given)+b'\n')
        return dict(status='WRITTEN', games=len(given), output=str(args.output))
    if args.command == 'approve':
        # All recorded files of the open study are read again, as for the final authorization.
        return sealed_host.approve(args.study, plan, run=_model_study(args, args.study), approval=args.approval,
                                   confirm=args.confirm, **places)
    return sealed_host.record(
        args.study, plan, run=_model_study(args), engine=args.engine, limit=args.limit, max_seconds=args.max_minutes*60,
        timeout=args.timeout, min_free=args.min_free_mb*sealed_host.MB, retry=args.retry_failed, progress=_progress,
        max_bytes=args.max_root_mb and args.max_root_mb*sealed_host.MB, **places)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('create-root').add_argument('folder', type=Path, help='new folder, never adopted')
    for name in ('preview', 'approve', 'record', 'status', 'mapping'):
        c = commands.add_parser(name)
        c.add_argument('study', type=Path, help='frozen study folder, only read')
        c.add_argument('--sealed-schedule', required=True, type=Path)
        if name != 'preview':
            c.add_argument('--registry', required=True, type=Path, help='the one persistent study registry')
            c.add_argument('--root', required=True, type=Path, help='persistent host root of create-root')
        if name in ('approve', 'record'):
            c.add_argument('--collection', required=True, type=Path, help='complete open collection with its package')
            c.add_argument('--out', required=True, type=Path, help='result folder with the published comparison')
            c.add_argument('--plan', type=Path, help='model plan of that comparison')
        if name == 'mapping':
            c.add_argument('--output', required=True, type=Path, help='new file, never replaced')
    c = commands.choices['approve']
    c.add_argument('--approval', required=True, help='where the decision of the approving person is written down')
    c.add_argument('--confirm', help='digest of the shown permit. Without it nothing is written')
    c = commands.choices['record']
    c.add_argument('--limit', required=True, type=int, help='most games to play in this run')
    c.add_argument('--max-minutes', required=True, type=int, help='a game starts only if its whole timeout still fits')
    c.add_argument('--min-free-mb', type=int, default=4096, help='free disk space needed before each game')
    c.add_argument('--max-root-mb', type=int, help='start no game once the recordings are this large')
    c.add_argument('--retry-failed', action='store_true', help='try failed tasks again. Their records stay')
    q = commands.add_parser('qa')
    q.add_argument('--output', required=True, type=Path, help='new folder, never replaced')
    q.add_argument('--version', choices=sorted(schema.PROFILES), default='v1')
    for c in (commands.choices['record'], q):
        c.add_argument('--engine', required=True, type=Path, help='pristine checkout of the pinned AOE2_sim')
        c.add_argument('--timeout', type=int, default=7200, help='seconds for one worker process')
    args = parser.parse_args(argv)
    try:
        report = run(args)
        require(report['status'] in CODES, 'unknown status')
    except Refused as exc:
        # A worker's traceback stays out of the terminal, except for the public rehearsal.
        report = dict(status=exc.status, reason=exc.reason if args.command == 'qa' else exc.reason.split('\n')[0][:300])
    except studies.Older as exc:
        report = dict(status='BLOCKED', reason=str(exc))
    except (OSError, EOFError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        report = dict(status='INVALID', reason=f'{type(exc).__name__}: {exc}'[:300])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return CODES[report['status']]


if __name__ == '__main__':
    raise SystemExit(main())
