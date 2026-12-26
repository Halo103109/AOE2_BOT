"""Export replay-checked referee data (aoe2.referee.v1 and v2). Never trains, never feeds a player.

    python tools/referee_export.py verify PACKAGE [PACKAGE ...]
    python tools/referee_export.py audit STUDY [--cache CACHE] [--fixture] [--output NEW_FILE]
    python tools/referee_export.py sealed-schedule STUDY --output NEW_FILE [--families N]
    python tools/referee_export.py collect STUDY --engine ENGINE --cache CACHE --output NEW_DIRECTORY
                                   [--sealed-schedule FILE] [--partial]
    python tools/referee_export.py confirm COLLECTION [--study STUDY]
    python tools/referee_export.py export --engine ENGINE --request REQUEST.json --output NEW_DIRECTORY
                                   [--registry ROOT | --cache CACHE]
    python tools/referee_export.py sealed-request STUDY --sealed-schedule FILE --recordings MAP.json
                                   --registry ROOT --output NEW_FILE
    python tools/referee_export.py quality STUDY [--collection COLLECTION] [--output NEW_FILE]
    python tools/referee_export.py accept --engine ENGINE --output NEW_DIRECTORY [--version v2] [--long]
    python tools/referee_export.py pilot --engine ENGINE --output NEW_DIRECTORY [--version v2]

v1 is AOE2_sim 85603a49, v2 and v3 are a4d23fc2 with distinct producers, v4 is 4f4f1133. A study belongs to the version of
the engine its plan names, a request says it itself. The versions share no cache, package or model.

STUDY is the folder with the frozen protocol.json.gz. It is only read. collect, export, accept and pilot
replay or play real games on the pinned simulator. Run them on Dot. The others only read files.
See docs/referee-export-v1.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.loop.protocol import encode, load, require, save  # noqa: E402
from training.referee_data import batches, collection, joint, package, registry, replay, schema  # noqa: E402

CODES = dict(EXPORTED=0, VERIFIED=0, PASSED=0, COMPLETE=0, WRITTEN=0, FAILED=1, MISMATCH=1, INVALID=2, REFUSED=3,
             BLOCKED=3, INCOMPLETE=3)


ADVICE = dict(
    repeated='The planned opponents or seats played one identical game. Plan another study whose controllers or '
             'window really differ, or name one known opponent in advance. No game of this plan may be dropped.',
    conflict='Different histories met in one final world or opening. Keep both recordings and inspect them. '
             'Neither may stand for the other.',
    invalid='The stored files do not show the planned game. The reason names what differs.',
    missing='Continue the reference stage of the study.', failed='Read the failure record, then continue the study.',
    refused='The strict replay refused the recording. It is tried again by the next collect.')


def _brief(ledger):
    """The ledger without its rows. Those of planned games that are not usable are listed."""
    bad = [r for r in ledger['rows'] if r['state'] in ADVICE]
    return dict({k: v for k, v in ledger.items() if k not in ('rows', 'sealed_schedule')},
                status='INCOMPLETE' if ledger['holds'] else 'COMPLETE',
                problems=[{k: r[k] for k in ('split', 'family', 'opponent', 'reverse', 'key', 'state', 'reason', 'twins')}
                          for r in bad],
                advice={s: ADVICE[s] for s in sorted({r['state'] for r in bad})})


def _progress(row):
    print(json.dumps(row, sort_keys=True), file=sys.stderr, flush=True)


def _new(path):
    require(not path.exists(), 'the output already exists')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def study_command(args):
    """Commands about one frozen study or its collection."""
    if args.command == 'audit':
        cache = args.cache and batches.Cache(args.cache, collection.Frozen.open(args.study).version)
        ledger = collection.audit(args.study, cache=cache, fixture=args.fixture)
        if args.output is not None:
            save(_new(args.output), ledger)     # every planned game, usable or not
        return _brief(ledger)
    if args.command == 'quality':
        report = joint.report(args.study, args.collection)
        if args.output is not None:
            save(_new(args.output), report)
        return report
    if args.command == 'confirm':
        return _brief(collection.confirm(args.study, args.recorded))
    if args.command == 'sealed-schedule':
        plan = collection.plan_sealed(args.study, args.families)
        sha256 = save(_new(args.output), plan)
        return dict(status='WRITTEN', sha256=sha256, **{k: plan[k] for k in ('role', 'families', 'controllers', 'games')})
    plan = args.sealed_schedule and load(args.sealed_schedule)
    if args.command == 'sealed-request':
        raw = collection.sealed_request(args.study, plan, json.loads(args.recordings.read_bytes()),
                                        registry.Registry(args.registry).id)
        _new(args.output).write_bytes(encode(raw)+b'\n')
        return dict(status='WRITTEN', games=len(raw['items']), families=len({i['family'] for i in raw['items']}))
    return collection.collect(args.study, args.output, engine=args.engine, cache=args.cache, fixture=args.fixture,
                              partial=args.partial, sealed_schedule=plan, timeout=args.timeout, **_batches(args))


def _batches(args):
    return dict(batch=args.batch, progress=_progress,
                max_cache_bytes=args.max_cache_mb and args.max_cache_mb*1024*1024)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('verify')
    check.add_argument('packages', nargs='+', type=Path)
    for name in ('audit', 'quality', 'confirm', 'sealed-schedule', 'sealed-request', 'collect'):
        c = commands.add_parser(name)
        c.add_argument('study', type=Path, help='collection folder' if name == 'confirm' else 'frozen study folder')
        if name in ('audit', 'collect'):
            c.add_argument('--cache', type=Path, required=name == 'collect', help='replayed games, kept between runs')
            c.add_argument('--fixture', action='store_true', help='a synthetic study, never formal data')
        if name in ('sealed-request', 'collect'):
            c.add_argument('--sealed-schedule', type=Path, required=name == 'sealed-request')
        if name == 'audit':
            c.add_argument('--output', type=Path, help='new file for the full diagnosis with one row per planned game')
        if name == 'quality':
            c.add_argument('--collection', type=Path, help='collected G package of this study, partial or complete')
            c.add_argument('--output', type=Path, help='new file for the whole report')
        if name == 'confirm':
            c.add_argument('--study', dest='recorded', type=Path,
                           help='recorded study folder or a complete copy, to read all its files again')
        if name in ('sealed-schedule', 'sealed-request'):
            c.add_argument('--output', required=True, type=Path, help='new file, never replaced')
        if name == 'sealed-schedule':
            c.add_argument('--families', type=int, default=40, help='sealed openings, at least the plan minimum')
        if name == 'sealed-request':
            c.add_argument('--registry', required=True, type=Path)
            c.add_argument('--recordings', required=True, type=Path,
                           help='{task: {recording, sha256, identity}} from the host that recorded the sealed games')
        if name == 'collect':
            c.add_argument('--partial', action='store_true', help='diagnose what exists, never qualifies')
    for name in ('export', 'accept', 'pilot', 'collect'):
        c = commands.choices[name] if name == 'collect' else commands.add_parser(name)
        c.add_argument('--engine', required=True, type=Path, help='pristine checkout of the pinned AOE2_sim')
        c.add_argument('--output', required=True, type=Path, help='new directory, never replaced')
        c.add_argument('--timeout', type=int, default=7200, help='seconds for one worker process')
        if name == 'export':
            c.add_argument('--request', required=True, type=Path)
            guard = c.add_mutually_exclusive_group()
            guard.add_argument('--registry', type=Path, help='study registry holding the receipt for sealed test games')
            guard.add_argument('--cache', type=Path, help='replay open games in batches and keep them here')
        if name in ('export', 'collect'):
            c.add_argument('--batch', type=int, default=batches.BATCH, help='games per worker process')
            c.add_argument('--max-cache-mb', type=int, help='stop before the next batch once the cache is this large')
        if name in ('accept', 'pilot'):
            c.add_argument('--version', choices=sorted(schema.PROFILES), default='v1',
                           help='registered profile, which fixes the engine')
        if name == 'accept':
            c.add_argument('--long', action='store_true', help='add one public game of up to 30 game minutes')
    args = parser.parse_args(argv)
    try:
        if args.command == 'verify':
            report = dict(status='VERIFIED', packages=[package.verify(p) for p in args.packages])
            if len(args.packages) > 1:
                report['together'] = package.compatible(args.packages)
        elif args.command == 'export':
            options = {} if args.cache is None else dict(cache=args.cache, **_batches(args))
            report = replay.export(args.engine, json.loads(args.request.read_bytes()), args.output,
                                   base=args.request.resolve().parent, timeout=args.timeout,
                                   registry=args.registry, **options)
        elif args.command == 'pilot':
            from training.referee_data import pilot
            report = pilot.run(args.engine, args.output, timeout=args.timeout, version=args.version)
        elif args.command in ('audit', 'quality', 'confirm', 'sealed-schedule', 'sealed-request', 'collect'):
            report = study_command(args)
        else:
            from training.referee_data import acceptance
            report = acceptance.run(args.engine, args.output, long=args.long, timeout=args.timeout,
                                    version=args.version)
    except replay.Refused as exc:
        report = dict(status=exc.status, reason=exc.reason)
    except (OSError, EOFError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        report = dict(status='INVALID', reason=f'{type(exc).__name__}: {exc}'[:300])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return CODES[report['status']]


if __name__ == '__main__':
    raise SystemExit(main())
