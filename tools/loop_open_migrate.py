"""Preflight or register open-study-v2. No games, evidence import or training.

python -B -m tools.loop_open_migrate preflight
python -B -m tools.loop_open_migrate preflight --old-root OLD --engine NEW_SIM --profile PROFILE
python -B -m tools.loop_open_migrate register --old-root OLD --engine NEW_SIM --profile PROFILE --data-root NEW

Reports go to stdout. Registration creates one new data root with an immutable provenance record.
Use tools.loop_open_study freeze with the committed v2 sheet afterwards, starting with diagnosis.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from tools import loop_open_study as tool, loop_open_transfer as transfer
from training.loop import archive, engines, pool
from training.loop.protocol import digest, load, require
from training.open_data import gate, migration, sheet as sheets
from training.referee_data import collection, schema


def previous(base, target):
    """Only registration metadata, reservation names, protocols and orders. Never inspect a game or lease."""
    old = sheets.load()
    occupied = {int(p.name.split('.')[0]) for p in (base/'openings').glob('*.json.gz')}
    found = {}
    for part in [*old['matrix']['cells'], old['formal']]:
        for path in sorted(base.glob(part['name']+'-*/protocol.json.gz')):
            home = path.parent
            require(home.resolve() == home and path.resolve() == path, 'redirected source study')
            frozen = collection.Frozen.open(home)
            name = part['name']
            require(name not in found and frozen.version in ('v2', 'v3'), 'duplicate or foreign source study')
            require(dict(rules=frozen.rules, book=frozen.book) == old['common']['profile']
                    and digest(frozen.body['rules']) == frozen.rules, 'other source profile')
            who, code = tool._producer(home)
            require(who and code == schema.PROFILES[frozen.version].sources, 'unknown source producer')
            tool.pilot.reference._reservations(SimpleNamespace(
                seeds=frozen.openings, config=frozen.plan, id=frozen.id), base)
            row = dict(study=frozen.id, version=frozen.version, code=code, order=digest(tool.pilot._frozen_order(home)))
            if part is old['formal']:
                record = archive.read(home/'open'/gate.REGISTRATION)
                schedule = load(home/'open'/tool.SEALED, record['sealed'])
                require(record['schema'] == ('ab.loop.open-registration.v1' if frozen.version == 'v2'
                                              else tool.REGISTRATION)
                        and record['sheet'] == migration.SOURCE_ID and record['study'] == frozen.id
                        and frozen.plan == sheets.formal(old, record['cell'], record['mode']),
                        'foreign source registration')
                collection.check_sealed_schedule(schedule, frozen)
                require(len(schedule['seeds']) == part['sealed_families'], 'wrong sealed family count')
                occupied.update(schedule['seeds'])
                row.update(registration=digest(record), sealed=record['sealed'])
            else:
                require(frozen.plan == sheets.cell(old, name), 'foreign source cell')
            found[name] = row
    require(found, 'no frozen open-study-v1 in the source root')
    require(occupied.isdisjoint(migration.seeds(migration.allocation(target))),
            'an opening is reserved or sealed in the source root')
    return dict(studies=found, occupied=len(occupied), reservations=digest(sorted(occupied)))


def destination(old, new, engine, profile):
    """Refuse aliases, descendants and existing roots before writing a single byte."""
    new = Path(new).absolute()
    require(not os.path.lexists(new) and new.parent.is_dir() and new.resolve() == new,
            'need a new directory under an existing plain parent')
    require(all(not new.is_relative_to(Path(p).resolve()) for p in (old, engine, profile)),
            'destination inside a source directory')
    return new


def prepare(old, engine, profile):
    report = migration.preflight()
    target = sheets.load(migration.TARGET)
    base = tool._base(old)
    report['previous'] = previous(base.resolve(), target)
    report['producer'] = dict(revision=transfer.commit(), sources=transfer.sources())
    engines.checkout(engine, schema.PIN_V4)
    tool.pilot.reference.use_engine(engine)
    studies = {}
    for plan in migration.candidates(target):
        study = tool.pilot.reference.build(plan, profile)
        require(pool.build_id() == schema.V4.sources and collection.Frozen(study.frozen).version == 'v4',
                'unregistered producer')
        studies[digest(plan)] = study.id
        migration.check_record(dict(report, status='registered', studies=studies), plan, study.id, study.engine)
    require(len(set(studies.values())) == len(migration.candidates(target)), 'duplicate study')
    require(report['producer'] == dict(revision=transfer.commit(), sources=transfer.sources()),
            'producer changed during preflight')
    require(report['previous'] == previous(base.resolve(), target), 'source metadata changed during preflight')
    return dict(report, status='checked', studies=studies)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest='stage', required=True)
    for cmd in ('preflight', 'register'):
        sub = subs.add_parser(cmd)
        for name in ('old-root', 'engine', 'profile'):
            sub.add_argument('--'+name, type=Path, required=cmd == 'register')
        if cmd == 'register':
            sub.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args(argv)
    inputs = args.old_root, args.engine, args.profile
    if not any(inputs):
        report = migration.preflight()
    else:
        require(all(inputs), 'supply --old-root, --engine and --profile together')
        old = tool.data_root(args.old_root)
        if args.stage == 'register':
            new = destination(old, tool.data_root(args.data_root), args.engine, args.profile)
        report = prepare(old, args.engine, args.profile)
        if args.stage == 'register':
            new.mkdir()    # one winner, never resume by repeating registration
            report['status'] = 'registered'
            archive.write(tool._base(new)/migration.MARKER, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
