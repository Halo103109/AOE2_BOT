"""Lightweight public source test. No Study, checkout admission, live step, fitting or reusable archive.

python -B -m tests.open_migration_clock OLD_SOURCE NEW_SOURCE
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tests.still_engine import still
from tools import loop_open_compare as pair, loop_open_migrate as move, loop_siege_course as course
from training.loop import archive, engines, games, pool, proof, splits, study
from training.loop.protocol import digest, require, save
from training.open_data import gate, migration, sheet as sheets
from training.referee_data import collection, schema


def metadata(entries, rules, book):
    """Invent only the frozen metadata of a legacy root. No games or real study files."""
    old, new = sheets.load(), sheets.load(migration.TARGET)
    cell, mode, plan = sheets.variants(old)[0]
    body = dict(plan=plan, openings=study.assignments(plan), profile=plan['profile'], engine=schema.V2.build,
                entries=entries, rules=rules, book=book, pool=digest('fixture'))
    frozen = collection.Frozen(body)
    with TemporaryDirectory() as folder:
        base = Path(folder).resolve()
        home = base/frozen.name
        archive.write(home/'protocol.json.gz', body)
        order = pair.pilot._order(body, pair.pilot._jobs(body))
        archive.write(home/'pilot/order.json.gz', dict(order, code=schema.V2.sources))
        for group in frozen.openings.values():
            for n in group:
                split = splits.partition(games.family(n), plan['salt'])
                archive.write(base/'openings'/f'{n}.json.gz', dict(
                    seed=n, split=split, test_owner=frozen.id if split == 'test' else None))
        # A different study has moved the actual legacy referee reservation beyond the static estimate.
        schedule = collection.plan_sealed(home, old['formal']['sealed_families'], after=2290000)
        seal = save(home/'open/sealed-schedule.json', schedule)
        archive.write(home/'open/registration.json.gz', dict(schema='ab.loop.open-registration.v1',
                      sheet=digest(old), study=frozen.id, sealed=seal, cell=cell, mode=mode))
        before = gate._stamp([base])
        prior = move.previous(base, new)
        require(prior['studies'][plan['name']]['sealed'] == seal and gate._stamp([base]) == before,
                'source metadata changed or schedule ignored')
        collision = migration.plans(new)[0]['first_seed']
        archive.write(base/'openings'/f'{collision}.json.gz', dict(seed=collision))
        try:
            move.previous(base, new)
        except ValueError as exc:
            require('reserved or sealed' in str(exc), str(exc))
        else:
            raise AssertionError('foreign opening accepted')


def clock(arm, engine, preset):
    """Exercise archive and proof directly, as synthetic data. Every command is refused by the stub."""
    p = pair.plan(arm, 'smoke')
    pair.pilot.reference.use_engine(engine)
    engines.running(p['engine'])
    from sim.rules import Rules
    rules = Rules.load().export()
    if arm == 'old':
        preset = course.book(course.load(sheets.FOLDER/'siege-course-v4.json'))
    require(dict(book=digest(preset), rules=digest(rules)) == p['profile'], 'different public preset')
    entries = pool.builtin()
    for name in ('base', p['teach']):
        entries[name]['controller'].update({k: p['settings'][k] for k in ('tactics', 'scope', 'reserve', 'siege')})
    if arm == 'old':
        metadata(entries, rules, preset)
    actors, job = pool.Pool(entries), sheets.jobs(p)[0]
    require(actors.engine == (schema.V3 if arm == 'old' else schema.V4).build, 'other code')
    options = dict(source='synthetic', rules=rules, book=preset, tasks=['value', 'clone', 'q'],
                   **{k: p['settings'][k] for k in ('period', 'economy_s', 'probes', 'alternatives')})
    start, _ = games.setup(actors, job, rules=rules, book=preset, source='synthetic', period=options['period'])
    with TemporaryDirectory() as folder, still(6, 'timeout', ()):
        row, = archive.collect(folder, actors, [job], **options)
        before, events = gate._stamp([folder]), []
        resumed, = archive.collect(folder, actors, [job], progress=events.append, **options)
        require(events[0]['cached'] and digest(row) == digest(resumed) and before == gate._stamp([folder]),
                'resumption changed the recording')
        approved = proof.prove(folder, actors, row, options=options, branches=True)
        require(approved['forks'] >= 2, 'missing forks')
        _, document = proof.evidence(folder, actors, row)
        facts = pair.trace(row, document)
        require(facts['outcome'][0][-1] == 'unresolved' and not facts.get('production_paid'), 'clock fixture changed')
        return dict(job=digest(job), initial=start.session.checksum, code=pool.build_id(), proof=approved,
                    preset=preset, channels=facts)


def main():
    if sys.argv[1] == 'worker':
        print(json.dumps(clock(sys.argv[2], sys.argv[3], json.load(sys.stdin))))
        return
    arms, book = {}, None
    for arm, path in zip(('old', 'new'), sys.argv[1:], strict=True):
        cmd = [sys.executable, '-B', '-m', 'tests.open_migration_clock', 'worker', arm, str(Path(path).resolve())]
        result = json.loads(subprocess.check_output(cmd, input=json.dumps(book), text=True))
        book = result.pop('preset')
        arms[arm] = result
    a, b = arms.values()
    require(a['job'] == b['job'] and a['initial'] == b['initial'] and a['proof']['match'] != b['proof']['match'],
            'different input or reused match identity')
    comparison = pair.compare(a['channels'], b['channels'])
    print(json.dumps(dict(fixture='clock-only', training_eligible=False, arms=arms, comparison=comparison), indent=2))
    require(all(c['first_difference'] is None for c in comparison.values()), 'different synthetic trace')


if __name__ == '__main__':
    main()
