"""Paired public engine qualification for Dot/Linux. This command plays games.

Run both simulators serially, in distinct processes and new pilot roots. The only shared
inputs are the producer, explicit public profile and workload. Nothing can be fitted.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import zip_longest
import json
from pathlib import Path
import sys

from tools import loop_open_transfer as transfer, loop_reference_pilot as pilot
from training.loop import archive, engines, games, pool
from training.loop.experiment import Experiment
from training.loop.protocol import digest, recorded, require, save, unseal
from training.open_data import migration, proofs, sheet as sheets
from training.referee_data import schema

ROOT = Path(__file__).resolve().parents[1]
PINS = dict(old=schema.PIN_V2, new=schema.PIN_V4)
CELLS = ('3000-early', '3000-late', '5400-early', '5400-late', '3000-parents', '5400-parents')
OBSERVATIONS = dict(
    frames='Session log digest per recorded step. A step can span multiple physical ticks. '
           'Matching frames do not establish equality at every tick.',
    production_paid='Recorded charges for training units and researching technologies only. '
                    'Other economic events are outside this comparison.',
    forks='Probe, first decision window and terminal evidence. Intermediate ticks are unobserved.')


def plan(arm, workload):
    """Same seed, actors, configuration and mirrors. Reserve a third, diagnostic-only cohort."""
    sheet = sheets.load(migration.TARGET)
    cell = CELLS[0] if workload == 'smoke' else workload.replace('-parents', '-early')
    p = sheets.cell(sheet, 'open-matrix-v2-'+cell)
    p.update(engine=PINS[arm], first_seed=2391000, salt='ab-open-194-qa', name='open-qa-194-'+workload)
    if workload == 'smoke':
        p['settings'].update(economy_s=6, probes=[0])
        p['cases'][0]['game']['limit_s'] = 6
    elif workload.endswith('-parents'):
        p['settings']['probes'] = [p['cases'][0]['game']['limit_s']]
    require(sheets.claim(p) is None, 'QA plan is a formal study')
    return p


def freeze(arm, workload, engine, profile, output, count):
    """Worker process. Check the checkout before import, then build via the normal Study path."""
    engines.checkout(engine, PINS[arm])
    pilot.reference.use_engine(engine)
    p = plan(arm, workload)
    study = pilot.reference.build(p, profile)
    require(pool.build_id() == (schema.V3 if arm == 'old' else schema.V4).sources, 'unexpected producer')
    run = Experiment(study, output/'training/rl-loop')
    initial = []
    for job in study.reference_jobs('train')[:count]:
        start, _ = games.setup(study.pool(), job, period=p['settings']['period'], rules=study.rules, book=study.book)
        initial.append(dict(job=digest(job), seed=job['seed'], actors=job['actors'], reverse=job['reverse'],
                            state=start.session.checksum, specification=digest(start.spec)))
    with (output/'plan.json').open('x') as f:
        json.dump(p, f)
    return dict(pilot.freeze(run), initial=initial)


def _freeze_cli():
    arm, workload, engine, profile, folder, count = sys.argv[1:]
    print(json.dumps(freeze(arm, workload, Path(engine), Path(profile), Path(folder), int(count))))


def trace(summary, evidence):
    """Separate observed facts from study-dependent decision, match and branch IDs."""
    body = unseal(evidence['snapshot'])
    require(summary['evidence'] == digest(evidence) and body['branch'] == summary['match']
            and body['engine'] == summary['engine'] and body['session'] == summary['hash'],
            'foreign evidence')
    channels = defaultdict(list, production_paid=[], forks=[])
    tick = 0
    for frame in body['tape']:
        channels['frames'].append([tick, frame['ticks'], frame['frame']])
        tick += frame['ticks']
    for row in evidence['execution']:
        for field in ('issued', 'receipts'):
            channels[field].append([row['tick'], row['seat'], digest(row[field])])
    for row in evidence['decisions']:
        channels['menus'].append([row['tick'], row['seat'], [i for i, ok in enumerate(row['mask']) if ok],
                                  row['action']])
    for job in evidence['jobs']:
        if job['paid'] is not None:
            channels['production_paid'].append([job['paid'], job['owner'], job['actor'], job['verb'],
                                                 job['item'], job['cost']])
    for probe in evidence['probes']:
        channels['probes'].append([probe.get('tick', tick), probe['status'], probe.get('choices', [])])
    for group in evidence['branches']:
        for row in group:
            channels['forks'].append([row['tick'], row['seat'], row['action'], row['order_digest'],
                                      row['execution'], row['stop'], row['target'], row['final']])
    result = recorded(summary, summary['job']['seat'])
    channels['outcome'].append([tick, summary['status'], summary['winners'], summary['ending'], result])
    return dict(channels)


def compare(first, second):
    """First difference per channel, including a missing tail. A fork is located by its probe."""
    result = {}
    for name in sorted(first.keys() | second.keys()):
        a, b = first.get(name, []), second.get(name, [])
        diff = next((dict(index=i, old=x, new=y) for i, (x, y) in enumerate(zip_longest(a, b))
                     if digest(x) != digest(y)), None)
        result[name] = dict(counts=[len(a), len(b)], hashes=[digest(a), digest(b)], first_difference=diff)
    return result


def inspect(home, job, study_id, initial):
    frozen = archive.read(home/'protocol.json.gz', study_id)
    order = pilot._frozen_order(home)
    summary, failed = pilot._state(home, frozen, job)
    require(summary and not failed and proofs.producer(frozen, order) == 'current', 'missing or failed parent')
    evidence = pilot._evidence(home, summary)
    require(initial['job'] == digest(job) and summary['source'] == 'sim'
            and digest(unseal(evidence['snapshot'])['specification']) == initial['specification'],
            'recorded input differs from the initial comparison')
    archive.read(home/'reference/train/games'/summary['artifact']/'recording.json.gz', summary['recording'])
    why = proofs.problem(home, frozen, order, job, summary, proofs.FORKS, lambda: evidence)
    require(why is None, f'unproved game: {why}')
    return trace(summary, evidence)


def measure(arm, engine, profile, output, count, workers):
    from training.open_parallel import bench
    stages = {}
    for stage in ('collect', 'replay', 'history'):
        command = [sys.executable, '-B', str(ROOT/'tools/loop_open_parallel.py'),
                   'collect' if stage == 'collect' else 'replay', '--data-root', str(output),
                   '--engine', str(engine), '--profile', str(profile), '--plan', str(output/'plan.json'),
                   '--workers', str(workers), '--split', 'train', '--upto', str(count),
                   '--worker-gib', '2', '--reserve-gib', '1', '--disk-gib', '5', '--job-minutes', '180']
        if stage != 'collect':
            command.append('--branches')
        found, used = bench._call(command, ROOT, output/(stage+'.log'))
        facts = found['parallel']
        save(output/(stage+'.json'), dict(used, parallel=facts))
        expected = 0 if stage == 'history' else count
        require(not any(facts[k] for k in ('lost', 'waiting', 'outside', 'unverified', 'reused', 'stopped'))
                and facts['jobs_started'] == facts['jobs_completed'] == expected
                and sorted(facts['published']) == list(range(1, expected+1)),
                f'{arm} {stage} incomplete or resumed')
        stages[stage] = dict(used, survey=facts['phases']['survey'], workers=facts['observed_workers'],
                             degraded=facts['degraded'], peak_workers=facts['peak'])
    return stages


def verdict(pairs, arms, workload, workers):
    if any(c['first_difference'] is not None for p in pairs for c in p['channels'].values()):
        return 'DIFFERENT'
    if not workload.endswith('-parents') and not all(all(p['channels']['forks']['counts']) for p in pairs):
        return 'NO_FORK'
    for arm in arms.values():
        for stage, metrics in arm['times'].items():
            if metrics['degraded'] or (stage != 'history' and metrics['workers'] != workers):
                return 'RESOURCE_MISMATCH'
    return 'MATCHED'


def run(args):
    from training.open_parallel import bench, guard
    count, workers, output = args.games, args.workers, args.output.resolve()
    require(1 <= workers <= count <= 4 and workers < guard.cpu_slots(), 'need a spare CPU and 1..4 games')
    require(guard.memory() >= (2*workers+1)*guard.GIB, 'insufficient available memory')
    paths = dict(old=args.old_engine.resolve(), new=args.new_engine.resolve())
    profile = args.profile.resolve()
    require(not any(output.is_relative_to(p) for p in (*paths.values(), profile))
            and not any((p/'training/rl-loop').exists() for p in output.parents), 'need isolated output')
    commit = transfer.commit()
    migration.preflight()
    output.mkdir()
    arms = {}
    for arm, engine in paths.items():
        folder = output/arm
        folder.mkdir()
        command = [sys.executable, '-B', '-c',
                   'from tools.loop_open_compare import _freeze_cli; _freeze_cli()',
                   arm, args.workload, str(engine), str(profile), str(folder), str(count)]
        arms[arm], _ = bench._call(command, ROOT, folder/'freeze.log')
    old, new = arms['old'], arms['new']
    save(output/'initial.json', arms)
    require(old['study'] != new['study'] and old['initial'] == new['initial']
            and old['profile'] == new['profile'], 'different initial conditions, inspect initial.json')
    for arm in (('new', 'old') if args.new_first else ('old', 'new')):
        arms[arm]['times'] = measure(arm, paths[arm], profile, output/arm, count, workers)
    require(transfer.commit() == commit, 'producer changed')
    pairs = []
    for i, job in enumerate(sheets.jobs(plan('old', args.workload))[:count]):
        a, b = [inspect(Path(row['home']), job, row['study'], row['initial'][i]) for row in (old, new)]
        pairs.append(dict(job=digest(job), outcomes=[a['outcome'], b['outcome']], channels=compare(a, b)))
    status = verdict(pairs, arms, args.workload, workers)
    report = dict(schema='ab.loop.open-comparison.v1', producer=commit, arms=arms, pairs=pairs, status=status,
                  workers=workers, cpu_slots=guard.cpu_slots(), new_first=args.new_first, workload=args.workload,
                  observations=OBSERVATIONS, training_eligible=False)
    save(output/'comparison.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('old-engine', 'new-engine', 'profile', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--workload', choices=('smoke', *CELLS), required=True)
    parser.add_argument('--games', type=int, default=1)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--new-first', action='store_true')
    report = run(parser.parse_args())
    print(json.dumps(report, sort_keys=True))
    return 0 if report['status'] == 'MATCHED' else 1


if __name__ == '__main__':
    sys.exit(main())
