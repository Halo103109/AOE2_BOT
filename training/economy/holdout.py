"""Matched holdout schedule for the frozen economic learner, never used for fitting."""
from __future__ import annotations
from collections import Counter
from statistics import fmean

from tools.net_eco_pairs import summarize
from tools.net_eco_gate import evaluate
from tools.net_eco_reward import score
from . import batch, labels, reinforce, trials

ARMS = ('A', 'B', 'C', 'C0', 'D', 'D2')
HORIZONS = {'20': '1200.0', '25': '1500.0'}
CONTRASTS = ('D-B', 'D-C', 'D-A', 'D2-B', 'D2-C', 'C-C0', 'C-B', 'C-A', 'B-A')


def roster(directory):
    models = dict(A=None, B=None)
    for arm in ARMS[2:]:
        index = 0 if arm.startswith('C') else reinforce.ROUNDS
        models[arm] = reinforce.model_at(directory, arm, index)
    return models


def schedule(models, group):
    if group == 'duel':
        seeds, teams = range(804000, 804128), (1, 2)
    elif group == 'team':
        seeds, teams = range(805000, 805032), (1, 1, 2, 2)
    else:
        raise ValueError('unknown evaluation group')
    return [trials.matchup(seed, slot, arm, models[arm], teams=teams)
            for seed in seeds for slot in range(1, len(teams)+1) for arm in ARMS]


def paired(rows):
    groups = {}
    for row in rows:
        key = row['seed'], row['slot']
        if row['arm'] in groups.setdefault(key, {}):
            raise ValueError('duplicate arm')
        groups[key][row['arm']] = row
    for group in groups.values():
        if set(group) != set(ARMS) or len({r['start'] for r in group.values()}) != 1:
            raise ValueError('missing arm or incorrect starting position')
    return groups


def measurements(rows, point):
    output = []
    for row in rows:
        base = row['checkpoints'][point]
        output.append(dict(arm=row['arm'], seed=row['seed'], slot=row['slot'],
                           metrics=dict(base, reward=score(base))))
    return output


def report(rows, *, group='duel'):
    if group not in ('duel', 'team'):
        raise ValueError('unknown evaluation group')
    groups = paired(rows)
    complete = {key for key, item in groups.items() if all(
        set(HORIZONS.values()) <= row['checkpoints'].keys() for row in item.values())}
    # A missing horizon removes that whole seed for interval estimation only.
    incomplete = {k[0] for k in groups if k not in complete}
    retained = [r for r in rows if r['seed'] not in incomplete]
    result = dict(n=len(rows), complete=len(complete), total=len(groups),
                  incomplete_seeds=sorted(incomplete), means={}, comparisons={},
                  outcomes={arm: dict(Counter(r['outcome']['status'] for r in rows
                                              if r['arm'] == arm)) for arm in ARMS})
    if len({r['seed'] for r in retained}) < 2:
        return result
    for minute, point in HORIZONS.items():
        measures = measurements(retained, point)
        means = result['means'][minute] = {}
        for arm in ARMS:
            values = [r['metrics'] for r in measures if r['arm'] == arm]
            means[arm] = {k: fmean(x[k] for x in values) for k in sorted(values[0])}
        for pair in CONTRASTS:
            a, b = pair.split('-')
            stats = summarize(measures, baseline=b, treatment=a)
            result['comparisons'].setdefault(pair, {})[minute] = stats
    if group == 'duel' and not incomplete:
        result['gate'] = evaluate(result['comparisons'])
    return result


def freeze(directory):
    models = roster(directory)
    manifest = dict(schema='ab.eco.holdout.v1',
                    rounds=reinforce.ROUNDS, models={k: batch.digest(v) for k, v in models.items()},
                    schedules={g: batch.digest(schedule(models, g)) for g in ('duel','team')})
    batch.save(directory/'holdout.json', manifest)
    return models


if __name__ == '__main__':
    p = batch.parser()
    p.add_argument('group', choices=('duel', 'team'))
    args = p.parse_args()
    models = freeze(args.out)
    jobs = schedule(models, args.group)
    name = 'test-'+args.group
    with batch.Pool(args.engine, args.profile, args.out, args.workers) as pool:
        pool.run(name, jobs)
    rows = labels.records(args.out/name, jobs)
    stats = report(rows, group=args.group)
    batch.save(args.out/name/'report.json', stats)
    print(name, stats['n'], stats['outcomes'], stats['incomplete_seeds'])
