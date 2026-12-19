"""Paired transfer of the five fixed-duration-mix models into a timed two-front world."""
import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[k] = '1'

import numpy as np

from training.lines import EXP
from training.raid_eval import SEEDS, WAITS, predict, rule
from training.raid_pack import read
from training.raid_world import CELLS, DURATION, World, draw
from training.series_check import save

FOLDER = EXP/'field-raid-v1'
TRIALS = 384
KEYS = ('utility', 'mine_idle', 'lumber_idle', 'losses', 'enemy_losses', 'own_damage', 'enemy_damage',
        'trained', 'gold_hold', 'idle_lanes', 'gold', 'own_income', 'enemy_income', 'villagers')


def actions(models, scene):
    score = np.stack([predict(w, scene.observed) for w in models])
    n = len(scene)
    choices = dict(now=np.zeros(n, dtype=int), ten=np.full(n, 5),
                   rule=rule(scene.observed), average=score.mean(axis=0).argmax(axis=1))
    choices.update({str(k): a.argmax(axis=1) for k, a in zip(SEEDS, score)})
    return choices


def counterfactuals(scene, observe=False, **options):
    """For each start, use all ten waits with the very same hidden shocks."""
    n, m = len(scene), len(WAITS)
    world = World(scene.take(np.repeat(np.arange(n), m)), np.tile(WAITS, n), **options)
    result = world.simulate(record=observe, capture=slice(m-1, None, m))
    world.audit()
    table = {k: v.reshape(n, m) for k, v in result.items()}
    obs = np.stack(world.records, axis=1) if observe else None
    return table, obs


def extract(table, choices):
    """The decision may not use future outcomes. The hindsight bound is labelled separately."""
    rows = np.arange(len(table['utility']))
    record = {k: v[rows, choices] for k, v in table.items()}
    record['wait'] = WAITS[choices]
    return record


def summarize(a):
    data = {k: round(float(a[k].mean()), 4) for k in (*KEYS, 'wait')}
    present = a['arrived'] >= 0
    data.update(failed_to_arrive=int((~present).sum()),
                arrival_if_alive=round(float(a['arrived'][present].mean()), 4) if present.any() else None,
                wait_counts=np.bincount(a['wait']//2, minlength=10).tolist())
    return data


def interval(samples):
    mean = np.mean([x.mean() for x in samples])
    se = np.sqrt(sum(x.var(ddof=1)/len(x) for x in samples))/len(samples)
    return dict(delta=round(float(mean), 5),
                ci95=np.round([mean-1.96*se, mean+1.96*se], 5).tolist())


def group(cells, candidate='average'):
    records = [x['values'] for x in cells]
    labels = list(records[0])
    result = {key: summarize({k: np.concatenate([r[key][k] for r in records]) for k in records[0][key]})
              for key in labels}
    paired = {key: interval([r[candidate]['utility']-r[key]['utility'] for r in records])
              for key in labels if key != candidate}
    separate = {str(seed): interval([r[str(seed)]['utility']-r['rule']['utility'] for r in records])
                for seed in SEEDS}
    return dict(details=result, contrasts=paired, seed_vs_rule=separate)


def sample(models, cell, seed, n=TRIALS, **options):
    scene = draw(n, seed, *cell)
    choices = actions(models, scene)
    table, _ = counterfactuals(scene, **options)
    choices['hindsight'] = table['utility'].argmax(axis=1)
    records = {k: extract(table, chosen) for k, chosen in choices.items()}
    delta = records['average']['utility']-records['rule']['utility']
    i = int(delta.argmin())
    return dict(values=records, terrain=cell[0], reserve=cell[1], road=cell[2], seed=seed,
                worst=dict(index=i, delta=round(float(delta[i]), 6),
                           seen=scene.observed[i].tolist(), choices={k: int(WAITS[v[i]]) for k, v in choices.items()},
                           payoffs=table['utility'][i].round(4).tolist()))


def evaluate(n=TRIALS):
    models = read()
    cells = []
    details = []
    for i, cell in enumerate(CELLS):
        record = sample(models, cell, 887100+i, n)
        cells.append(record)
        result = group([record])
        cut = {k: v for k, v in record.items() if k != 'values'}
        details.append(dict(**cut, **result))
        print(cell, 'avg minus rule / now', result['contrasts']['rule']['delta'],
              result['contrasts']['now']['delta'], flush=True)
    totals = group(cells)
    terrain = {k: group([c for c in cells if c['terrain'] == k]) for k in ('open', 'choke', 'poor')}
    passed = (n == TRIALS and all(totals['contrasts'][k]['ci95'][0] > 0 for k in ('now', 'rule'))
              and all(v['contrasts']['rule']['ci95'][0] >= -20 for v in terrain.values()))
    return dict(n=n, duration=DURATION, seeds=SEEDS, total_pairs=n*len(CELLS),
                outcomes=n*len(CELLS)*len(WAITS), cells=details, primary=totals,
                by_terrain=terrain, passed=passed)


def trace(cell_index, index, wait):
    if not 0 <= cell_index < len(CELLS) or not 0 <= index < TRIALS or wait not in WAITS:
        raise ValueError('invalid scene or wait')
    scene = draw(TRIALS, 887100+cell_index, *CELLS[cell_index]).take([index])
    trace = []
    result = World(scene, wait).simulate(verify=True, trace=trace)
    return dict(visible=scene.observed[0].tolist(), events=trace, result={k: v[0].item() for k, v in result.items()})


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--out', type=Path, default=FOLDER)
    arg.add_argument('--trace', nargs=3, type=int, metavar=('CELL', 'GAME', 'WAIT'))
    opt = arg.parse_args()
    if opt.trace:
        print(json.dumps(trace(*opt.trace), indent=2))
    else:
        study = evaluate()
        opt.out.mkdir(exist_ok=True, parents=True)
        save(opt.out/'report.json', study)
        print(study['primary']['contrasts'], 'passed', study['passed'])
