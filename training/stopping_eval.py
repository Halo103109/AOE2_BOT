"""Frozen, paired two-front evaluation of plan-once and stopping decisions."""
import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'

import numpy as np

from training.raid_eval import WAITS
from training.raid_pack import read
from training.raid_trials import actions, counterfactuals, extract, interval, summarize
from training.raid_world import CELLS, DURATION, World, draw
from training.series_check import save
from training.stopping import OUT, SEEDS, decide, features, forward, read_actors

N = 512
SPLITS = dict(standard=903100, pressure=904100)
BASES = ('now', 'ten', 'eighteen', 'rule', 'average')
ARMS = ('plan', 'stop')
LABELS = BASES+ARMS+('hindsight',)


def scenario(split, i, n=N, starts=SPLITS):
    seed = starts[split]+i
    scene = draw(n, seed, *CELLS[i])
    if split == 'pressure':
        rng = np.random.default_rng([seed, 449])
        scene.forces[:, 1] += 1
        scene.guard_eta[:, 1] = np.maximum(0, scene.guard_eta[:, 1]-4)
        scene.observed[:, 3] = (scene.guards[:, 1] > 0) & (scene.guard_eta[:, 1] == 0)
        scene.blocked += (rng.random(n) < .30)*6
        scene.feint = rng.random(n) < .35
    return scene


def outputs(models, obs):
    x = features(obs)
    a = np.stack([forward(m, 'plan', x[:, 0]) for m in models])
    b = np.stack([forward(m, 'stop', x).squeeze(-1) for m in models])
    return a, b


def choices(models, teachers, scene, obs):
    old = actions(teachers, scene)
    result = {k: old[k] for k in ('now', 'ten', 'rule', 'average')}
    result['eighteen'] = np.full(len(scene), 9)
    a, b = outputs(models, obs)
    armed = obs[..., 9] > 0
    result['plan'], result['stop'] = decide(a.mean(axis=0), b.mean(axis=0), armed)
    for seed, p, q in zip(SEEDS, a, b, strict=True):
        result[f'plan{seed}'], result[f'stop{seed}'] = decide(p, q, armed)
    return result


def play(split, i, models, teachers, n=N):
    scene = scenario(split, i, n)
    table, obs = counterfactuals(scene, observe=True)
    decision = choices(models, teachers, scene, obs)
    decision['hindsight'] = table['utility'].argmax(axis=1)
    values = {k: extract(table, v) for k, v in decision.items()}
    return dict(i=i, seed=SPLITS[split]+i, cell=CELLS[i], seen=scene.observed, values=values,
                payoff=table['utility'], feint=scene.feint)


def advantage(cells, a, b, key='utility'):
    return interval([c['values'][a][key]-c['values'][b][key] for c in cells])


def contrasts(cells):
    return {a: {b: advantage(cells, a, b) for b in LABELS if b != a} for a in ARMS}


def example(c, arm, key='rule'):
    vals = c['values']
    diff = vals[arm]['utility']-vals[key]['utility']
    i = int(diff.argmin())
    record = ('wait', 'arrived', 'mine_idle', 'lumber_idle', 'losses', 'enemy_losses', 'trained', 'utility')
    return dict(index=i, seed=c['seed'], cell=c['i'], delta=round(float(diff[i]), 6),
                visible=c['seen'][i].tolist(), feint=bool(c['feint'][i]),
                output={k: {name: vals[k][name][i].item() for name in record} for k in (arm, key)},
                payoff=c['payoff'][i].round(4).tolist())


def aggregate(cells):
    records = [c['values'] for c in cells]
    details = {a: summarize({k: np.concatenate([r[a][k] for r in records]) for k in records[0][a]})
               for a in LABELS}
    contrasts_seed = {a: {seed: advantage(cells, f'{a}{seed}', 'rule') for seed in SEEDS} for a in ARMS}
    timing = np.concatenate([r['stop']['wait']-r['plan']['wait'] for r in records])
    change = dict(earlier=int((timing < 0).sum()), later=int((timing > 0).sum()), same=int((timing == 0).sum()))
    return dict(details=details, vs=contrasts(cells), individual_vs_rule=contrasts_seed, stop_vs_plan=change,
                by_terrain={terrain: contrasts([c for c in cells if c['cell'][0] == terrain])
                            for terrain in sorted({c['cell'][0] for c in cells})},
                cells=[dict(i=c['i'], seed=c['seed'], layout=c['cell'], vs=contrasts([c]),
                            worst={a: example(c, a) for a in ARMS}) for c in cells])


def select(reports):
    standard, pressure = (reports[k] for k in SPLITS)
    checks = {}
    for arm in ARMS:
        checks[arm] = dict(
            baselines=all(standard['vs'][arm][k]['ci95'][0] > 0 for k in BASES),
            terrain=all(c[arm]['rule']['ci95'][0] >= -15 for c in standard['by_terrain'].values()),
            pressure=pressure['vs'][arm]['rule']['ci95'][0] >= -5)
    passed = {arm: all(row.values()) for arm, row in checks.items()}
    prefer_stop = all(r['vs']['stop']['plan']['ci95'][0] > 0 for r in reports.values())
    selected = 'rule'
    if passed['plan']:
        selected = 'plan'
    if passed['stop'] and (not passed['plan'] or prefer_stop):
        selected = 'stop'
    return dict(checks=checks, passed=passed, both_stop_over_plan=prefer_stop, selected=selected)


def evaluate(folder=OUT, n=N):
    models, teachers = read_actors(folder), read()
    reports = {}
    for split in SPLITS:
        batch = []
        for i, cell in enumerate(CELLS):
            c = play(split, i, models, teachers, n)
            batch.append(c)
            print(split, i, cell, *[advantage([c], a, 'rule')['delta'] for a in ARMS], flush=True)
        reports[split] = aggregate(batch)
    return dict(n=n, seconds=DURATION, seeds=SEEDS, total_pairs=n*len(CELLS)*len(SPLITS),
                outcomes=n*len(CELLS)*len(SPLITS)*len(WAITS), splits=reports,
                decision=select(reports) if n == N else None)


def trace(split, i, row, folder=OUT):
    if not 0 <= i < len(CELLS) or not 0 <= row < N:
        raise ValueError('invalid scene number')
    scene = scenario(split, i).take([row])
    table, obs = counterfactuals(scene, observe=True)
    models = read_actors(folder)
    actions_ = choices(models, read(), scene, obs)
    a, b = outputs(models, obs)
    result = {}
    for arm in ('rule', 'plan', 'stop'):
        ix = int(actions_[arm][0])
        wait = int(WAITS[ix])
        events = []
        world = World(scene, wait)
        end = world.simulate(verify=True, trace=events, record=True)
        for k in table:
            np.testing.assert_allclose(end[k][0], table[k][0, ix])
        np.testing.assert_array_equal(np.stack(world.records, axis=1)[:, :ix+1], obs[:, :ix+1])
        result[arm] = dict(wait=wait, events=events, outcome={k: v[0].item() for k, v in end.items()})
    last = int(actions_['stop'][0])
    return dict(split=split, cell=i, row=row, visible=scene.observed[0].tolist(),
                plan=a.mean(0)[0].tolist(), stop_until_exit=b.mean(0)[0, :min(9, last+1)].tolist(),
                payoff=table['utility'][0].tolist(), runs=result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=OUT)
    cli.add_argument('--trace', nargs=3, metavar=('SPLIT', 'CELL', 'ROW'))
    arg = cli.parse_args()
    if arg.trace:
        s, i, j = arg.trace
        print(json.dumps(trace(s, int(i), int(j), arg.out), indent=2))
    else:
        study = evaluate(arg.out)
        save(arg.out/'report.json', study)
        for s, summary in study['splits'].items():
            print(s, summary['vs'])
        print(study['decision'])
