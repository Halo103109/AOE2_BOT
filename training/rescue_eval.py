"""Prespecified paired tactical tests of AB-Khan, AB-Saladin and AB-Control."""
import argparse
import json

import numpy as np

from tools.generals import CAPTAINS, assemble
from training.general_check import DEST, load
from training.raid_trials import interval
from training.rescue import ARMS, N, SEED, T, dispatch, run, sample
from training.series_check import save

SHORT = ('khan', 'saladin', 'control')
ARMS_BY_NAME = {f'{key}_{int(v)}': (profile, v)
                for key, profile in zip(SHORT, CAPTAINS) for v in (False, True)}
COMPARISONS = {'honor': ('saladin_1', 'saladin_0'), 'identity': ('saladin_1', 'khan_1'),
               'khan': ('khan_1', 'khan_0'), 'vs_control': ('saladin_1', 'control_1'),
               'raids_vs_control': ('khan_1', 'control_1')}
KEYS = ('aid', 'arrived', 'caught', 'gold_loss', 'wood_idle', 'died', 'personal', 'ally', 'team')


def stats(table):
    output = {k: round(float(arr.mean()), 6) for k, arr in table.items()}
    for key in ('aid', 'broken', 'arrived', 'caught', 'promised', 'transit'):
        output['n_'+key] = int(table[key].sum())
    for key in ('arrived', 'caught'):
        output[key+'_given_aid'] = (round(output['n_'+key]/output['n_aid'], 6)
                                    if output['n_aid'] else None)
    return output


def compare(cells, a, b):
    scores = {key: interval([c[a][key]-c[b][key] for c in cells]) for key in KEYS}
    acted = np.concatenate([c[a]['aid'] > c[b]['aid'] for c in cells])
    vowed = np.concatenate([c[a]['promised'] > 0 for c in cells])
    cost = np.concatenate([c[b]['personal']-c[a]['personal'] for c in cells])
    team = np.concatenate([c[a]['team']-c[b]['team'] for c in cells])
    sacrifice = acted & vowed & (cost > 1e-8)
    return dict(paired=scores, changed_to_aid=int(acted.sum()), sacrifices=int(sacrifice.sum()),
                average_cost=round(float(cost[sacrifice].mean()), 5) if sacrifice.any() else None,
                team_better_despite_cost=int((sacrifice & (team > 1e-8)).sum()),
                team_worse_and_cost=int((sacrifice & (team < -1e-8)).sum()))


def summary(cells):
    return dict(arms={arm: stats({key: np.concatenate([c[arm][key] for c in cells])
                                 for key in cells[0][arm]}) for arm in cells[0]},
                comparisons={label: compare(cells, *actors) for label, actors in COMPARISONS.items()})


def example(cell, best):
    normal, sworn = cell['saladin_0'], cell['saladin_1']
    delta = sworn['team']-normal['team']
    row = int(delta.argmax() if best else delta.argmin())
    return dict(index=row, delta=round(float(delta[row]), 6),
                results={k: {label: arr[row].item() for label, arr in cell[k].items()}
                         for k in ('saladin_1', 'saladin_0', 'khan_1')})


def evaluate(n=N):
    built = assemble()
    readers = {c.name: load(c) for c in CAPTAINS}
    layers, details = [], {}
    for i, layer in enumerate(ARMS):
        battle = sample(i, n)
        cell = {}
        for label, (profile, asked) in ARMS_BY_NAME.items():
            order = dispatch(readers[profile.name], battle, i, asked)
            cell[label] = run(battle, order)
        for key in cell['control_0']:
            np.testing.assert_array_equal(cell['control_0'][key], cell['control_1'][key])
        for name in ('khan', 'saladin'):
            np.testing.assert_array_equal(cell[name+'_1']['promised'], 1)
            np.testing.assert_array_equal(cell[name+'_0']['promised'], 0)
        layers.append(cell)
        details[layer] = dict(seed=SEED+i, best=example(cell, True), worst=example(cell, False),
                              **summary([cell]))
    overall = summary(layers)
    checks = dict(control_identical=True, commitments_verified=True, preset_size=n == N,
                  sacrifice_every_arm=all(d['comparisons']['honor']['sacrifices'] > 0
                                          for d in details.values()))
    for name in ('honor', 'identity'):
        checks[name] = overall['comparisons'][name]['paired']['aid']['ci95'][0] > 0
    return dict(n=n, duration=T, episodes=n*len(ARMS)*len(ARMS_BY_NAME), starts=n*len(ARMS),
                archive_sha256=built['play']['archive_sha256'], details=details, overall=overall,
                checks=checks, passed=all(checks.values()))


def trace(arm, index):
    if not 0 <= index < N:
        raise ValueError('unknown opening')
    layer = ARMS.index(arm)
    battle = sample(layer).take([index])
    result = dict(seed=SEED+layer, index=index, scene={k: a[0].tolist() for k, a in vars(battle).items()},
                  arms={})
    for label, (profile, asked) in ARMS_BY_NAME.items():
        order = dispatch(load(profile), battle, layer, asked)
        trace_rows = []
        data = run(battle, order, trace_rows)
        result['arms'][label] = dict(point=order.destination[0].tolist(), unit=order.unit,
                                     results={k: v[0].item() for k, v in data.items()}, history=trace_rows)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--trace', nargs=2, metavar=('knights|crossbows|pikes', 'INDEX'))
    arg = cli.parse_args()
    if arg.trace:
        assemble()
        print(json.dumps(trace(arg.trace[0], int(arg.trace[1])), indent=2))
    else:
        result = evaluate()
        DEST.mkdir(exist_ok=True, parents=True)
        save(DEST/'rescue.json', result)
        for name, row in result['overall']['arms'].items():
            print(name, *(row[k] for k in ('n_aid', 'n_arrived', 'n_caught', 'gold_loss', 'personal', 'team')))
        print(result['overall']['comparisons']['honor'])
        print(result['checks'])
