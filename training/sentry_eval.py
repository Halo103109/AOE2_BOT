"""Paired short-alarm study with a three-way false-positive guard. See docs/sentry-protocol.md."""
import argparse
import os
if __name__ == '__main__':
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'

import numpy as np

from training.campaign import EXP
from training.lines import GROUPS
from training.lines_stress import OPPONENTS
from training.production_eval import stratified
from training.sentry import DEFENSE, FREE, play
from training.series_check import save
from training.waves import WAVES
from training.waves_eval import THREATS, difference

OUT = EXP/'sentry-v1'
PROTOCOL = '3b5591b4124a2ec78d45cfc0b593256bbbd36586'
DEF_CASES = ('short', 'sparse', 'noisy', 'sustained')
FFA_CASES = (*DEF_CASES, 'noise_only')
SEEDS = 1635000, 1636000
PILOTS = 1632100, 1632200
METHODS = {0: 'instant', 15: 'latch', 30: 'long'}


def paired(scenario, **spec):
    """Use the same configuration per start, then average rivals inside each independent pair."""
    arms = (0, 15, 30) if scenario == 'short' else (0, 15)
    by_rival = {}
    for opponent in OPPONENTS:
        by_rival[opponent] = {METHODS[m]: play(**spec, opponent=opponent, scenario=scenario, memory=m)
                              for m in arms}
    mean = {METHODS[m]: np.mean([r[METHODS[m]] for r in by_rival.values()], axis=0) for m in arms}
    return mean, by_rival


def describe(x, fields):
    mean = dict(zip(fields, x.mean(0)))
    if mean['detected'] > mean['contacts'] or mean['extra'] > mean['used']:
        raise ValueError('inconsistent counts')
    row = {k: round(float(v), 6) for k, v in mean.items()}
    row['coverage'] = round(float(mean['detected']/mean['contacts']), 6) if mean['contacts'] else None
    return row


def table(cells, fields):
    def effects(method):
        paired_diff = [c[method]-c['instant'] for c in cells]
        result = {k: difference([d[:, j] for d in paired_diff]) for j, k in enumerate(fields)}
        result['points_pp'] = stratified([d[:, fields.index('points')] for d in paired_diff])
        return result

    names = list(cells[0])
    return dict(means={k: describe(np.concatenate([c[k] for c in cells]), fields) for k in names},
                delta={k: effects(k) for k in names if k != 'instant'})


def defense(scenario, base, n, pilot):
    cells, details = [], []
    per_rival = {k: [] for k in OPPONENTS}
    for i, group in enumerate(GROUPS[:1] if pilot else GROUPS):
        for j, mode in enumerate(WAVES):
            seed = base+10*i+j
            defender = (i*len(WAVES)+j) % 3
            mean, rivals = paired(scenario, seed=seed, n=n, group=group, mode=mode, defender=defender)
            for enemy in OPPONENTS:
                per_rival[enemy].append(rivals[enemy])
            cells.append(mean)
            details.append(dict(group=group, mode=mode, seed=seed, defender=defender,
                                gap=difference([mean['latch'][:, 0]-mean['instant'][:, 0]]),
                                results={k: describe(v, DEFENSE) for k, v in mean.items()}))
    groups = {g: table(cells[i*len(WAVES):(i+1)*len(WAVES)], DEFENSE)
              for i, g in enumerate(GROUPS[:1] if pilot else GROUPS)}
    by_mode = {m: table(cells[j::len(WAVES)], DEFENSE) for j, m in enumerate(WAVES)}
    overall = table(cells, DEFENSE)
    print(scenario, 'defense', overall['delta']['latch']['gap'], flush=True)
    return dict(starts=len(cells)*n, overall=overall, modes=by_mode, groups=groups, cells=details,
                by_rival={k: table(v, DEFENSE) for k, v in per_rival.items()})


def free_for_all(scenario, seed, n):
    results = {}
    for selection in THREATS:
        mean, rivals = paired(scenario, seed=seed, n=n, selection=selection)
        results[selection] = table([mean], FREE)
        results[selection]['rivals'] = {
            rival: {k: float(x[:, FREE.index('points')].mean()) for k, x in methods.items()}
            for rival, methods in rivals.items()}
        print(scenario, selection, results[selection]['delta']['latch']['points_pp'], flush=True)
    return dict(seed=seed, starts=n, results=results)


def gates(defend, free):
    primary = defend['short']
    effect = primary['overall']['delta']['latch']
    floor = {scenario: min(item['delta']['latch']['points_pp']['ci95_pp'][0]
                           for item in free[scenario]['results'].values())
             for scenario in ('short', 'noisy', 'noise_only')}
    criteria = dict(improvement=effect['gap']['delta'] >= 10,
                    positive=effect['gap']['ci95'][0] > 0,
                    all_modes=all(v['delta']['latch']['gap']['delta'] >= 0
                                  for v in primary['modes'].values()),
                    exposure=effect['exposed']['delta'] <= .01,
                    sparse=defend['sparse']['overall']['delta']['latch']['gap']['delta'] >= 0,
                    noisy=defend['noisy']['overall']['delta']['latch']['gap']['delta'] >= 0,
                    ffa=all(v >= -2 for v in floor.values()))
    return dict(tests=criteria, ffa_min_lower_pp=floor, passed=all(criteria.values()))


def run(pilot=False):
    first, second = PILOTS if pilot else SEEDS
    size, n = (32, 32) if pilot else (512, 4096)
    defend = {case: defense(case, first, size, pilot) for case in DEF_CASES}
    free = {case: free_for_all(case, second, n) for case in FFA_CASES}
    result = dict(protocol=PROTOCOL, pilot=pilot, per_cell=size, ffa_n=n, defense=defend, ffa=free,
                  decision=gates(defend, free) if not pilot else None)
    print('gates', result['decision'], flush=True)
    if not pilot:
        OUT.mkdir(exist_ok=True)
        save(OUT/'results.json', result)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pilot', action='store_true', help='check isolated small seeds without writing results')
    run(cli.parse_args().pilot)
