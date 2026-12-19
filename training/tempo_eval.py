"""Measure the controlled effect of a second military order opportunity. CPU research only."""
import argparse
import os
if __name__ == '__main__':
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'

import numpy as np

from training.campaign import EXP
from training.lines import GROUPS
from training.lines_stress import OPPONENTS
from training.production_eval import stratified
from training.sentry import DEFENSE, play as original
from training.series_check import save
from training.tempo import ARMS, MEASURES, MIDDLE, assert_parity, play
from training.waves import WAVES
from training.waves_eval import difference

PROTOCOL = '15028e64613eeaf3691cc14800d64304f8fcea38'
FILE = EXP/'sentry-v1/tempo.json'
EFFECTS = dict(normal=('defense', 'normal'), accelerated=('both', 'rivals'),
               unrestricted=('anytime', 'normal'), opponent_change=('rivals', 'normal'))


def sample(spec, scenario, opponents):
    results = []
    for rival in opponents:
        values = {arm: play(arm, **spec, opponent=rival, scenario=scenario) for arm in ARMS}
        control = original(**spec, opponent=rival, scenario=scenario, memory=15)
        for a, b in [('gap', 'gap'), ('points', 'points'), ('exposed', 'exposed'),
                     ('lost', 'losses'), ('total', 'orders')]:
            np.testing.assert_equal(values['normal'][:, MEASURES.index(a)], control[:, DEFENSE.index(b)])
        results.append(values)
    return {key: np.mean([d[key] for d in results], axis=0) for key in ARMS}


def report(cells):
    if not cells or not all(len(x['normal']) == len(cells[0]['normal']) for x in cells):
        raise ValueError('expected equal strata')
    means = {arm: {name: round(float(x), 6) for name, x in zip(MEASURES,
                  np.concatenate([v[arm] for v in cells]).mean(axis=0), strict=True)} for arm in ARMS}
    effects = {}
    for name, (after, before) in EFFECTS.items():
        delta = [v[after]-v[before] for v in cells]
        effects[name] = {k: difference([d[:, i] for d in delta]) for i, k in enumerate(MEASURES)}
        effects[name]['points_pp'] = stratified([d[:, MEASURES.index('points')] for d in delta])
    return dict(starts=sum(len(c['normal']) for c in cells), means=means, effects=effects)


def decision(modes):
    def test(condition):
        return all(condition(name) for name in ('normal', 'accelerated'))

    base = modes['together']['effects']
    improve = test(lambda k: base[k]['gap']['delta'] >= 10 and base[k]['gap']['ci95'][0] > 0)
    safe = test(lambda k: min(modes[m]['effects'][k]['gap']['delta'] for m in WAVES[1:]) >= -10)
    points = test(lambda k: base[k]['points_pp']['delta_pp'] >= 5 and base[k]['points_pp']['ci95_pp'][0] > 0)
    return dict(gap=improve, regression_limit=safe, points=points, further_study=improve and safe,
                major_bottleneck=improve and safe and points)


def run(pilot=False):
    parity = assert_parity()
    n, root, rivals = (32, 1840500, ('counter',)) if pilot else (512, 1847000, OPPONENTS)
    cells, long, details = [], [], []
    for i, group in enumerate(GROUPS[:1] if pilot else GROUPS):
        for j, mode in enumerate(WAVES):
            spec = dict(group=group, mode=mode, seed=root+10*i+j, n=n, defender=(i*len(WAVES)+j) % 3)
            short = sample(spec, 'short', rivals)
            cells.append(short)
            if mode == 'together':
                long.append(sample(spec, 'sustained', rivals))
            detail = report([short])
            details.append(dict(spec=spec, means=detail['means'],
                                differences={k: v['gap'] for k, v in detail['effects'].items()}))
            print(group, mode, *(detail['effects'][key]['gap']['delta']
                                 for key in ('normal', 'accelerated')), flush=True)
    modes = {k: report(cells[j::len(WAVES)]) for j, k in enumerate(WAVES)}
    result = dict(protocol=PROTOCOL, mid_second=MIDDLE, parity=parity, overall=report(cells),
                  modes=modes, sustained=report(long), cells=details,
                  decision=None if pilot else decision(modes))
    if not pilot:
        save(FILE, result)
    print(result['decision'])
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pilot', action='store_true')
    run(cli.parse_args().pilot)
