"""Evaluate all crowd candidates with paired starts and exogenous target schedules."""
import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[k] = '1'

import numpy as np

from training.campaign import Campaign, EXP, PERIOD, STEPS, TEST
from training.crowd import SEEDS, SIZES, MODES, scheduled, vary_income
from training.matches import award, legacy
from training.production import actor, quantize, from_file
from training.production_eval import DATA, old, save, stratified, unpack

CROWD = EXP/'crowd-v1'
SOURCE = '71486e55e5100c634ede61c2d2abd5e6cc3ba506c7bd785caf9b1ac3a0f2f643'


def score(policy, p, mode, seed, n):
    rng = np.random.default_rng(seed)
    game = Campaign(n, rng.integers(2**31), TEST, teams=(None,)*p)
    vary_income(game, rng)
    focus = rng.integers(p, size=n)*n+np.arange(n)
    targets = scheduled(game, rng, mode)
    for t in range(STEPS):
        orders = legacy(game)
        orders[focus] = policy(game)[focus]
        target = None
        if mode != 'strongest' and (t+1) % PERIOD == 0:
            target = targets[t//PERIOD]
        game.step(orders, target)
    return award(game, focus)


def evaluate(folder, n):
    spec = json.loads((folder/'actors.json').read_text())
    if tuple(spec['seeds']) != SEEDS or spec['source'] != SOURCE:
        raise ValueError('unknown source or seed')
    replicas = np.array(spec['weights'])
    weights = from_file(folder/'policy.json')
    np.testing.assert_allclose(weights, replicas.mean(axis=0), atol=1e-14, rtol=0)
    candidate = actor(quantize(weights))
    v3 = actor(quantize(from_file(DATA/'policy.json')))
    report = dict(n=n, seeds=SEEDS, scenarios={})
    results = {}
    for p in SIZES:
        report['scenarios'][p] = {}
        for i, mode in enumerate(MODES):
            seed = 972000+100*p+i
            scores = np.stack([score(polic, p, mode, seed, n) for polic in
                               [old, v3, candidate]+[actor(quantize(w)) for w in replicas]])
            results[p, mode] = scores
            print(p, mode, 'v2 v3 candidate', scores[:3].mean(axis=1).round(4), flush=True)

    def aggregate(keys):
        cells = [results[k] for k in keys]
        averages = np.mean([x.mean(axis=1) for x in cells], axis=0)
        return dict(v2=round(float(averages[0]), 6), v3=round(float(averages[1]), 6),
                    crowd=round(float(averages[2]), 6),
                    vs_v2=stratified([x[2]-x[0] for x in cells]),
                    vs_v3=stratified([x[2]-x[1] for x in cells]),
                    seed_minus_v3_pp=((averages[3:]-averages[1])*100).round(4).tolist())

    for p in SIZES:
        for i, mode in enumerate(MODES):
            report['scenarios'][p][mode] = dict(seed=972000+100*p+i, **aggregate([(p, mode)]))
    report['by_mode'] = {mode: aggregate([(p, mode) for p in SIZES]) for mode in MODES}
    report['by_size'] = {p: aggregate([(p, mode) for mode in MODES]) for p in SIZES}
    summary = aggregate(results.keys())
    report['primary'] = summary
    report['passed'] = (n == 2048 and summary['vs_v3']['ci95_pp'][0] > 0
                        and summary['vs_v2']['ci95_pp'][0] >= -1
                        and all(x['vs_v2']['ci95_pp'][0] >= -2 for x in report['by_mode'].values()))
    print('All', summary, 'passed', report['passed'])
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--unpack', type=Path)
    p.add_argument('--out', type=Path, default=CROWD)
    args = p.parse_args()
    if args.unpack:
        unpack(args.unpack, args.out, seeds=SEEDS, fingerprint=SOURCE, version='crowd-ppo-v1')
    save(args.out/'report.json', evaluate(args.out, 2048))
