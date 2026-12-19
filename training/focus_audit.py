"""Exploratory intervention on target selection, holding production policies fixed."""
import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[k] = '1'

import numpy as np

from training.campaign import Campaign, STEPS, TEST, PERIOD, NAMES
from training.matches import LAYOUTS, V2, award, effect, legacy
from training.production import actor, from_file, quantize
from training.production_eval import DATA


def intervention(policy, label, mode, seed, n):
    teams, seats = LAYOUTS[label]
    env = Campaign(n, seed, TEST, teams=teams)
    focus = np.resize(seats, n)*n + np.arange(n)
    rng = np.random.default_rng([seed, 83])
    hit = []
    if mode == 'ring':
        circle = np.where(env._hostile[:, :, None], env.priority, env.players).argmin(axis=1)
    for _ in range(STEPS):
        moves = legacy(env)
        moves[focus] = policy(env)[focus]
        orders = None
        if (env.turn+1) % PERIOD == 0:
            if mode == 'random':
                noise = rng.random((env.players, env.players, n))
                orders = np.where(env._hostile[:, :, None], noise, -1.).argmax(axis=1).ravel()
            elif mode == 'ring':
                orders = circle.ravel()
            elif mode != 'strongest':
                raise ValueError(mode)
        env.step(moves, orders)
        if env.turn % PERIOD == 0:
            contacts = env.contacts.reshape(env.players, n)
            hit.append((contacts == focus // n).sum(axis=0))
    counts = np.array(hit)
    stats = dict(first_attacks=counts[0].mean(), mean_attacks=counts.mean(),
                 multi_attack_rate=(counts >= 2).mean(), losses=env.losses[focus].sum(1).mean(),
                 **dict(zip(NAMES, env.trained[focus].mean(0))))
    return award(env, focus), {k: round(float(v), 4) for k, v in stats.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DATA/'target-audit.json')
    p.add_argument('--n', type=int, default=2048)
    args = p.parse_args()
    candidate = actor(quantize(from_file(DATA/'policy.json')))
    reports = {}
    for i, label in enumerate(('three_way', 'five_way', 'full')):
        seed = 955000+i
        reports[label] = {}
        for mode in ('strongest', 'random', 'ring'):
            old, oa = intervention(lambda env: legacy(env, V2), label, mode, seed, args.n)
            new, na = intervention(candidate, label, mode, seed, args.n)
            row = dict(n=args.n, seed=seed, v2=oa, v3=na,
                       old_share=round(float(old.mean()), 5), new_share=round(float(new.mean()), 5),
                       **effect(new-old))
            reports[label][mode] = row
            print(label, mode, row['delta_pp'], row['paired_ci95_pp'],
                  'attacks first/mean', oa['first_attacks'], na['first_attacks'],
                  oa['mean_attacks'], na['mean_attacks'], flush=True)
    args.out.write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
