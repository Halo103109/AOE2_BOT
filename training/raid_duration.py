"""Paired evaluation for the raid-duration robustness experiment."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from training.raid_eval import (N, ROOT, SOURCE, WAITS, expected, load_models,
                                predict, rule, states, summarize)

SPLITS = (('standard', 915701, False), ('contact_in_choke', 915702, True))
NEW = ROOT / 'build/colab/raid-duration.zip'
OUT = ROOT / 'experiments/raid-duration'


def compare(x, fixed, mixed):
    rows = np.arange(len(x))
    # Each model observes the same state, with no access to the hidden horizon.
    actions = {label: np.stack([predict(w, x).argmax(axis=1) for w in models])
               for label, models in [('fixed', fixed), ('mixed', mixed)]}
    timing = rule(x)
    approx = expected(x, 64, mean_only=True).argmax(axis=1)
    table = {}
    for cap in (16, 24, 32, 64):
        u = expected(x, cap)
        base = u[rows, timing]
        stronger = u[rows, approx]
        old, new = (u[rows, actions[k]] for k in ('fixed', 'mixed'))
        gains = new - base
        per_seed = gains.mean(axis=1)
        delta = summarize(gains.mean(axis=0))
        contrast = summarize((new-old).mean(axis=0))
        table[str(cap)] = {
            'mean': {k: round(float(v.mean()), 7) for k, v in
                     dict(rule=base, mean_delay=stronger, fixed=old, mixed=new,
                          optimal=u.max(axis=1)).items()},
            'mixed_minus_rule': delta,
            'mixed_minus_fixed': contrast,
            'mixed_minus_mean_delay': summarize(new.mean(axis=0)-stronger),
            'mixed_minus_rule_per_seed': per_seed.round(7).tolist(),
            'pass_rule': bool(np.all(per_seed > 0) and delta['ci95'][0] > 0),
        }
    late = x[:, 0] - x[:, 1] - .85*(1+5*x[:, 2]+3*x[:, 3]) < -12
    return {'caps': table, 'already_late_n': int(late.sum()), 'mean_wait_if_already_late': {
        k: round(float(WAITS[a[:, late]].mean()), 3) for k, a in actions.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old', type=Path, default=SOURCE)
    p.add_argument('--new', type=Path, default=NEW)
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args()
    fixed, _, _ = load_models(args.old)
    mixed, runs, history = load_models(args.new, 'raid-v2')
    result = {'old_sha256': hashlib.sha256(args.old.read_bytes()).hexdigest(),
              'new_sha256': hashlib.sha256(args.new.read_bytes()).hexdigest(), 'runs': runs}
    passed = True
    for label, seed, shift in SPLITS:
        pair = compare(states(N, seed, shift), fixed, mixed)
        result[label] = dict(seed=seed, n=N, **pair)
        print(label, pair['already_late_n'], pair['mean_wait_if_already_late'])
        for cap, line in pair['caps'].items():
            print(cap, line['mean'], line['mixed_minus_rule'], line['mixed_minus_fixed'])
        for cap in ('16', '32'):
            passed = passed and pair['caps'][cap]['pass_rule']
        passed = passed and pair['caps']['32']['mixed_minus_fixed']['ci95'][0] > 0
    result['passed'] = passed
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    with (args.out / 'learning.csv').open('w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['seed', 'step', 'loss', 'validation_policy', 'validation_rule', 'best_step'])
        out.writerows(history)


if __name__ == '__main__':
    main()
