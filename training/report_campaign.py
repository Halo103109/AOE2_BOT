"""Compare campaign runs on the same held-out starts without retraining."""
import argparse
import json
from pathlib import Path

import numpy as np

from training.campaign import DATA, TEST
from training.train_campaign import OPPONENTS


def read(path):
    return json.loads((path / 'results.json').read_text())


def series(report, trace, actor):
    return [run['test'][trace][actor] for run in [report] + report['repeats']]


def rates(rows, opponent):
    counts = np.array([[row[opponent][key] for key in ('w', 'd', 'l')] for row in rows])
    return counts * 100 / counts.sum(axis=1, keepdims=True)


def report(path):
    full, bias = read(path), read(path / 'bias')
    for key in ('seed', 'updates', 'batch', 'pairs', 'train'):
        if full[key] != bias[key]:
            raise ValueError(f'unmatched {key}')
    if full['bias_only'] or not bias['bias_only'] or (
            [r['seed'] for r in full['repeats']] != [r['seed'] for r in bias['repeats']]):
        raise ValueError('unmatched runs')
    for trace in TEST:
        base = series(full, trace, 'v1')
        frozen = series(bias, trace, 'learned')
        learned = series(full, trace, 'learned')
        if base != series(bias, trace, 'v1'):
            raise ValueError('unmatched baseline')
        print(trace)
        print('opponent           v1 W%   bias W%    full W%   full D%   full L%')
        for opponent in OPPONENTS + ['all']:
            b, f, w = (rates(rows, opponent).mean(axis=0) for rows in [base, frozen, learned])
            print(f'{opponent:18} {b[0]:5.2f}    {f[0]:6.2f}    {w[0]:6.2f}    {w[1]:6.2f}    {w[2]:6.2f}')
        for name, rows in [('v1', base), ('bias', frozen)]:
            delta = rates(learned, 'all')[:, 0] - rates(rows, 'all')[:, 0]
            print(f'full minus {name} in pp: {delta.mean():+.2f}', delta.round(2))
        print('mean per game       v1      bias     full')
        for key in base[0]['averages']:
            values = [np.mean([row['averages'][key] for row in group]) for group in (base, frozen, learned)]
            print(f'{key:17}', ' '.join(f'{n:7.2f}' for n in values))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=DATA)
    report(parser.parse_args().folder)
