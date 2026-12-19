"""Predeclared matched relief experiments for four enemy compositions."""
import hashlib

import numpy as np

from tools.escort import VARIANTS
from tools.generals import SALADIN
from tools.relay import render
from training.campaign import EXP
from training.escort import K, P, TYPES, dispatch, draw, duel, legacy
from training.series_check import save
from training.waves_eval import difference

OUTPUT = EXP/'commanders-v1/escort.json'
FIELDS = ('caught', 'sent', 'mine_idle', 'gold_loss', 'died', 'damage', 'personal', 'ally', 'team')
ASSUMPTIONS = ((0, 100, 0), (2, 100, 0), (5, 100, 0), (6, 100, 0), (5, 85, 0), (5, 85, 4))


def summarize(row):
    return {key: round(float(row[key].mean()), 5) for key in FIELDS}


def compare(cells, key, ref='original'):
    result = {}
    for name in FIELDS:
        sign = -1 if name in ('mine_idle', 'gold_loss') else 1
        result[name] = difference([sign*(d[key][name]-d[ref][name]) for d in cells])
    return result


def timing(world, troops):
    data = []
    for radius, accuracy, delay in ASSUMPTIONS:
        row = {key: duel(world, troops, issue, radius, accuracy, delay)
               for key, issue in (('A', world.slow), ('D', world.fast))}
        data.append(dict(radius=radius, accuracy=accuracy, extra=delay,
                         A=summarize(row['A']), D=summarize(row['D']),
                         delta=compare([row], 'D', 'A')))
    return data


def group(seed, count, misplaced=False):
    summary = dict(start_seed=seed, n=count*len(TYPES), per_threat={})
    cells = []
    for kind, name in enumerate(TYPES):
        field = draw(seed+kind, count, kind, misplaced)
        units = dispatch(field)
        if kind == K:
            for v in ('original', 'pikes'):
                for t in (field.fast, field.slow):
                    legacy(field, units[v], t)
            if not misplaced:
                summary['timing'] = timing(field, units['original'])
        cell = {k: duel(field, pair, field.fast) for k, pair in units.items()}
        pick = units['reported'][0] == P
        # Auditable paired outcomes: the report alone determines whom to send.
        for k in FIELDS:
            np.testing.assert_array_equal(cell['reported'][k],
                                          np.where(pick, cell['pikes'][k], cell['original'][k]))
        cells.append(cell)
        by_threat = {k: summarize(out) for k, out in cell.items()}
        by_threat['changed'] = int(pick.sum())
        by_threat['delta'] = {k: compare([cell], k) for k in ('pikes', 'reported')}
        summary['per_threat'][name] = by_threat
        print(seed+kind, name, 'changed', int(pick.sum()), by_threat['delta']['reported']['team'], flush=True)
    summary['delta'] = {k: compare(cells, k) for k in ('pikes', 'reported')}
    return summary


def decide(main, stress):
    d = main['delta']['reported']
    gates = dict(team=d['team']['ci95'][0] > 5,
                 gold=d['gold_loss']['ci95'][0] >= -1,
                 each=min(t['delta']['reported']['team']['delta'] for t in main['per_threat'].values()) >= -5,
                 misplaced=stress['delta']['reported']['team']['delta'] >= 0)
    return dict(gates=gates, promote=all(gates.values()))


def evaluate():
    scripts = {key: hashlib.sha256(render(SALADIN, priority=p).encode()).hexdigest()
               for key, p in VARIANTS.items()}
    primary = group(988101, 2048)
    unrelated = group(988201, 1024, True)
    return dict(sha256=scripts, main=primary, unrelated=unrelated, **decide(primary, unrelated))


if __name__ == '__main__':
    report = evaluate()
    save(OUTPUT, report)
    print(report['gates'])
