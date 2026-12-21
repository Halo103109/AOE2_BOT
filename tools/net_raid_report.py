"""Verify Colab selection on validation before loading the released holdout."""
from hashlib import sha256
import json

import numpy as np

from tools import net_raid_data as data, net_raid_job, net_emit, net_raid_xs
from tools.net_raid import ACTIONS, UNIT, FORT
from tools.net_retreat_report import scores
from training import net_raid as train, net_raid_interval


def recheck(folder, *, arc=False):
    if arc:
        from training.net_arc import arc_decode
        decode = arc_decode
    else:
        decode = train.raid_decode
    meta = json.loads((folder / 'sources.json').read_bytes())
    run = json.loads((folder / 'summary.json').read_bytes())
    model = json.loads((folder / 'model.json').read_bytes())
    panels = {k: decode((folder / (k + '.bin')).read_bytes(), k)
              for k in ('train', 'valid')}
    arms = [[arm, seed] for arm in ('square', 'robust', 'utility', 'joint') for seed in (17, 41, 73)]
    steps = list(range(100, 2001, 100))
    if (net_emit.validate(model) != (12, 32) or meta['digest'] != train.digest(panels)
            or meta['job'] != net_raid_job.program(folder, arc=arc)[0] or len(meta['sources']) != 80
            or run['id'] != ['ab.net.raid.v1', meta['job'], meta['digest'], arms, 2000, 512]
            or run['step'] != 2000 or [s['step'] for s in run['history']] != steps
            or [[s['arm'], s['seed']] for s in run['candidates']] != arms):
        raise ValueError('wrong raid study')
    for i, c in enumerate(run['candidates']):
        best = min((h['validation'][i], h['step']) for h in run['history'])
        if (c['key'], c['step']) != best or c['price'] not in train.RAID_MULTIPLIERS:
            raise ValueError('bad candidate history')
    selected = min(run['candidates'], key=lambda c: (c['key'], c['step']))
    if selected != run['selected'] or any(model['b2'][2:]) or any(map(any, model['w2'][2:])):
        raise ValueError('unexpected selection or extra score')
    valid = panels['valid']
    key = train.raid_rank(train.raid_pick(model, valid), valid)
    if not np.allclose(key, selected['key'], rtol=0, atol=1e-9):
        raise ValueError('wrong validation score')
    return model, panels, run


def outcomes(rows, panel, policy):
    choices = {**train.raid_controls(panel), 'model': policy}
    metrics = {k: train.raid_metrics(v, panel) for k, v in choices.items()}
    net, eco, loss = metrics['model']
    base, workers, lost = metrics['focus']
    totals, groups = {}, {}
    for name, ch in choices.items():
        records = [s[ACTIONS[i]] for row, i in zip(rows, ch, strict=True) for s in row['samples']]
        totals[name] = dict(net=float(metrics[name][0].mean()),
                            choices={a: int((ch == i).sum()) for i, a in enumerate(ACTIONS)},
                            **{k: sum(s[k] for s in records) for k in ('lost', 'kills', 'villagers')})
    x = panel['x']
    for j, name in enumerate((*UNIT, *FORT)):
        use = x[:, j] == 8 if j < 4 else x[:, 4] == j-3
        groups[name] = dict(contexts=int(use.sum()), net_gain=float((net-base)[use].mean()),
                            villagers=round(6*float(eco[use].sum())),
                            focus_villagers=round(6*float(workers[use].sum())),
                            saved=round(6*float((lost-loss)[use].sum())))
    ci = net_raid_interval.paired(np.column_stack([net-base, eco-.75*workers, lost-loss]).tolist(),
                                  draws=2000, seed=69023)
    checks = dict(net=ci['value']['low'] > 0, survival=ci['survival']['low'] > 0,
                  economy=ci['workers']['low'] >= 0 and totals['focus']['villagers'] > 0,
                  controls=all(totals['model']['net'] >= v['net'] for k, v in totals.items()
                               if k != 'model' and 4*v['villagers'] >= 3*totals['focus']['villagers']))
    return dict(totals=totals, groups=groups, interval=ci, checks=checks, eligible=all(checks.values()))


def evaluate(folder, paths):
    m, panels, run = recheck(folder)
    rows, raw, panel, pins = data.load(paths, 'test')
    panels['test'] = panel
    x = np.concatenate([d['x'] for d in panels.values()])
    if len(set(map(tuple, x))) != len(x):
        raise ValueError('overlap between split inputs')
    signatures = {k: scores(m, d['x'], codec=net_raid_xs) for k, d in panels.items()}
    result = outcomes(rows, panel, train.raid_pick(m, panel))
    names = ('train.bin', 'valid.bin', 'net_069.ipynb', 'model.json', 'summary.json',
             'checkpoint.pt', 'sources.json', 'log.txt')
    return dict(schema='ab.raid.assessment.v1', job=run['id'][1], env=run['env'], steps=run['step'],
                selected=run['selected'], candidates=run['candidates'], signatures=signatures,
                files={k: sha256((folder / k).read_bytes()).hexdigest() for k in names},
                test=dict(n=len(rows), paired_trials=6*len(rows), sha256=sha256(raw).hexdigest(),
                          sources=pins, **result), mode='observe')
