"""Independent feature check, previous-model replay and post-selection tests."""
from hashlib import sha256
import json
import math

import numpy as np

from tools import net_arc as arc, net_arc_xs, net_raid_data, net_raid_report
from tools.net_retreat_report import scores
from training import net_raid as trainer, net_raid_interval, net_raid_vector


def observer(c):
    """Independently reconstruct the new PER measurement from Cartesian positions."""
    group = (0, 0)
    site = (c['d'], 0)
    worker = c['offset']
    d, n, t = [round(math.dist(a, b)) for a, b in ((group, site), (group, worker), (site, worker))]
    v = [int(c['upgrade'] in (6, 7))*8, int(c['upgrade'] in (24, 6))*8,
         8*int(c['fort'] == 79), 8*c['crew'], c['n'], c['army'], c['workers'],
         c['reach']//100, (d-c['reach']+550)//100, (n+25)//50,
         (t-c['reach']+550)//100, (d-t+850)//100]
    return [max(0, min(15, e)) for e in v]


def previous(rows):
    def convert(c):
        d, n, t = arc.distances(c)
        return net_raid_vector.encode(
            unit=arc.LINE[c['upgrade']], fort=c['fort'], n=c['n'], crew=c['crew'], reach=c['reach'],
            distance=d, worker_distance=n, worker_to_fort=t, army=c['army'], workers=c['workers'])
    return dict(x=np.array([convert(r['case']) for r in rows], dtype=np.int64))


def partition(rows):
    groups = {}
    for i, row in enumerate(rows):
        c = row['case']
        dx, dy = c['offset']
        ratio = dx/math.hypot(dx, dy)
        labels = ('forward' if ratio >= .5 else 'rear' if ratio <= -.5 else 'side',
                  'upgraded' if c['upgrade'] in (24, 6) else 'base',
                  'cover_present_in_one_variant' if c['cover'] >= 0 else 'single',
                  arc.UNITS[c['upgrade']], arc.FORTS[c['fort']])
        for key in labels:
            groups.setdefault(key, []).append(i)
    return groups


def outcomes(rows, panel, choice, old):
    # The simpler comparator uses center range plus the building half-width.
    safe = []
    for r in rows:
        c = r['case']
        safe.append((c['fort'] == 109 and not c['crew'])
                    or c['d'] > c['reach']+(200 if c['fort'] == 109 else 50))
    controls = {k: np.full(len(rows), j, np.int64) for j, k in enumerate(arc.ACTIONS)}
    controls.update(edge=np.where(safe, 0, 2), previous=old, model=choice)
    if (len(rows) != len(panel['x'])
            or any(a.shape != (len(rows),) or not np.isin(a, (0, 1, 2)).all()
                   or a.dtype.kind not in 'iu' for a in controls.values())):
        raise ValueError('invalid action vector')
    metrics = {k: trainer.raid_metrics(a, panel) for k, a in controls.items()}
    def detail(key, use):
        net, workers, losses = metrics[key]
        return dict(n=len(use), net=float(net[use].mean()),
                    villagers=int(round(6*float(workers[use].sum()))),
                    lost=int(round(6*float(losses[use].sum()))),
                    choices={a: int((controls[key][use] == i).sum()) for i, a in enumerate(arc.ACTIONS)})
    totals = {k: detail(k, np.arange(len(rows))) for k in controls}
    groups = {k: {key: detail(key, v) for key in ('focus', 'previous', 'model')}
              for k, v in partition(rows).items()}
    net, workers, losses = metrics['model']
    base, killed, lost = metrics['focus']
    ci = net_raid_interval.paired(np.column_stack([net-base, workers-.75*killed, lost-losses]).tolist(),
                                  draws=2000, seed=710229)
    checks = dict(exchange=ci['value']['low'] > 0, losses=ci['survival']['low'] > 0,
                  pressure=ci['workers']['low'] >= 0 and totals['focus']['villagers'] > 0,
                  controls=all(totals['model']['net'] >= v['net'] for k, v in totals.items()
                               if k != 'model' and 4*v['villagers'] >= 3*totals['focus']['villagers']))
    return dict(totals=totals, groups=groups, interval=ci, checks=checks, eligible=all(checks.values()))


def recheck(folder):
    model, panels, run = net_raid_report.recheck(folder, arc=True)
    meta = json.loads((folder/'sources.json').read_bytes())
    expected = [(k, i) for k in ('train', 'valid') for i in range(arc.SPLITS[k])]
    if (meta['schema'] != 'ab.arc.inputs.v1' or
            [(r['split'], r['part']) for r in meta['sources']] != expected):
        raise ValueError('incorrect arc inputs')
    for record in run['history']:
        if (np.shape(record['validation']) != (12, 3) or np.shape(record['loss']) != (12,)
                or not np.isfinite(record['validation']).all() or not np.isfinite(record['loss']).all()):
            raise ValueError('invalid arc training curve')
    return model, panels, run


def evaluate(folder, paths, baseline):
    model, panels, run = recheck(folder)
    rows, raw, panel, pins = net_raid_data.load(paths, 'test', arc=True)
    panels['test'] = panel
    x = np.concatenate([p['x'] for p in panels.values()])
    seen = {arc.signature(r.tolist()) for r in x}
    if len(x) != len(seen) or seen.intersection(json.loads(arc.EXCLUDE.read_bytes())['reserved']):
        raise ValueError('overlap with a partition or reserved live input')
    signatures = {k: scores(model, d['x'], codec=net_arc_xs) for k, d in panels.items()}
    result = outcomes(rows, panel, trainer.raid_pick(model, panel), trainer.raid_pick(baseline, previous(rows)))
    names = ('train.bin', 'valid.bin', 'net_071.ipynb', 'model.json', 'summary.json',
             'checkpoint.pt', 'sources.json', 'log.txt')
    return dict(schema='ab.arc.assessment.v1', job=run['id'][1], env=run['env'], steps=run['step'],
                selected=run['selected'], candidates=run['candidates'], signatures=signatures,
                files={k: sha256((folder/k).read_bytes()).hexdigest() for k in names},
                reserved_sha256=sha256(arc.EXCLUDE.read_text(encoding='utf8').encode()).hexdigest(),
                test=dict(n=len(rows), trials=18*len(rows), sha256=sha256(raw).hexdigest(),
                          sources=pins, **result), mode='observe')
