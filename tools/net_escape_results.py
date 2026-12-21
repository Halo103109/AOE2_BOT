"""Measure partial intervention separately from the three-way training objective."""
from hashlib import sha256
import json
from math import fsum

from tools import net_arc as arc, net_arc_xs, net_decode, net_escape as study
from tools import project_data
from training import net_raid_interval


def exposed(fort, crew, distance, reach):
    if fort == 109:
        return crew == 1 and distance <= reach+200
    return fort == 79 and distance <= reach+50


def decision(scores, threat):
    if (len(scores) != 4 or any(type(i) is not int for i in scores)
            or any(scores[2:]) or type(threat) is not bool):
        raise ValueError('unexpected withdrawal score')
    return threat and max(scores[:2]) < 0


def choices(row, model):
    c = row['case']
    if row['x'] != arc.vector(c) or c['cover'] != -1:
        raise ValueError('expected a single new observation')
    threat = exposed(c['fort'], c['crew'], c['d'], c['reach'])
    scores = net_decode.score(model, row['x'])
    return dict(focus=False, always=True, edge=threat, army=threat and c['army'] >= c['n'],
                model=decision(scores, threat))


def outcomes(rows, switches, direction, *, draws=2000):
    """Pair by input. Never count reactions, bearings or mirrors as independent observations."""
    if not rows or len(rows) != len(switches) or direction not in study.ANGLES:
        raise ValueError('invalid direction or paired rows')
    tests = dict()
    totals = {}
    for name in ('focus', 'always', 'edge', 'army', 'model'):
        marks = [x[name] for x in switches]
        if any(type(b) is not bool for b in marks):
            raise ValueError('non-boolean action')
        moments = []
        for row, active in zip(rows, marks, strict=True):
            group = [s[direction if active else 'focus'] for s in row['samples']]
            if len(group) != 6:
                raise ValueError('missing a mirror or reaction')
            moments.append((fsum(s['dealt'] - s['loss'] for s in group)/6,
                            sum(s['villagers'] for s in group), sum(s['lost'] for s in group)))
        tests[name] = moments
        totals[name] = dict(withdrawals=sum(marks), mean_net=fsum(r[0] for r in moments)/len(rows),
                            villagers=sum(r[1] for r in moments), lost=sum(r[2] for r in moments))
    paired = [(b[0]-a[0], (10*b[1]-9*a[1])/60, (a[2]-b[2])/6)
              for a, b in zip(tests['focus'], tests['model'], strict=True)]
    ci = net_raid_interval.paired(paired, draws=draws, seed=720317)
    controls = [k for k in ('always', 'edge', 'army')
                if totals[k]['villagers']*10 >= totals['focus']['villagers']*9]
    checks = dict(exchange=ci['value']['low'] > 0, survival=ci['survival']['low'] > 0,
                  pressure=totals['focus']['villagers'] > 0 and ci['workers']['low'] >= 0,
                  controls=all(totals['model']['mean_net'] >= totals[k]['mean_net'] for k in controls))
    return dict(totals=totals, comparable=controls, interval=ci, checks=checks, passed=all(checks.values()))


def report(paths, model_bytes):
    if len(paths) != study.SPLITS['test'] or sha256(model_bytes).hexdigest() != study.MODEL:
        raise ValueError('need complete data and the frozen three-action model')
    model = json.loads(model_bytes)
    if net_arc_xs.decode(net_arc_xs.render(model)) != model:
        raise ValueError('model failed integer XS round trip')
    rows = []
    pins = []
    for i, path in enumerate(paths):
        project_data.verify(path.parent)
        b = path.read_bytes()
        v = json.loads(b)
        study.verify(v, 'test', i)
        pins.append(dict(part=i, sha256=sha256(b).hexdigest()))
        rows.extend(v['rows'])
    if len(set(tuple(r['x']) for r in rows)) != 1024:
        raise ValueError('unexpected duplicate or missing input')
    switches = [choices(r, model) for r in rows]
    bearings = {k: outcomes(rows, switches, k) for k in study.ANGLES}
    return dict(schema='ab.escape.results.v1', model=study.MODEL, inputs=len(rows),
                trials=24*len(rows), sources=pins, bearings=bearings, seed=720317, draws=2000,
                passed=all(v['passed'] for v in bearings.values()), mode='offline')
