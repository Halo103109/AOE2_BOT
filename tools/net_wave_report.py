"""Locked validation and group-wise evaluation for the second response."""
from hashlib import sha256
import json
import numpy as np

from tools import net_wave_job as job, net_wave_xs, net_early_report as prior
from tools.net_retreat_data import snapshot
from tools.net_retreat_report import scores
from training import net_wave, net_early as train


def recheck(root, index):
    folder = root/'training'/job.STUDY
    meta = json.loads((folder/'sources.json').read_bytes())
    # Regenerate the inputs from the signed-off trial layout and check every part hash.
    if meta != job.prepare(root, index):
        raise ValueError('different simulator sources')
    panels = job.panels(folder)
    run = json.loads((folder/'summary.json').read_bytes())
    model = json.loads((folder/'model.json').read_bytes())
    prior.check_fit(meta, panels, model, run)
    return model, panels, run


def outcomes(panel, pick):
    pick = np.asarray(pick)
    if (pick.ndim != 1 or pick.dtype.kind != 'b' or pick.shape != panel['gate'].shape
            or not panel['gate'].all() or np.any(pick & ~panel['gate'])):
        raise ValueError('invalid decision mask')
    controls = net_wave.wave_controls(panel)
    y = panel['targets']
    names = ['combat', 'followup', 'extra_idle', 'fewer_villagers', 'gain', 'worst_phase_idle']
    p = panel['paired']
    if (y.shape != (len(pick), len(names)) or not np.isfinite(y).all()
            or not len(pick) or len(pick) % train.SAMPLES
            or p.shape != (len(pick)//train.SAMPLES, 4) or not np.isfinite(p).all()
            or not np.array_equal(y[:, 0], np.repeat(p.mean(1)/100000, train.SAMPLES))
            or not np.allclose(y[:, 4], y[:, 0]+2*(y[:, 1]-y[:, 2]), rtol=0, atol=1e-10)):
        raise ValueError('bad wave outcomes')

    def summarize(hit, mask):
        n = int(mask.sum())
        if not n:
            raise ValueError('missing stratum')
        per_order = {k: float(v/n) for k, v in zip(names, y[hit & mask].sum(0), strict=True)}
        return dict(total=n, redirects=int((hit & mask).sum()), per_order=per_order)

    totals = {k: summarize(a, panel['gate']) for k, a in {**controls, 'model': pick}.items()}
    x = panel['roster']
    groups = {k: summarize(pick, mask) for k, mask in dict(
        ranged=np.all(x[:, 4:] == 0, 1), scout=x[:, 5] > 0, spear=x[:, 4] > 0,
        noisy=panel['noisy'], exact=~panel['noisy'], busy=panel['busy'] > 0,
        idle=panel['busy'] == 0, large=x[:, 0] > 15, small=x[:, 0] <= 15).items()}
    intervals = {k: prior.interval((pick.astype('i1')-m.astype('i1'))*y[:, 4], seed=731142)
                 for k, m in controls.items()}
    intervals['combat_only'] = prior.interval(pick*y[:, 0], seed=731142)
    base = totals['model']['per_order']
    checks = dict(gain=intervals['archer']['low'] > 0,
                  simple=all(intervals[k]['mean'] > 0 for k in ('always', 'ratio')),
                  combat=base['combat'] >= 0, idle=base['extra_idle'] <= .25,
                  villagers=base['fewer_villagers'] <= .01)
    return dict(totals=totals, groups=groups, intervals=intervals, checks=checks,
                eligible=all(checks.values()), sign_changes=int(((p.min(1)<0) & (p.max(1)>0)).sum()))


def evaluate(root, index):
    folder = root/'training'/job.STUDY
    model, panels, run = recheck(root, index)
    raw, pins = job.load(root, index, 'test')
    test = panels['test'] = net_wave.wave_decode(raw, 'test')
    views = np.concatenate([p['x'][::train.SAMPLES, :6] for p in panels.values()])
    if len(set(map(tuple, views))) != len(views):
        raise ValueError('visible overlap')
    signatures = {k: scores(model, p['x'], codec=net_wave_xs) for k, p in panels.items()}
    result = outcomes(test, train.early_pick(model, test))
    names = ('train.bin', 'valid.bin', 'net_073.ipynb', 'model.json', 'summary.json',
             'checkpoint.pt', 'sources.json', 'log.txt')
    assessment = dict(schema='ab.wave.assessment.v1', job=run['id'][1], env=run['env'],
                      steps=run['step'], selected=run['selected'], candidates=run['candidates'],
                      signatures=signatures,
                      files={k: sha256((folder/k).read_bytes()).hexdigest() for k in names},
                      test=dict(formations=len(test['paired']), orders=len(test['x']),
                                encounters=len(test['paired'])*16, sha256=sha256(raw).hexdigest(),
                                sources=pins, **result), mode='observe')
    snapshot(folder/'assessment.json', (json.dumps(assessment, indent=2, allow_nan=False)+'\n').encode())
    return assessment
