"""Recheck validation, then open the local group holdout for early order timing."""
from hashlib import sha256
import json
import numpy as np

from tools import net_early_data as data, net_early_job as job, net_emit, net_early_xs
from tools.net_retreat_report import scores
from training import net_early as train


def recheck(folder):
    meta = json.loads((folder / 'sources.json').read_bytes())
    run = json.loads((folder / 'summary.json').read_bytes())
    model = json.loads((folder / 'model.json').read_bytes())
    panels = {k: train.early_decode((folder / (k + '.bin')).read_bytes(), k)
              for k in ('train', 'valid')}
    expected = [(split, i) for split in ('train', 'valid') for i in range(data.early.SPLITS[split])]
    if (meta['job'] != job.program(folder)[0]
            or [(s['split'], s['part']) for s in meta['sources']] != expected):
        raise ValueError('different job or incomplete history')
    check_fit(meta, panels, model, run)
    return model, panels, run


def check_fit(meta, panels, model, run):
    """Both order studies use the same optimizer and validation protocol."""
    arms = [[arm, seed] for arm in ('square', 'robust', 'utility', 'separate') for seed in (17, 41, 73)]
    if (net_emit.validate(model) != (12, 32) or meta['digest'] != train.digest(panels)
            or run['id'] != ['ab.net.early.v1', meta['job'], meta['digest'], arms, 2000, 2048]
            or run['step'] != 2000 or [s['step'] for s in run['history']] != list(range(200, 2001, 200))
            or [[s['arm'], s['seed']] for s in run['candidates']] != arms):
        raise ValueError('different job or incomplete history')
    for step in run['history']:
        if (len(step['loss']) != len(arms) or not np.isfinite(step['loss']).all()
                or np.shape(step['validation']) != (len(arms), 5)
                or not np.isfinite(step['validation']).all()):
            raise ValueError('invalid training curve')
    for i, c in enumerate(run['candidates']):
        best = min((h['validation'][i], h['step']) for h in run['history'])
        if (c['key'], c['step']) != best or tuple(c['price']) not in train.EARLY_PENALTIES:
            raise ValueError('bad candidate history')
    selected = min(run['candidates'], key=lambda c: (c['key'], c['step']))
    if selected != run['selected'] or any(model['b2'][:3]) or any(map(any, model['w2'][:3])):
        raise ValueError('unexpected selection or extra score')
    valid = panels['valid']
    key = train.early_rank(train.early_pick(model, valid), valid)
    if not np.allclose(key, selected['key'], rtol=0, atol=1e-9):
        raise ValueError('wrong validation score')


def interval(x, seed=700247, draws=2000):
    """All stock samples from one formation travel together, including zero changes."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not len(x) or len(x) % train.SAMPLES or not np.isfinite(x).all():
        raise ValueError('incomplete groups')
    values = x.reshape(-1, train.SAMPLES).mean(axis=1)
    rng = np.random.Generator(np.random.PCG64(seed))
    means = values[rng.integers(len(values), size=(draws, len(values)))].mean(axis=1)
    lo, hi = np.quantile(means, [.025, .975])
    return dict(groups=len(values), draws=draws, seed=seed,
                mean=float(values.mean()), low=float(lo), high=float(hi))


def outcomes(panel, pick):
    if np.shape(pick) != panel['gate'].shape or pick.dtype.kind != 'b' or (pick & ~panel['gate']).any():
        raise ValueError('model requested an order outside the reserve gate')
    masks = train.early_controls(panel)
    choices = {**masks, 'model': pick}
    y = panel['targets']
    if len(y) % train.SAMPLES or not np.isfinite(y).all():
        raise ValueError('invalid target array')
    pure = np.all(panel['x'][:, 4:6] == 0, axis=1)
    names = ('combat', 'followup', 'extra_idle', 'fewer_villagers', 'gain', 'worst_phase_idle',
             'idle_if_tc_free', 'lost_immediate_funding')

    def stats(m, mask):
        use, hit = mask & m, int(mask.sum())
        if hit == 0:
            return dict(total=0, redirects=0)
        sums = y[use].sum(0)
        return dict(total=hit, redirects=int(use.sum()),
                    per_order={k: float(v/hit) for k, v in zip(names, sums, strict=True)},
                    per_redirect=({k: float(v/use.sum()) for k, v in zip(names, sums, strict=True)}
                                  if use.any() else None))
    all_rows = np.ones_like(pick)
    totals = {k: stats(v, all_rows) for k, v in choices.items()}
    groups = {k: stats(pick, v) for k, v in {'ranged': pure, 'mixed': ~pure,
              'fresh': ~panel['noisy'], 'stale': panel['noisy'], 'eligible': panel['gate'],
              'food_69_74': panel['gate'] & (panel['stock'][:, 0] < 75),
              'wood_26_34': panel['stock'][:, 0] >= 75}.items()}
    if not groups['ranged']['total']:
        raise ValueError('missing pure ranged control')
    ci = {k: interval((pick.astype(np.int8) - m.astype(np.int8)) * y[:, 4])
          for k, m in masks.items()}
    pc = totals['model']['per_order']
    gates = dict(gain=ci['archer']['low'] > 0,
                 simple=all(ci[k]['mean'] > 0 for k in ('reserve', 'gatherers')),
                 idle=pc['extra_idle'] <= train.EARLY_IDLE,
                 villagers=pc['fewer_villagers'] <= train.EARLY_FEWER,
                 ranged=groups['ranged']['per_order']['combat'] >= -2)
    matched = panel['paired']
    return dict(totals=totals, groups=groups, intervals=ci, checks=gates, eligible=all(gates.values()),
                seed_disagreement=int(((matched.min(1) < 0) & (matched.max(1) > 0)).sum()))


def evaluate(folder, paths):
    model, panels, run = recheck(folder)
    rows, raw, panel, pins = data.load(paths, 'test')
    panels['test'] = panel
    x = np.concatenate([p['x'][::train.SAMPLES, :6] for p in panels.values()])
    if len(set(map(tuple, x))) != len(x):
        raise ValueError('formation overlap')
    signatures = {k: scores(model, p['x'], codec=net_early_xs) for k, p in panels.items()}
    result = outcomes(panel, train.early_pick(model, panel))
    names = ('train.bin', 'valid.bin', 'net_070.ipynb', 'model.json', 'summary.json',
             'checkpoint.pt', 'sources.json', 'log.txt')
    return dict(schema='ab.early.assessment.v1', job=run['id'][1], env=run['env'], steps=run['step'],
                selected=run['selected'], candidates=run['candidates'], signatures=signatures,
                files={k: sha256((folder / k).read_bytes()).hexdigest() for k in names},
                test=dict(formations=len(panel['paired']), orders=len(panel['x']),
                          encounters=len(rows)*4, sha256=sha256(raw).hexdigest(), sources=pins, **result),
                mode='observe')
