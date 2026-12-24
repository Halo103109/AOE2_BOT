"""Calibration, proper scores and matched comparisons. One opening family has one vote."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import exp, log

import numpy as np

from training.loop.protocol import require

from .contract import NATURAL, phase, scheduled, unresolved_rate, weights
from .inputs import REFUSED

FLOOR = 1.e-12


def probabilities(logits, temperature=1.):
    z = np.asarray(logits, float)/temperature
    z = np.exp(z-z.max(1, keepdims=True))
    return z/z.sum(1, keepdims=True)


def losses(probs, target):
    p, y = np.asarray(probs, float), np.asarray(target)
    require(p.ndim == 2 and p.shape == (len(y), len(NATURAL)) and len(y) and bool(np.isfinite(p).all())
            and bool((p >= 0).all()) and bool((np.abs(p.sum(1)-1) <= 1.e-6).all())
            and bool(((y >= 0) & (y < len(NATURAL))).all()), 'invalid probabilities or natural outcome')
    hit = np.eye(len(NATURAL))[y]
    return dict(brier=((p-hit)**2).sum(1), log_loss=-np.log(np.maximum(p[np.arange(len(y)), y], FLOOR)))


def temperature(logits, target, meta):
    """Family-weighted one-parameter fit. Convex in 1/T, so a bracketed search is exact enough."""
    w = weights(meta)

    def score(t):
        return float((w*losses(probabilities(logits, exp(t)), target)['log_loss']).sum())
    lo, hi = log(.05), log(20.)
    edge, g = (lo, hi), (5**.5-1)/2
    a, b = hi-g*(hi-lo), lo+g*(hi-lo)
    fa, fb = score(a), score(b)
    for _ in range(60):
        if fa <= fb:
            hi, b, fb = b, a, fa
            a = hi-g*(hi-lo)
            fa = score(a)
        else:
            lo, a, fa = a, b, fb
            b = lo+g*(hi-lo)
            fb = score(b)
    t = (lo+hi)/2
    at_bound = min(t-edge[0], edge[1]-t) < 1.e-3
    # Never let the search make the calibration split worse than leaving it alone.
    if score(0.) <= score(t):
        t, at_bound = 0., False
    return dict(temperature=exp(t), before=score(0.), after=score(t), at_bound=at_bound,
                families=len({r['family'] for r in meta}), frames=len(meta))


def by_family(values, meta):
    """{family: weighted mean}; matches count equally inside a family, frames inside a match."""
    w, total, mass = weights(meta), defaultdict(float), defaultdict(float)
    for v, weight, r in zip(values, w, meta):
        total[r['family']] += weight*float(v)
        mass[r['family']] += weight
    return {f: total[f]/mass[f] for f in sorted(total)}


def interval(families, *, draws=2000, seed=17):
    """Mean over families with a percentile bootstrap that resamples whole families."""
    x = np.array([families[f] for f in sorted(families)], float)
    require(len(x) and draws >= 100, 'nothing to resample')
    out = dict(mean=float(x.mean()), families=len(x), low=None, high=None)
    if len(x) > 1:
        rng = np.random.RandomState(seed)
        means = np.sort(x[rng.randint(0, len(x), (draws, len(x)))].mean(1))
        out.update(low=float(means[int(.025*draws)]), high=float(means[int(.975*draws)]))
    return out


def reliability(probs, target, meta):
    """Ten bins per outcome. Win and loss are read from both seats, each with half the weight."""
    p, y, w = np.asarray(probs, float), np.asarray(target), weights(meta)
    p, y, w = np.concatenate((p, p[:, ::-1])), np.concatenate((y, 2-y)), np.concatenate((w, w))/2
    family = np.array([r['family'] for r in meta]*2)
    out = {}
    for k, name in enumerate(NATURAL):
        bins, table = np.minimum(9, (p[:, k]*10).astype(int)), []
        for b in np.unique(bins):
            i = bins == b
            mass = w[i].sum()
            table.append(dict(bin=int(b), weight=float(mass), families=len(set(family[i])),
                              predicted=float((w[i]*p[i, k]).sum()/mass),
                              observed=float((w[i]*(y[i] == k)).sum()/mass)))
        out[name] = dict(ece=float(sum(r['weight']*abs(r['predicted']-r['observed']) for r in table)), bins=table)
    return out


def _paired(examples, name):
    """The feature for both seats, NaN where it is masked."""
    j = examples.manifest.names.index(name)
    return np.where(examples.mask[:, :, j] > 0, examples.values[:, :, j], np.nan)


def bands(train, analysis):
    """Freeze the growth and army-collapse cut-offs on training frames."""
    out = {}
    for kind, name in sorted((analysis or {}).items()):
        require(kind in ('growth', 'collapse') and name in train.manifest.names, f'unknown analysis feature: {name}')
        x = _paired(train, name)
        x = np.abs(x[:, 0]-x[:, 1]) if kind == 'growth' else np.fmin(x[:, 0], x[:, 1])
        x = x[np.isfinite(x)]
        require(len(x), f'analysis feature never observed: {name}')
        out[kind] = dict(feature=name, cut=float(np.quantile(x, .5 if kind == 'growth' else .1)))
    return out


def strata(examples, cuts):
    """{dimension: one key per frame}. Keys describe a frame after the fact and never feed a model."""
    out = dict(phase=[phase(r) for r in examples.meta],
               map=['x'.join(s.get(k, '?') for k in ('map.width', 'map.height')) for s in examples.shared])
    pairs = [[p.get('controller.type', '?')+':'+p.get('controller.version', '?')[:12] for p in own]
             for own in examples.own]
    out['opponent'] = [' vs '.join(sorted(p)) for p in pairs]
    out['seat'] = ['same-policy' if a == b else 'sorted-order' if a < b else 'swapped-order' for a, b in pairs]
    for kind, cut in cuts.items():
        x = _paired(examples, cut['feature'])
        if kind == 'growth':
            gap = np.abs(x[:, 0]-x[:, 1])
            out[kind] = ['no-window' if np.isnan(g) else 'high-gap' if g > cut['cut'] else 'low-gap' for g in gap]
        else:
            low = np.fmin(x[:, 0], x[:, 1])
            out[kind] = ['no-window' if np.isnan(v) else 'collapse' if v < 0 and v <= cut['cut'] else 'stable' for v in low]
    return out


def _sampling(row):
    """Fixed minutes, or on which side of a later chosen event the frame lies."""
    if scheduled(row):
        return 'scheduled'
    return '+'.join(sorted({part.split(':')[0] for part in row['reason'].split('+')}))


def coverage(examples, status, reasons, cuts):
    """Who got an answer among all usable frames, unresolved games included. One opening has one vote.

    families counts every opening, supported_families only those with at least one answered frame.
    In `scorable` that is the number of independent openings a temperature or score really rests on.
    """
    status, known = np.array(status), examples.target >= 0
    answered = status != REFUSED

    def part(keep):
        i = np.flatnonzero(keep)
        if not len(i):
            return dict(families=0, supported_families=0, matches=0, frames=0, ok=0, out_of_range=0, refused=0, share=0.,
                        unresolved=None)
        meta = [examples.meta[n] for n in i]
        ends = {r['match']: (r['family'], 'decided' if known[n] else 'unresolved') for n, r in zip(i, meta)}
        return dict(families=len({r['family'] for r in meta}),
                    supported_families=len({r['family'] for r, a in zip(meta, answered[i]) if a}),
                    matches=len(ends), frames=len(i),
                    ok=int((status[i] == 'ok').sum()), out_of_range=int((status[i] == 'out-of-range').sum()),
                    refused=int((~answered[i]).sum()), share=1. if answered[i].all() else float(weights(meta)[answered[i]].sum()),
                    unresolved=unresolved_rate(ends.values()))
    out = dict(part(np.ones(len(status), bool)), natural=part(known), scorable=part(known & on_schedule(examples)),
               refused_by=dict(sorted(Counter(
                   k for s, r in zip(status, reasons) if s == REFUSED for k in r).items())))
    groups = dict(strata(examples, cuts), sampling=[_sampling(r) for r in examples.meta])
    out['strata'] = {d: {k: part(np.array(keys) == k) for k in sorted(set(keys))} for d, keys in groups.items()}
    return out


def fitted(train):
    """Openings and games the optimizer really sees. A refused opening supports nothing, whatever its result."""
    ends = {r['match']: (r['family'], NATURAL[t]) for r, t in zip(train.meta, train.target)}
    return dict(families=len({f for f, _ in ends.values()}), matches=len(ends), frames=len(train),
                draw_families=len({f for f, end in ends.values() if end == 'draw'}))


def draw_support(binding):
    """Whether the fitted frames held a natural draw. None for a model that did not record it."""
    known = binding['coverage'].get('fitted')
    return None if known is None else known['draw_families'] > 0


def on_schedule(examples):
    return np.array([scheduled(r) for r in examples.meta], bool)


def score(probs, examples, cuts, *, draws=2000):
    meta, y = examples.meta, examples.target
    raw = losses(probs, y)
    families = {k: by_family(v, meta) for k, v in raw.items()}
    # A symmetric model cannot see a seat advantage. This is where one would show.
    bias = by_family(np.asarray(probs)[:, 0]-np.asarray(probs)[:, 2]-(np.equal(y, 0)*1.-np.equal(y, 2)), meta)
    groups = {}
    for dimension, keys in strata(examples, cuts).items():
        groups[dimension] = {}
        for key in sorted(set(keys)):
            i = [n for n, k in enumerate(keys) if k == key]
            part = [meta[n] for n in i]
            groups[dimension][key] = dict(frames=len(i), **{
                k: interval(by_family(v[i], part), draws=draws) for k, v in raw.items()})
    return dict(frames=len(meta), matches=len({r['match'] for r in meta}),
                **{k: interval(v, draws=draws) for k, v in families.items()},
                reliability=reliability(probs, y, meta), first_seat_bias=interval(bias, draws=draws),
                strata=groups, families=families)


def seed_mean(reports, metric):
    """Average one loss over initial seeds inside each family."""
    tables = [r['families'][metric] for r in reports]
    require(len({tuple(t) for t in tables}) == 1, 'seeds were scored on different openings')
    return {f: float(np.mean([t[f] for t in tables])) for f in tables[0]}


def contrast(candidate, baseline, *, draws=2000):
    """Paired family differences, candidate minus baseline. Negative is better."""
    out = {}
    for metric in ('log_loss', 'brier'):
        a, b = seed_mean(candidate, metric), seed_mean(baseline, metric)
        require(set(a) == set(b), 'models were scored on different openings')
        out[metric] = interval({f: a[f]-b[f] for f in a}, draws=draws)
        out[metric]['by_seed'] = [float(np.mean([x['families'][metric][f]-y['families'][metric][f] for f in a]))
                                  for x, y in zip(candidate, baseline)] if len(candidate) == len(baseline) else None
    rows = [out[m] for m in ('log_loss', 'brier')]
    if any(r['low'] is None for r in rows):
        out['verdict'] = 'undetermined'
    elif all(r['high'] < 0 for r in rows):
        out['verdict'] = 'better'
    else:
        out['verdict'] = 'worse' if all(r['low'] > 0 for r in rows) else 'undetermined'
    return out
