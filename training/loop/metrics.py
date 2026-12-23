"""Calibrate on disjoint families. Entire trajectories share one opening's weight."""
from collections import defaultdict
from math import isfinite, log
from random import Random
from statistics import fmean

from .protocol import OUTCOMES, require
from .rewards import bounds


def _groups(rows):
    groups = defaultdict(list)
    for row in rows:
        family = row['family']
        require(isinstance(family, str) and family.strip(), 'missing family')
        require(isfinite(row.get('weight', 1.)) and row.get('weight', 1.) > 0,
                'invalid within-opening weight')
        groups[family].append(row)
    require(groups, 'no evaluation rows')
    return groups


def outcomes(rows):
    groups = _groups(rows)
    brier = log_loss = un = lo = hi = 0.
    bins = [dict(n=0, weight=0., predicted=0., observed=0., groups=set()) for _ in range(10)]
    for family, group in groups.items():
        total = sum(row.get('weight', 1.) for row in group)
        for row in group:
            w = row.get('weight', 1.)/(total*len(groups))
            p, label = row['probs'], row['target']
            require(label in OUTCOMES and len(p) == len(OUTCOMES)
                    and all(isfinite(v) and 0 <= v <= 1 for v in p) and abs(sum(p)-1) <= 1e-5,
                    'invalid probabilities or target')
            y = OUTCOMES.index(label)
            brier += w*sum((q-int(i == y))**2 for i, q in enumerate(p))
            log_loss -= w*log(max(1.e-15, p[y]))
            un += w*(label == 'unresolved')
            lo += w*(label == 'win')
            hi += w*(label in ('win', 'unresolved'))
            b = bins[min(9, int(p[0]*10))]
            b['groups'].add(family)
            b['n'] += 1
            b['weight'] += w
            b['predicted'] += w*p[0]
            b['observed'] += w*(y == 0)
    for b in bins:
        b['families'] = len(b.pop('groups'))
        for k in ('predicted', 'observed'):
            b[k] = b[k]/b['weight'] if b['weight'] else None
    return dict(families=len(groups), n=sum(map(len, groups.values())), brier=brier,
                log_loss=log_loss, bins=bins, unresolved_rate=un, win_bounds=[lo, hi])


def reliability(rows):
    """Ten bins and an ECE for each outcome class, one opening one vote. Empty bins are omitted.

    Rows must already have passed outcomes(). ECE is biased upwards with few openings.
    """
    groups = _groups(rows)
    out = {}
    for y, label in enumerate(OUTCOMES):
        bins = defaultdict(list)
        for family, group in groups.items():
            total = sum(row.get('weight', 1.) for row in group)
            for row in group:
                p = row['probs'][y]
                bins[min(9, int(p*10))].append((row.get('weight', 1.)/(total*len(groups)), p,
                                                row['target'] == label, family))
        table = []
        for k, items in sorted(bins.items()):
            mass = sum(w for w, *_ in items)
            table.append(dict(bin=k, n=len(items), families=len({f for *_, f in items}), weight=mass,
                              predicted=sum(w*p for w, p, *_ in items)/mass,
                              observed=sum(w*hit for w, _, hit, _ in items)/mass))
        out[label] = dict(ece=sum(b['weight']*abs(b['predicted']-b['observed']) for b in table), bins=table)
    return out


def paired(rows, *, seed=17, draws=2000):
    groups = _groups(rows)
    require(type(draws) is int and draws >= 100, 'too few bootstrap draws')
    samples = []
    for family in sorted(groups):
        diffs = [r['candidate']-r['baseline'] for r in groups[family]]
        require(all(isfinite(x) for x in diffs), 'non-finite paired result')
        weights = [r.get('weight', 1.) for r in groups[family]]
        samples.append(fmean(diffs, weights))
    n = len(samples)
    rng = Random(seed)
    ticks = sorted(fmean(rng.choices(samples, k=n)) for _ in range(draws))
    return dict(delta=fmean(samples), families=n, n=sum(map(len, groups.values())),
                low=ticks[int(.025*draws)], high=ticks[int(.975*draws)])


def tournament(rows, **kwargs):
    """Worst and best possible score differences, even if timeouts are asymmetric."""
    pessimistic, optimistic = [], []
    for r in rows:
        lo, hi = bounds(r['candidate'])
        a, b = bounds(r['baseline'])
        pessimistic.append(dict(family=r['family'], candidate=lo, baseline=b))
        optimistic.append(dict(family=r['family'], candidate=hi, baseline=a))
    return dict(pessimistic=paired(pessimistic, **kwargs), optimistic=paired(optimistic, **kwargs))
