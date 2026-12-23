"""Independent evaluation of calibrated V, paired Q and legal policy imitation."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from math import log, isfinite
from itertools import groupby
from statistics import fmean

from . import contrast, data, metrics, response, value_strata
from .observation import FIELDS
from .predict import Frozen, softmax
from .shards import batches, dataset_id
from .protocol import OUTCOMES, digest, require

# Last visible frame only. Compare temporal features to a cheaper baseline.
LINEAR = ('minutes', 'age', 'food', 'wood', 'gold', 'stone', 'pop', 'workers', 'army',
          'ranges', 'stables', 'techs', 'has_contact', 'visible_army', 'home_pressure')
INDEX = [FIELDS.index(k)-len(FIELDS) for k in LINEAR]
TEMPERATURES = tuple(2**(n/8) for n in range(-24, 25))


def _check(ds, task, splits, spec=None, *, fit=False):
    counts = data.validate(ds, for_fit=fit)
    require(ds['task'] == task and ds['split'] in splits and ds['rows'],
            'wrong evaluation partition or empty data')
    if spec is not None:
        require(task in spec['phases'] and spec['reference'] == ds['reference'],
                'model not fitted for this task and population')
    return counts


def _vector(row):
    return [1.] + [row['x'][i] for i in INDEX]


def baselines(train, *, l2=.01, steps=100):
    """Fit smoothed prior and weighted multinomial logistic regression on train only."""
    import torch
    from torch.nn import functional as F
    _check(train, 'value', ('train',), fit=True)
    require(type(steps) is int and steps > 0 and isfinite(l2) and l2 > 0, 'invalid linear budget')
    rows = train['rows']
    w = torch.tensor([r['weight'] for r in rows], dtype=torch.float64)
    y = torch.tensor([OUTCOMES.index(r['target']) for r in rows])
    counts = torch.bincount(y, weights=w, minlength=len(OUTCOMES))+1
    x = torch.tensor([_vector(r) for r in rows], dtype=torch.float64)
    theta = torch.zeros((x.shape[1], len(OUTCOMES)), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=steps, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = (F.cross_entropy(x@theta, y, reduction='none')*w).mean()+l2*theta.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    require(bool(torch.isfinite(theta).all()), 'bad linear coefficients')
    return dict(schema='ab.loop.baseline.v1', train=dataset_id(train), reference=train['reference'],
                engine=train['engine'], salt=train['salt'], prior=(counts/counts.sum()).tolist(),
                features=list(LINEAR), linear=theta.detach().tolist(), l2=l2, steps=steps)


def baseline_pred(ref, row):
    require(ref['features'] == list(LINEAR), 'incompatible baseline')
    scores = [sum(x*k for x, k in zip(_vector(row), column, strict=True))
              for column in zip(*ref['linear'], strict=True)]
    return dict(prior=ref['prior'], logistic=softmax(scores, [True]*len(OUTCOMES)))


def _predict(spec, ds):
    model = Frozen(spec)
    rows = ds['rows']
    for batch in batches(rows, 128):
        preds = model.many(batch) if hasattr(model, 'many') else [
            model.infer(r['x'], r['mask'], state=r['state']) for r in batch]
        yield from zip(batch, preds, strict=True)


def _loss(p, label):
    y = OUTCOMES.index(label)
    return dict(brier=sum((q-int(i == y))**2 for i, q in enumerate(p)),
                log_loss=-log(max(1.e-15, p[y])))


def _scale(probs, t):
    return softmax([log(max(1.e-40, p))/t for p in probs], [True]*len(OUTCOMES))


def calibrate(spec, calibration):
    """Choose a single V temperature. Never use development/test/league outcomes."""
    counts = _check(calibration, 'value', ('calibration',), spec)
    require(counts['source'] == 'sim' and spec['temperature'] == 1.,
            'calibrate only raw V once on simulation')
    scores = [(r['weight'], r['target'], z['v']) for r, z in _predict(spec, calibration)]

    def loss(t):
        return fmean(w*_loss(_scale(probs, t), label)['log_loss'] for w, label, probs in scores)

    values = [(loss(t), abs(t-1.), t) for t in TEMPERATURES]
    best, _, temperature = min(values)
    new = deepcopy(spec)
    new['temperature'] = temperature
    return new, dict(set=dataset_id(calibration), original=digest(spec), families=counts['families'],
                     before=loss(1.), after=best, temperature=temperature,
                     selected_from=list(TEMPERATURES))


def _summarize(pred):
    result = metrics.outcomes(pred)
    result['win_ece'] = sum(b['weight']*abs(b['predicted']-b['observed']) for b in result['bins']
                            if b['weight'])
    return result


def value_report(spec, held, ref, *, draws=2000, games=None, known=None):
    """A positive paired gain means a smaller error than the baseline.

    games and known only name the groups in strata. No other field depends on them.
    """
    counts = _check(held, 'value', ('dev', 'test'), spec)
    require(ref['schema'] == 'ab.loop.baseline.v1' and all(held[k] == ref[k]
            for k in ('reference', 'salt', 'engine')), 'baseline from different conditions')
    series, pairs, strata = defaultdict(list), defaultdict(list), defaultdict(list)
    points = []
    for r, z in _predict(spec, held):
        preds = baseline_pred(ref, r)
        preds['v'] = z['v']
        losses = {k: _loss(p, r['target']) for k, p in preds.items()}
        for name, p in preds.items():
            series[name].append(dict(family=r['family'], target=r['target'], probs=p, weight=r['weight']))
            if name != 'v':
                for kind, score in losses[name].items():
                    pairs[name+'_'+kind].append(dict(family=r['family'], candidate=score,
                                                     baseline=losses['v'][kind], weight=r['weight']))
        points.append(dict(series['v'][-1], match=r['match'], seat=r['seat'], gains={
            name+'_'+kind: score-losses['v'][kind] for name in ('prior', 'logistic')
            for kind, score in losses[name].items()}))
        minute = 60*r['x'][-len(FIELDS)+FIELDS.index('minutes')]
        strata['early' if minute < 15 else 'mid' if minute < 30 else 'late'].append(series['v'][-1])
    gain = {k: metrics.paired(rows, draws=draws) for k, rows in pairs.items()}
    return dict(counts=counts, model=digest(spec), dataset=dataset_id(held), baseline=digest(ref),
                scores={k: _summarize(v) for k, v in series.items()}, gain=gain,
                beats_both=all(g['low'] > 0 for g in gain.values()),
                by_phase={k: _summarize(v) for k, v in strata.items()},
                strata=value_strata.report(points, held, games, known=known, draws=draws))


def policy_report(spec, held):
    counts = _check(held, 'clone', ('dev', 'test'), spec)
    vectors = _predict(spec, held)
    mass = correct = loss = nontrivial = hits = delegated = sampled = 0.
    strata = defaultdict(Counter)
    families = defaultdict(set)
    for r, z in vectors:
        w, k = r['weight'], r['expert']
        pi = z['pi']
        top = max(range(len(pi)), key=pi.__getitem__)
        require(r['mask'][top] and not any(p for p, ok in zip(pi, r['mask'], strict=True) if not ok),
                'illegal policy action')
        mass += w
        loss -= w*log(max(1.e-15, pi[k]))
        correct += w*(top == k)
        if sum(r['mask']) > 1:
            nontrivial += w
            hits += w*(top == k)
            delegated += w*(k == 0)
            sampled += w*pi[k]
            for group, active in (('override', k != 0), ('screen_switch', response.intents(r)),
                                  ('screen_immediate', response.alternatives(r))):
                if active:
                    families[group].add(r['family'])
                    stats = strata[group]
                    stats['opportunities'] += 1
                    stats['hits'] += w*(top == k)
                    stats['mass'] += w
                    stats['probability'] += w*pi[k]

    def rates(group):
        s = strata[group]
        return dict(opportunities=s['opportunities'], families=len(families[group]),
                    top_accuracy=s['hits']/s['mass'] if s['mass'] else None,
                    expected_agreement=s['probability']/s['mass'] if s['mass'] else None)

    return dict(model=digest(spec), dataset=dataset_id(held), counts=counts,
                accuracy=correct/mass, log_loss=loss/mass, nontrivial_fraction=nontrivial/mass,
                override=rates('override'), screen_switch=rates('screen_switch'),
                screen_immediate=rates('screen_immediate'),
                sampled_disagreement=1.-sampled/nontrivial if nontrivial else None,
                always_base_accuracy=delegated/nontrivial if nontrivial else None,
                nontrivial_accuracy=hits/nontrivial if nontrivial else None)


def q_report(spec, held, *, draws=2000):
    """The oracle sees the best *sampled* sibling, not its expected return."""
    counts = _check(held, 'q', ('dev', 'test'), spec)
    scorer = Frozen(spec)
    groups, comparisons = set(), defaultdict(list)
    contrasts = []
    oracle, regrets = [], []
    covered, top_covered = Counter(), Counter()
    separated = legal_total = evaluated_total = 0
    predictions = []
    for key, chunk in groupby(held['rows'], lambda r: (r['start'], r['seat'])):
        require(key not in groups, 'noncontiguous intervention siblings')
        groups.add(key)
        batch = list(chunk)
        r = batch[0]
        scores = scorer.infer(r['x'], r['mask'], state=r['state'])
        values = {a['action']: a['score'] for a in batch}
        best = max(values.values())
        legal = [i for i, ok in enumerate(r['mask']) if ok]
        legal_total += len(legal)
        evaluated_total += len(values)
        if len(set(values.values())) > 1:
            separated += 1
        proposals = {h: max(legal, key=lambda k: (scores[h][k], -k)) for h in ('q', 'pi')}
        for head, proposal in proposals.items():
            top_covered[head] += proposal in values
        contrasts.append((key, r['family'], values, r['mask'], scores['q'],
                          dict(base=0, rule=r['expert'], suggested=r['suggested'], policy=proposals['pi'])))
        if 'q_wdl' in scores:
            for child in batch:
                probabilities = scores['q_wdl'][child['action']]
                predictions.append(dict(family=r['family'], probs=[*probabilities, 0.],
                                        target=child['target'], weight=child['weight']))
        top, _ = contrast._first(scores['q'], values)
        actual = fmean(values[k] for k in top)
        oracle.append(dict(family=r['family'], candidate=best, baseline=actual))
        regrets.append(best-actual)
        for name, k in [('base', 0), ('rule', r['expert']), ('suggested', r['suggested']),
                        ('policy', max(values, key=lambda a: (scores['pi'][a], -a)))]:
            if k in values:
                covered[name] += 1
                comparisons[name].append(dict(family=r['family'], candidate=actual, baseline=values[k]))
    diagnosis = contrast.summarize(contrasts, held['audits'], draws=draws)
    return dict(counts=counts, model=digest(spec), dataset=dataset_id(held),
                paired_starts=len(groups), choices_differ=separated, **diagnosis,
                suboptimal_choices=sum(v > 0 for v in regrets),
                sampled_actions=evaluated_total, legal_actions=legal_total, top_covered=dict(top_covered),
                resolved_only=_summarize(predictions) if predictions else None,
                sample_regret=metrics.paired(oracle, draws=draws), covered=dict(covered),
                gain={name: metrics.paired(pairs, draws=draws) for name, pairs in comparisons.items()})
