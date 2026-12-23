"""Independent evaluation of calibrated V, paired Q and legal policy imitation."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from math import log, isfinite
from itertools import groupby
from statistics import fmean

from . import contrast, data, metrics, response, value_strata
from .branches import audit_claims, audit_gap, audit_identity, conflicts
from .observation import FIELDS
from .predict import Frozen, softmax
from .shards import batches, dataset_id
from .protocol import OUTCOMES, digest, fingerprint, require
from .splits import PARTITIONS, RESERVED_SEEDS, partition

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


COVERAGE = ('starts', 'legal', 'attempted', 'natural', 'unresolved', 'contradictory',
            'censored_groups', 'rejected_groups', 'labels')


def _opening_disagreements(audits):
    """Mirror the existing opening/seed/parent uniqueness rules in diagnostics."""
    by = defaultdict(set)
    for a in audits:
        origin = (a['family'], a['seed'], a['split'])
        for k in ('family', 'seed', 'match'):
            by[k, a[k]].add(origin)
    return set().union(*(v for v in by.values() if len(v) > 1))


def q_coverage(audits, split, *, salt=None):
    """What was really tried in one partition, from every intervention audit.

    Labels exist only where all siblings ended, so counting them hides censored
    trials. Counts cover the auditable starts. A share is None as soon as a start
    in its scope is unknown. legal and attempted count (start, action) pairs,
    families counts independent openings. Reads audits only, never a model.
    attempted = natural + unresolved + contradictory.
    """
    require(split in PARTITIONS, 'unknown partition')
    if audits is not None:
        # Consume one-shot iterators only once. A malformed container is an
        # unknown audit, not an empty successful history.
        try:
            audits = [None] if isinstance(audits, (dict, str, bytes)) else list(audits)
        except TypeError:
            audits = [None]
    known, gaps, seen = [], [], set()
    identities = [a for a in audits or () if audit_identity(a, split=split, salt=salt)]
    changed = _opening_disagreements(identities)
    trials, recorded = [], 0
    for a in audits or ():
        if not isinstance(a, dict):
            gaps.append(('no-identity', None))
            continue
        require(a.get('split') not in PARTITIONS or a['split'] == split, 'mixed partitions')
        if fingerprint(a.get('start')) and type(a.get('seat')) is int and a['seat'] > 0:
            key = (a['start'], a['seat'])
            require(key not in seen, 'duplicate intervention audit')
            seen.add(key)
        if isinstance(a.get('attempts'), list):
            recorded += len(a['attempts'])
        claims = audit_claims(a, split=split, salt=salt)
        trials.extend(claims)
        reason = audit_gap(a, split=split, salt=salt)
        if reason is None and (a['family'], a['seed'], a['split']) in changed:
            reason = 'conflicting-opening-identity'
        if reason:
            family = a.get('family')
            gaps.append((reason, family if isinstance(family, str) and family.strip()
                         and '\0' not in family and type(a.get('seed')) is int
                         and a['seed'] >= 0 and a['seed'] not in RESERVED_SEEDS
                         and (salt is None or partition(family, salt) == split) else None))
        else:
            known.append(a)
    # A partial group may still have individually valid branch receipts.
    clashes = conflicts(trials)
    rejected = {(t['start'], t['seat']) for _, _, batch in clashes for t in batch}
    aliases = {t['family'] for reason, _, batch in clashes if reason == 'different-opening-for-one-recording'
               for t in batch}

    total, actions, families = Counter(), defaultdict(Counter), defaultdict(Counter)
    openings = defaultdict(lambda: defaultdict(set))
    for a in known:
        family, tried = a['family'], {t['action']: t['target'] for t in a['attempts']}
        bad = (a['start'], a['seat']) in rejected
        lost = a['censored'] and not bad
        group = dict(starts=1, censored_groups=int(lost), rejected_groups=int(bad))
        total.update(group)
        families[family].update(group)
        for k in a['legal']:
            point = dict(legal=1)
            if k in tried:
                ending = 'contradictory' if bad else 'unresolved' if tried[k] == 'unresolved' else 'natural'
                point.update({'attempted': 1, ending: 1, 'labels': int(not bad and not lost)})
                actions[k].update({n: group[n] for n in ('censored_groups', 'rejected_groups')})
            actions[k].update(point, starts=1)
            total.update(point)
            families[family].update(point)
            for name in ('legal', 'attempted', 'labels'):
                if point.get(name):
                    openings[k][name].add(family)

    unknown = {f for _, f in gaps} | aliases
    # A start of unknown origin could belong to any opening.
    lone = None in unknown

    def row(counts, complete):
        if audits is None:
            return dict.fromkeys((*COVERAGE, 'attempted_share'))
        share = counts['attempted']/counts['legal'] if complete and counts['legal'] else None
        return dict({k: counts[k] for k in COVERAGE}, attempted_share=share)

    by_family = {f: row(families[f], not lone and f not in unknown)
                 for f in sorted(set(families) | (unknown-{None}))}
    shares = [r['attempted_share'] for r in by_family.values()]
    status = ('missing' if audits is None else 'empty' if not audits else
              'partial' if gaps else 'complete')
    return dict(schema='ab.loop.coverage.v1', split=split, status=status,
                recorded_starts=None if audits is None else len(known)+len(gaps),
                unknown_starts=None if audits is None else len(gaps),
                unknown_reasons=dict(sorted(Counter(r for r, _ in gaps).items())),
                total=dict(row(total, not gaps and not aliases),
                           families=None if audits is None or aliases or changed else len(families),
                           labeled_families=None if audits is None or aliases or changed else
                           sum(c['labels'] > 0 for c in families.values()),
                           # Each opening once, however many starts it produced.
                           opening_mean_share=fmean(shares) if shares and None not in shares else None),
                actions={str(k): dict(row(c, not gaps and not aliases),
                                      **{n+'_families': None if aliases or changed else len(openings[k][n])
                                                           for n in ('legal', 'attempted', 'labels')})
                         for k, c in sorted(actions.items())},
                families=by_family,
                consistency=dict(
                    status=('conflict' if clashes else 'unknown' if gaps or not known else 'consistent'),
                    trials=len(trials), unverified_trials=recorded-len(trials),
                    recordings=len({t['final'] for t in trials}),
                    contradictory_starts=len(rejected),
                    conflicts=[dict(reason=reason, final=final, trials=[
                        {k: t.get(k) for k in ('start', 'seat', 'action', 'target', 'stop', 'family', 'seed', 'split')}
                        for t in batch])
                        for reason, final, batch in clashes]))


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
    coverage = q_coverage(held['audits'], held['split'], salt=held['salt'])
    require(coverage['status'] == 'complete' and coverage['total']['labels'] == evaluated_total,
            'labels and intervention audits disagree')
    return dict(counts=counts, model=digest(spec), dataset=dataset_id(held),
                paired_starts=len(groups), choices_differ=separated, **diagnosis,
                suboptimal_choices=sum(v > 0 for v in regrets),
                # These two describe labeled starts. coverage describes every recorded start.
                sampled_actions=evaluated_total, legal_actions=legal_total, coverage=coverage,
                top_covered=dict(top_covered),
                resolved_only=_summarize(predictions) if predictions else None,
                sample_regret=metrics.paired(oracle, draws=draws), covered=dict(covered),
                gain={name: metrics.paired(pairs, draws=draws) for name, pairs in comparisons.items()})
