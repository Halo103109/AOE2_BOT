"""Independent evaluation of calibrated V, paired Q and legal policy imitation."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from math import fsum, log, isfinite
from itertools import groupby
from statistics import fmean

from . import comparison, contrast, data, metrics, policy_baseline, response, value_strata
from .branches import (audit_claims, audit_gap, audit_identity, conflicts,
                       execution_group, intervention_conflicts)
from .observation import FIELDS
from .predict import Frozen, policy_choice, softmax, valid_probabilities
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


def calibrate(spec, calibration):
    """Choose a single V temperature. Never use development/test/league outcomes."""
    counts = _check(calibration, 'value', ('calibration',), spec)
    require(counts['source'] == 'sim' and spec['temperature'] == 1.,
            'calibrate only raw V once on simulation')
    # Score the original reference logits, not log(clamped probabilities).
    # Both scorer architectures expose the same temperature operation used by
    # their deployed infer/many path (including structured tensor precision).
    scorer = Frozen(spec)
    terms = {t: [] for t in TEMPERATURES}
    invalid = set()
    n = 0
    for batch in batches(calibration['rows'], 128):
        logits = scorer.value_logits(batch)
        n += len(batch)
        for t in TEMPERATURES:
            if t in invalid:
                continue
            preds = scorer.value_probabilities(logits, t)
            if (len(preds) != len(batch) or not all(
                    valid_probabilities(p, len(OUTCOMES)) for p in preds)):
                # In particular, finite float32 logits can overflow when
                # divided by a small temperature. Never let the log-loss
                # floor turn NaN into an apparently usable candidate.
                require(t != 1., 'invalid probability distribution at raw V temperature')
                invalid.add(t)
                continue
            terms[t].append(fsum(r['weight']*_loss(p, r['target'])['log_loss']
                                 for r, p in zip(batch, preds, strict=True)))
    require(n > 0, 'empty calibration data')
    losses = {t: fsum(parts)/n for t, parts in terms.items() if t not in invalid}
    require(1. in losses and all(isfinite(v) for v in losses.values()), 'invalid calibration loss')
    values = [(losses[t], abs(t-1.), t) for t in losses]
    best, _, temperature = min(values)
    new = deepcopy(spec)
    new['temperature'] = temperature
    return new, dict(set=dataset_id(calibration), original=digest(spec), families=counts['families'],
                     before=losses[1.], after=best, temperature=temperature,
                     selected_from=list(TEMPERATURES), invalid_temperatures=sorted(invalid),
                     boundary='lower' if temperature == TEMPERATURES[0] else
                     'upper' if temperature == TEMPERATURES[-1] else None)


def check_cached_temperature(spec, calibration, temperature):
    """Validate an already frozen temperature, without selecting or fitting it again."""
    counts = _check(calibration, 'value', ('calibration',), spec)
    require(counts['source'] == 'sim' and spec['temperature'] == 1.
            and temperature in TEMPERATURES, 'invalid cached raw V calibration')
    scorer = Frozen(spec)
    for batch in batches(calibration['rows'], 128):
        logits = scorer.value_logits(batch)
        for t in dict.fromkeys((1., temperature)):
            preds = scorer.value_probabilities(logits, t)
            require(len(preds) == len(batch) and all(
                valid_probabilities(p, len(OUTCOMES)) for p in preds),
                'invalid probability distribution at cached V temperature')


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
        minute = 60*r['x'][-len(FIELDS)+FIELDS.index('minutes')]
        phase = 'early' if minute < 15 else 'mid' if minute < 30 else 'late'
        points.append(dict(series['v'][-1], match=r['match'], seat=r['seat'],
                           tick=r['tick'], phase=phase, gains={
            name+'_'+kind: score-losses['v'][kind] for name in ('prior', 'logistic')
            for kind, score in losses[name].items()}))
        strata[phase].append(series['v'][-1])
    gain = {k: metrics.paired(rows, draws=draws) for k, rows in pairs.items()}
    return dict(counts=counts, model=digest(spec), dataset=dataset_id(held), baseline=digest(ref),
                scores={k: _summarize(v) for k, v in series.items()}, gain=gain,
                beats_both=all(g['low'] > 0 for g in gain.values()),
                by_phase={k: _summarize(v) for k, v in strata.items()},
                strata=value_strata.report(points, held, games, known=known, draws=draws))


def policy_report(spec, held, *, controls=None):
    counts = _check(held, 'clone', ('dev', 'test'), spec)
    vectors = _predict(spec, held)
    compare = policy_baseline.Comparison(controls, held, spec) if controls is not None else None
    mass = correct = loss = nontrivial = hits = delegated = sampled = 0.
    strata = defaultdict(Counter)
    families = defaultdict(set)
    for r, z in vectors:
        w, k = r['weight'], r['expert']
        top = policy_choice(z, r['mask'])
        pi = z['pi']
        if compare is not None:
            compare.add(r, top)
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
                nontrivial_accuracy=hits/nontrivial if nontrivial else None,
                menu_comparison=compare.report() if compare is not None else
                dict(status='unavailable', reason='no frozen training control', paid_production=None,
                     terminal_return=None))


COVERAGE = ('starts', 'legal', 'attempted', 'natural', 'unresolved', 'contradictory',
            'censored_groups', 'rejected_groups', 'refused_groups', 'unverified_groups', 'labels',
            'legacy_labels')
GROUPS = ('censored_groups', 'rejected_groups', 'refused_groups', 'unverified_groups')
EXECUTION_COUNTS = ('observed_groups', 'unknown_groups', 'observed_attempts',
                    'attempts_with_accepted_orders', 'attempts_with_payments', 'attempts_with_line_payments',
                    'submitted_commands', 'accepted_commands', 'rejected_commands',
                    'paid_train_research', 'paid_lines', 'accepted_difference_groups',
                    'no_accepted_difference_groups', 'production_groups', 'nonproduction_groups',
                    'production_payment_difference_groups', 'production_no_payment_difference_groups',
                    'production_line_payment_difference_groups', 'production_no_line_payment_difference_groups')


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

    Labels exist only where all siblings ended and at least two were executed
    differently, so counting them hides censored and repeated trials. A refused group
    ended without a provable comparison. An unverified group lacks the evidence to
    tell, and legacy_labels are the rows its old data set still holds.

    Counts cover the auditable starts. A share is None as soon as a start in its
    scope is unknown. legal and attempted count (start, action) pairs, families
    counts independent openings. Reads audits only, never a model.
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
    point_clashes = intervention_conflicts([dict(a, parent=a['match']) for a in identities])
    point_aliases = {(t['start'], t['seat']) for _, _, batch in point_clashes for t in batch}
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
        if reason is None and (a['start'], a['seat']) in point_aliases:
            # Keep the raw audit count but do not count two verified starts
            # or two sets of attempts under different names for one choice.
            reason = 'conflicting-intervention-identity'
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
    present = {(reason, identity): batch for reason, identity, batch in clashes}
    # Merge the identity-only aliases into any already reported receipt
    # conflict; a third alias may have no attempts and still be a real
    # conflicting start. Keep complete attempt details when available.
    for reason, identity, batch in point_clashes:
        key = reason, identity
        if key not in present:
            clashes.append((reason, identity, batch))
            present[key] = batch
        else:
            seen = {(t['start'], t['seat']) for t in present[key]}
            present[key].extend(t for t in batch if (t['start'], t['seat']) not in seen)
    rejected = {(t['start'], t['seat']) for _, _, batch in clashes for t in batch}
    aliases = {t['family'] for reason, _, batch in clashes if reason in
               ('different-opening-for-one-recording', 'different-start-for-one-intervention')
               for t in batch}

    total, actions, families = Counter(), defaultdict(Counter), defaultdict(Counter)
    execution = Counter(unknown_groups=len(gaps))
    openings = defaultdict(lambda: defaultdict(set))
    for a in known:
        family, tried = a['family'], {t['action']: t['target'] for t in a['attempts']}
        bad = (a['start'], a['seat']) in rejected
        observed = execution_group(a['attempts'], a['tick']) if not bad else {'status': 'unknown'}
        if observed['status'] == 'complete':
            execution['observed_groups'] += 1
            execution['accepted_difference_groups' if observed['accepted_variants'] > 1
                      else 'no_accepted_difference_groups'] += 1
            if observed['production']:
                execution['production_groups'] += 1
                execution['production_payment_difference_groups' if observed['paid_variants'] > 1
                          else 'production_no_payment_difference_groups'] += 1
                execution['production_line_payment_difference_groups' if observed['line_paid_variants'] > 1
                          else 'production_no_line_payment_difference_groups'] += 1
            else:
                execution['nonproduction_groups'] += 1
            for t in a['attempts']:
                e = t['execution']
                execution.update(observed_attempts=1, attempts_with_accepted_orders=int(e['accepted'] > 0),
                                 attempts_with_payments=int(e['paid'] > 0),
                                 attempts_with_line_payments=int(e['line_paid'] > 0),
                                 submitted_commands=e['submitted'], accepted_commands=e['accepted'],
                                 rejected_commands=e['rejected'], paid_train_research=e['paid'],
                                 paid_lines=e['line_paid'])
        else:
            execution['unknown_groups'] += 1
        lost = a['censored'] and not bad
        verdict, kept = comparison.status(a), comparison.labelled(a)
        usable = not bad and not lost
        group = dict(starts=1, censored_groups=int(lost), rejected_groups=int(bad),
                     refused_groups=int(usable and verdict in ('refused', 'undecided')),
                     unverified_groups=int(usable and verdict == 'unverified'))
        total.update(group)
        families[family].update(group)
        for k in a['legal']:
            point = dict(legal=1)
            if k in tried:
                ending = 'contradictory' if bad else 'unresolved' if tried[k] == 'unresolved' else 'natural'
                point.update({'attempted': 1, ending: 1, 'labels': int(not bad and k in kept),
                              'legacy_labels': int(usable and 'comparison' not in a)})
                actions[k].update({n: group[n] for n in GROUPS})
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
    return dict(schema='ab.loop.coverage.v2', split=split, status=status,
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
                execution=dict(status='missing' if audits is None else 'empty' if not audits else
                               'partial' if execution['unknown_groups'] else 'complete',
                               **{k: None if audits is None else execution[k] for k in EXECUTION_COUNTS}),
                consistency=dict(
                    status=('conflict' if clashes else 'unknown' if gaps or not known else 'consistent'),
                    trials=len(trials), unverified_trials=recorded-len(trials),
                    recordings=len({t['final'] for t in trials}),
                    contradictory_starts=len(rejected),
                    conflicts=[dict(reason=reason, final=final, trials=[
                        {k: t.get(k) for k in ('start', 'seat', 'action', 'target', 'stop', 'family', 'seed', 'split')}
                        for t in batch])
                        for reason, final, batch in clashes]))


def q_report(spec, held, *, draws=2000, games=None):
    """The oracle sees the best *sampled* sibling, not its expected return.

    games are the summaries behind an in-memory set. A sharded one reads its own.
    Test data must also lie beside the train and dev data it is independent of.
    """
    from . import integrity
    counts = _check(held, 'q', ('dev', 'test'), spec)
    integrity.admit(held, games)
    if held['split'] == 'test':
        integrity.check_final(held)
    require(not counts['unverified'], 'interventions without proof of an executed difference')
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
