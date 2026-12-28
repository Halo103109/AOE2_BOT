"""One accepted decision at a time. Only state and mask can reach a network."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import partial
import json
from math import isclose, isfinite
from statistics import fmean

from continuity.source import Prefix, equal
from pi_audit import diagnose, verified
from pi_match import contract as c
from referee_trends import paired
from training.loop import actions, branches, comparison, contrast, data, metrics, predict
from training.loop.protocol import OUTCOMES, digest, recorded, require
from training.open_data import proofs


def _unique(pairs):
    doc = dict(pairs)
    require(len(doc) == len(pairs), 'duplicate specification key')
    return doc


def _profile(evidence, profile):
    """Only the original snapshot text retains the engine's mapping order."""
    try:
        raw = evidence['snapshot']['body']['specification']
        require(isinstance(raw, str), 'missing specification text')
        spec = json.loads(raw, object_pairs_hook=_unique)
        rules, book = spec['rules'], spec['book']
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError('unverifiable profile specification') from exc
    require(isinstance(rules, dict) and rules and isinstance(book, dict) and book,
            'missing or empty profile rules/book')
    require(dict(rules=digest(rules), book=digest(book)) == profile, 'unregistered profile content')
    require(c.ordered_profile(rules, book) == c.ORDERED_PROFILE, 'unregistered profile order')


def _checked_game(dev, job, expected, profile):
    record, game, evidence, stored = dev.game(job)
    equal(record, expected, 'changed reviewed game')
    _profile(evidence, profile)
    return record, game, evidence, stored


def preflight(dev):
    """Check even the last parent before inference. Stream and recheck on use."""
    require(dev.records and len(dev.records) == len(dev.jobs), 'missing reviewed parents')
    # Public one-tick readers have no archive identity. They must pass exactly
    # the same profile checks and cannot claim the retained prefix acceptance.
    prefix = None
    if isinstance(dev, Prefix):
        prefix = digest(dict(dev.origin, parents=dev.records))
        require(prefix == c.ACCEPTANCE['evaluate'], 'unverified dev prefix')
    profile = c.target()['profile']
    for expected, job in zip(dev.records, dev.jobs, strict=True):
        _checked_game(dev, job, expected, profile)
    dev.inputs.check()
    return partial(_evaluate, dev, profile, prefix)


def project(row, previous, match, seat, counter):
    """Bind the visible model input to its parent and its own history, before inference."""
    require(row['source'] == 'sim' and row['split'] == 'dev' and row['forced'] is False
            and type(row['counter']) is int and row['counter'] == counter
            and row['match'] == match and row['seat'] == seat
            and row['id'] == digest([match, seat, row['tick'], counter]), 'foreign decision')
    require((previous is None and counter == 0) or (previous is not None
            and previous['match'] == match and previous['seat'] == seat
            and previous['counter']+1 == counter and previous['tick'] < row['tick']),
            'foreign seat history')
    state = row['state']
    require(all(type(k) is int and 0 <= k < len(actions.PRODUCTION) for k in state['choices']),
            'not a production menu')
    verified._menu(row, previous)
    data._legal(row, 'action')
    data._legal(row, 'expert')
    return dict(state=state, mask=row['mask'])


def forward(view, actor, value, q):
    """Separate native CPU calls. Never pass the actor critic, logits or estimates between heads."""
    import torch
    pi, _ = diagnose._policy(actor, **view)
    v = scores = None
    with torch.inference_mode():
        if value is not None:
            v = value.value_probabilities(value.value_logits([view]), value.temperature)[0]
        if q is not None:
            raw = q.net([view], phase='q')['q'][0].tolist()
            scores = [a if ok else None for a, ok in zip(raw, view['mask'], strict=True)]
    return pi, v, scores


def decision(view, actor, value=None, q=None):
    pi, v, scores = forward(view, actor, value, q)
    mask = view['mask']
    top = predict.policy_choice(dict(pi=pi), mask)
    require((v is None if value is None else predict.valid_probabilities(v, len(OUTCOMES))),
            'invalid V output')
    if q is None:
        require(scores is None, 'unexpected Q output')
    else:
        require(len(scores) == len(mask) and all(
            type(s) in (float, int) and isfinite(s) and 0 <= s <= 1 if ok else s is None
            for s, ok in zip(scores, mask, strict=True)), 'invalid or illegal Q score')
    return dict(view=digest(view), legal=view['state']['choices'], base=0, pi=top,
                distribution=digest(pi), v=v, q=scores)


def intervention(row, point, group, proved, receipt):
    """Estimates, executed labels and missing support are distinct, even at the same tick."""
    first = group[0]
    require(first['parent'] == row['match'] and first['seat'] == row['seat']
            and first['tick'] == row['tick'] and first['family'] == row['family']
            and first['source'] == 'sim-branch' and first['split'] == row['split']
            and first['seed'] == row['seed'] and first['x'] == row['x']
            and digest(dict(state=first['state'], mask=first['mask'])) == point['view'],
            'Q start differs from seat input')
    require(all(r['execution']['schema'] == comparison.EXECUTION and type(r['score']) is not bool
                for r in group), 'missing v3 execution evidence')
    labels, (report,) = branches.paired_labels(group)
    legal, scores = point['legal'], point['q']
    if scores is not None and labels:
        require(receipt is not None and digest([k for k, _ in receipt]) == digest(legal)
                and all(isclose(scores[k], v, rel_tol=1.e-4, abs_tol=1.e-5) for k, v in receipt),
                'Q receipt differs from legal forward scores')
    else:
        require(receipt is None, 'unexpected Q score receipt')
    known = {r['action']: r['score'] for r in labels} if proved else {}
    tried = {r['action'] for r in group}
    status = report['comparison']['status'] if proved else 'unproved'
    menu = []
    for k in legal:
        support = ('measured' if k in known else 'untried' if k not in tried else
                   'refused' if status == 'comparable' else status)
        menu.append(dict(action=k, estimate=None if scores is None else scores[k],
                         support=support, outcome_score=known.get(k)))
    # The same choice minus itself is zero even if neither outcome is known.
    low, high = contrast._against([point['pi']], 0, known)
    ranks = contrast._ordering(scores, known) if scores is not None else []
    return dict(start=first['start'], status=status, menu=menu, pi_minus_base=[low, high],
                differing_pairs=len(ranks), pair_accuracy=fmean(ranks) if ranks else None)


def summary(rows):
    groups = Counter(r['match'] for r in rows)
    multi = [r for r in rows if len(r['legal']) > 1]
    probes = [r for r in rows if r['probe'] is not None]
    informative = [r for r in probes if r['probe']['pair_accuracy'] is not None]

    def paired_delta(items, candidate, baseline):
        if not items:
            return None
        return metrics.paired([dict(family=r['family'], candidate=candidate(r), baseline=baseline(r))
                               for r in items])

    agreement = {}
    for arm in ('base', 'pi'):
        by_family = defaultdict(list)
        for r in multi:
            by_family[r['family']].append(r[arm] == r['teacher'])
        agreement[arm] = fmean(map(fmean, by_family.values())) if by_family else None

    value = [dict(family=r['family'], target=r['target'], weight=1/groups[r['match']], probs=r['v'])
             for r in rows if r['v'] is not None]
    return dict(parents=len(groups), families=len({r['family'] for r in rows}), decisions=len(rows),
                multi=len(multi), teacher_agreement=agreement, changed_from_base=sum(r['pi'] != 0 for r in multi),
                teacher_agreement_delta=paired_delta(multi, lambda r: r['pi'] == r['teacher'],
                                                     lambda r: r['teacher'] == 0),
                value=metrics.outcomes(value) if value else None,
                no_probe=len(rows)-len(probes), starts=len(probes),
                support=Counter(a['support'] for r in probes for a in r['probe']['menu']),
                q_pair_accuracy=paired_delta(informative, lambda r: r['probe']['pair_accuracy'], lambda r: 0.),
                intervention_bounds=[paired_delta(probes, lambda r: r['probe']['pi_minus_base'][i],
                                                  lambda r: 0.) for i in (0, 1)])


def evaluate(dev, actor, value=None, q=None, result=None):
    return preflight(dev)(actor, value, q, result)


def _evaluate(dev, profile, prefix, actor, value, q, result):
    require((q is None) == (result is None), 'missing Q model or result')
    receipts = {} if result is None else {(s['start'], s['seat']): s['menu'] for s in result['scores']}
    require(result is None or len(receipts) == len(result['scores']), 'duplicate Q receipt')
    rows, starts, probes = [], set(), Counter()
    for expected, job in zip(dev.records, dev.jobs, strict=True):
        record, game, evidence, stored = _checked_game(dev, job, expected, profile)
        probes.update(p['status'] for p in evidence['probes'])
        paired.parent(job, game, evidence, hz=job['case']['game']['hz'], period=dev.settings['period'])
        seat, match = job['seat'], record['match']
        mine = (r for r in evidence['decisions'] if r['seat'] == seat)
        forks = {(g[0]['tick'], g[0]['seat']): g for g in stored['q']}
        require(len(forks) == len(stored['q']), 'duplicate probe')
        previous = None
        for i, r in enumerate(mine):
            view = project(r, previous, match, seat, i)
            point = decision(view, actor, value, q)
            previous = r
            group = forks.pop((r['tick'], seat), None)
            probe = None
            if group:
                key = group[0]['start'], seat
                require(key not in starts, 'reused Q start')
                starts.add(key)
                probe = intervention(r, point, group, proofs.FORKS in record['proofs'], receipts.pop(key, None))
            rows.append(dict(point, match=match, seat=seat, family=job['family'], tick=r['tick'], hz=r['hz'],
                             id=r['id'], opponent=job['opponent'], reverse=job['reverse'], teacher=r['action'],
                             target=recorded(game, seat), probe=probe))
        require(previous is not None and not forks, 'missing parent decision or unmatched probe')
    dev.inputs.check()
    require(rows and not receipts, 'missing decisions or unmatched Q scores')
    strata = {name: summary([r for r in rows if r['opponent'] == name]) for name in c.OPPONENTS}
    sides = {name: summary([r for r in rows if r['reverse'] is reverse])
             for name, reverse in (('forward', False), ('reverse', True))}
    return dict(status='DIAGNOSTIC_ONLY', profile_order=c.ORDERED_PROFILE, predictions=digest(rows),
                parent_source='verified-archive' if prefix else 'synthetic-fixture', prefix=prefix,
                total=summary(rows), by_opponent=strata, by_side=sides, planned_probes=probes,
                q_dev_receipt=digest(result['dev']) if result else None,
                probes=[{k: r[k] for k in ('id', 'family', 'seat', 'tick', 'pi', 'probe')}
                        for r in rows if r['probe']]), rows
