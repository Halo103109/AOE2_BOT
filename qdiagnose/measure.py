"""One fixed CPU Q head. Only accepted natural siblings enter losses and ordering."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from math import fsum, isclose, isfinite, log
from statistics import fmean

from qprefix import evidence, scoring
from training.loop import comparison, contrast, data
from training.loop.protocol import OUTCOMES, digest, require

from . import coverage

TERMS = ('absolute_mse', 'relative_mse', 'wdl_ce', 'total')


def _align(train, groups):
    """Keep original menus even when data.dataset emits zero rows for a whole start."""
    require(train['split'] == 'train' and train['task'] == 'q' and train['rows'], 'need nonempty Q train')
    rebuilt = data.dataset('q', episodes=groups, reference=train['reference'], engine=train['engine'],
                           salt=train['salt'], split='train')
    require(digest(rebuilt) == digest(train), 'different training branches')
    seen = set()
    for group in groups:
        r = group[0]
        require(r['start'] not in seen, 'repeated intervention start')
        seen.add(r['start'])
        data._features(r)
        for k in ('expert', 'suggested'):
            data._legal(r, k)
        for arm in group:
            evidence._execution(arm)
    rows = defaultdict(list)
    for row in train['rows']:
        rows[row['start'], row['seat']].append(row)
    return rows


def ranking(scores, values):
    """Expose all natural gaps. Only unequal outcomes vote, using the native tie convention."""
    pairs = []
    marks = contrast._ordering(scores, values)
    votes = iter(marks)
    for a, b in combinations(sorted(values), 2):
        target, gap = values[a]-values[b], scores[a]-scores[b]
        pairs.append(dict(actions=[a, b], score_gap=target, q_gap=gap,
                          margin=(gap if target > 0 else -gap) if target else None,
                          credit=next(votes) if target else None))
    margins = [p['margin'] for p in pairs if p['margin'] is not None]
    first = contrast._first(scores, values)[0] if values else []
    return dict(pairs=pairs, correct=marks.count(1.), wrong=marks.count(0.), tied=marks.count(.5),
                equal_outcome=len(pairs)-len(marks), accuracy=fmean(marks) if marks else None,
                mean_margin=fmean(margins) if margins else None,
                mean_abs_gap=fmean(map(abs, margins)) if margins else None,
                labelled_regret=max(values.values())-fmean(values[k] for k in first) if first else None,
                tied_regret=max(values.values())-fmean(values.values()) if values else None)


def _terms(rows, out):
    """Mirror Networks.objective('q') for one complete set of labelled siblings."""
    import torch
    from torch.nn import functional as F

    actions = [r['action'] for r in rows]
    q = out['q'][0]
    pred = q[actions]
    logits = out['q_logits'][0, actions]
    target = torch.tensor([r['score'] for r in rows], dtype=torch.float32)
    relative = torch.tensor([r['relative_score'] for r in rows], dtype=torch.float32)
    labels = torch.tensor([OUTCOMES[:3].index(r['target']) for r in rows])
    pick = torch.zeros_like(q, dtype=torch.bool)
    pick[actions] = True
    center = (q*pick).sum()/pick.sum()

    def parts(absolute, centered, ce):
        return dict(absolute_mse=absolute.tolist(), relative_mse=centered.tolist(), wdl_ce=ce.tolist(),
                    total=(absolute+centered+ce).tolist())

    actual = parts((pred-target).square(), (pred-center-relative).square(),
                   F.cross_entropy(logits, labels, reduction='none'))
    # Replace every sibling distribution with the same group mean, retaining calibration.
    # logsumexp also works when probabilities would underflow in float32.
    tied_logp = torch.logsumexp(logits.log_softmax(-1), dim=0)-log(len(rows))
    tied = parts((center-target).square(), relative.square(), -tied_logp[labels])
    wdl = logits.softmax(-1).tolist()
    return [dict(action=r['action'], target=r['target'], score=r['score'], weight=r['weight'],
                 relative_score=r['relative_score'], q=pred[i].item(), relative_q=(pred[i]-center).item(),
                 wdl=wdl[i], loss={k: actual[k][i] for k in TERMS}, tied_loss={k: tied[k][i] for k in TERMS})
            for i, r in enumerate(rows)]


def _start(audit, group, rows, net):
    row = group[0]
    out = net.outputs([row], phase='q')
    scores = out['q'][0].tolist()
    require(all(isfinite(v) and 0 <= v <= 1 for v in scores), 'invalid Q score')
    values = {r['action']: r['score'] for r in rows}
    require(set(values) == set(comparison.labelled(audit)), 'wrong labelled actions')
    labels = _terms(rows, out) if rows else []
    native = net.objective('q', rows).item() if rows else None
    if rows:
        require(isclose(native, fmean(r['loss']['total']*r['weight'] for r in labels),
                        rel_tol=2.e-6, abs_tol=2.e-6), 'Q objective decomposition differs')
    return dict(parent=audit['match'], tick=audit['tick'], start=audit['start'], seat=audit['seat'],
                family=audit['family'], verdict=comparison.status(audit), turn=audit['comparison']['turn'],
                menu=coverage.menu(audit, row, scores, net.intervention.encode),
                labels=labels, native_objective=native, ranking=ranking(scores, values))


def _loss(rows, field, denominator):
    return {k: fsum(r['weight']*r[field][k] for r in rows)/denominator for k in TERMS}


def _mean(values):
    known = [x for x in values if x is not None]
    return fmean(known) if known else None


def _averages(families):
    def loss(key):
        eligible = [r[key] for r in families if r[key] is not None]
        return {k: fmean(r[k] for r in eligible) for k in TERMS} if eligible else None

    accuracy = _mean(r['accuracy'] for r in families)
    return dict(loss=loss('loss'), tied_loss=loss('tied_loss'), accuracy=accuracy,
                ranking_status='MEASURED' if accuracy is not None else 'INDETERMINATE',
                tied_accuracy=.5 if accuracy is not None else None,
                **{k: _mean(r[k] for r in families)
                   for k in ('mean_margin', 'mean_abs_gap', 'labelled_regret', 'tied_regret')})


def aggregate(starts, families):
    """Average pairs inside a start, starts inside an opening, then openings equally."""
    grouped = {family: [] for family in families}
    for s in starts:
        grouped[s['family']].append(s)
    labels = [r for s in starts for r in s['labels']]
    require(labels, 'no training labels')
    raw = Counter(correct=0, wrong=0, tied=0, equal_outcome=0)
    results, accuracy = {}, {}
    for family, batch in grouped.items():
        stats = [s['ranking'] for s in batch]
        counts = {k: sum(r[k] for r in stats) for k in raw}
        raw.update(counts)
        rows = [r for s in batch for r in s['labels']]
        weight = fsum(r['weight'] for r in rows)
        votes = [r['accuracy'] for r in stats if r['accuracy'] is not None]
        if votes:
            accuracy[family] = votes
        results[family] = dict(starts=len(batch), informative_starts=len(votes), raw=counts,
                               ranking_status='MEASURED' if votes else 'INDETERMINATE',
                               labels=len(rows), loss_mass=weight/len(labels),
                               contribution=_loss(rows, 'loss', len(labels)),
                               loss=_loss(rows, 'loss', weight) if rows else None,
                               tied_loss=_loss(rows, 'tied_loss', weight) if rows else None,
                               **{k: _mean(r[k] for r in stats) for k in
                                  ('accuracy', 'mean_margin', 'mean_abs_gap', 'labelled_regret', 'tied_regret')})
    for family, result in results.items():
        result['accuracy_contribution'] = result['accuracy']/len(accuracy) if family in accuracy else None
    summary = _averages(list(results.values()))
    summary['native_objective'] = fsum(s['native_objective']*len(s['labels']) for s in starts
                                       if s['labels'])/len(labels)
    require(isclose(summary['loss']['total'], summary['native_objective'], abs_tol=2.e-6, rel_tol=2.e-6),
            'family weighting differs from objective')
    without = {name: _averages([v for k, v in results.items() if k != name]) for name in results}
    return dict(family_weighted=summary, raw=dict(raw), per_family=results, fixed_without_family=without,
                pair_accuracy_sensitivity=scoring._sensitivity(accuracy), informative_families=len(accuracy),
                informative_starts=sum(map(len, accuracy.values())), tolerance=contrast.TIE,
                ranking_status=summary['ranking_status'],
                sensitivity_status='MEASURED' if len(accuracy) > 1 else 'INDETERMINATE')


def fixed(train, groups, net, *, families=None):
    """Internal measurement on validated training inputs. No checkpoint or dev selection here."""
    import torch

    rows = _align(train, groups)
    if families is None:
        families = sorted({a['family'] for a in train['audits']})
    require(not net.training and not any(p.requires_grad or p.device.type != 'cpu' for p in net.parameters()),
            'expected a frozen CPU model')
    with torch.inference_mode():
        starts = [_start(a, g, rows[a['start'], a['seat']], net)
                  for a, g in zip(train['audits'], groups, strict=True)]
    return dict(starts=starts, diagnostics=aggregate(starts, families), coverage=coverage.summarize(starts, families))
