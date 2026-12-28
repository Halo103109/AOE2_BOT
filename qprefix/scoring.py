"""Compare full legal menus on dev. The random, untrained policy head is never a control."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import groupby
from math import isfinite
from statistics import fmean

from training.loop import contrast, metrics, predict
from training.loop.protocol import digest, require


def _groups(dev):
    require(dev['task'] == 'q' and dev['split'] == 'dev', 'Q dev required')
    for key, rows in groupby(dev['rows'], lambda r: (r['start'], r['seat'])):
        yield key, list(rows)


def predictions(model, dev, *, device='cpu'):
    """One entry per comparable start. Retain every legal score, never export weights."""
    if device == 'cpu':
        scorer = predict.Frozen(model)
    else:
        from training.loop.rich import StructuredScorer
        scorer = StructuredScorer(model, device=device)
    out = []
    for (start, seat), rows in _groups(dev):
        r = rows[0]
        scores = scorer.infer(r['x'], r['mask'], state=r['state'])['q']
        require(len(scores) == len(r['mask']), 'Q prediction width')
        out.append(dict(start=start, seat=seat,
                        menu=[[k, scores[k]] for k, ok in enumerate(r['mask']) if ok]))
    return out


def _sensitivity(accuracy):
    means = {name: fmean(rows) for name, rows in sorted(accuracy.items())}
    without = {name: fmean(v for other, v in means.items() if name != other)
               for name in means} if len(means) > 1 else None
    return dict(per_family=means, leave_one_family_out=without)


def compare(dev, forecasts, draws):
    """Can also be recomputed with no model, optimizer or Torch installation."""
    records, regret, differing = [], [], []
    accuracy = defaultdict(list)
    complete = partial = uncovered = 0
    tops = Counter(labelled=0, untried=0, refused=0)
    tried = {(a['start'], a['seat']): {t['action'] for t in a['attempts']} for a in dev['audits']}
    for (key, rows), entry in zip(_groups(dev), forecasts, strict=True):
        r = rows[0]
        legal = [k for k, ok in enumerate(r['mask']) if ok]
        require(set(entry) == {'start', 'seat', 'menu'} and digest([entry['start'], entry['seat']]) == digest(key)
                and digest([k for k, _ in entry['menu']]) == digest(legal), 'different start or legal menu')
        scores = dict(entry['menu'])
        require(all(type(v) in (float, int) and isfinite(v) and 0 <= v <= 1 for v in scores.values()),
                'invalid Q score')
        values = {arm['action']: arm['score'] for arm in rows}
        controls = dict(base=0, rule=r['expert'], suggested=r['suggested'])
        require(set(controls.values()) <= set(legal), 'illegal dev control')
        records.append((key, r['family'], values, r['mask'], scores, controls))

        # A tie partly outside the measured set is neither a covered choice
        # nor a known loss. Full-menu bounds below retain that uncertainty.
        first, _ = contrast._first(scores, legal)
        tops.update('labelled' if k in values else 'refused' if k in tried[key] else 'untried' for k in first)
        known = sum(k in values for k in first)
        complete += known == len(first)
        partial += 0 < known < len(first)
        uncovered += known == 0
        sampled, _ = contrast._first(scores, values)
        row = dict(family=r['family'], candidate=max(values.values()),
                   baseline=fmean(values[k] for k in sampled))
        regret.append(row)
        ordering = contrast._ordering(scores, values)
        if ordering:
            accuracy[r['family']].append(fmean(ordering))
            differing.append(row)

    # Native contrast includes all unscored starts as [-1, 1] in the control
    # bounds and gives half credit for tied unequal pairs. The sampled oracle
    # is reported separately and never fills in an unmeasured legal action.
    report = contrast.summarize(records, dev['audits'], draws=draws)
    require(report['informative_starts'] == len(differing) > 0, 'no dev contrasts')
    return dict(report, sampled_regret=metrics.paired(regret, draws=draws),
                informative_regret=metrics.paired(differing, draws=draws),
                top_actions=dict(tops),
                top_label_coverage=dict(all=complete, some=partial, none=uncovered,
                                        unscored=len(dev['audits'])-len(records)),
                pair_accuracy_sensitivity=_sensitivity(accuracy))
