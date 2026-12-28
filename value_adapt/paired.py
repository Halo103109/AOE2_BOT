"""Strict, family-paired comparison of two calibrated V heads on the same dev stream."""
from __future__ import annotations

from math import isclose, isfinite

from training.loop import evaluation, metrics
from training.loop.predict import valid_probabilities
from training.loop.protocol import OUTCOMES, digest, fingerprint, require

SEED, DRAWS = 17, 2000
ARMS = ('warm', 'cold')
LOSSES = ('brier', 'log_loss')


def predictions(warm, cold, dev):
    """Pin the complete input row, not just its family or outcome, before discarding features."""
    require(dev['task'] == 'value' and dev['split'] == 'dev', 'expected value dev')
    streams = [evaluation._predict(model, dev) for model in (warm, cold)]
    rows = []
    for expected, (a, x), (b, y) in zip(dev['rows'], *streams, strict=True):
        key = digest(expected)
        require(key == digest(a) == digest(b), 'different dev rows or order')
        rows.append(dict(row=key, warm=x['v'], cold=y['v'], **{
            k: expected[k] for k in ('id', 'match', 'seat', 'tick', 'family', 'target', 'weight')}))
    require(len(rows) == len(dev['rows']), 'incomplete dev predictions')
    return rows


def summarize(rows, scores):
    """Reconstruct both native losses and their paired intervals from portable evidence."""
    seen, decisions, parents = set(), set(), {}
    pairs = {k: [] for k in LOSSES}
    series = {arm: [] for arm in ARMS}
    for row in rows:
        decision = row['match'], row['seat'], row['tick']
        require(all(fingerprint(row[k]) for k in ('row', 'match', 'id'))
                and type(row['seat']) is int and row['seat'] > 0
                and type(row['tick']) is int and row['tick'] >= 0
                and decision not in decisions and row['id'] not in seen, 'duplicate or invalid dev decision')
        seen.add(row['id'])
        decisions.add(decision)
        family, label, w = row['family'], row['target'], row['weight']
        require(parents.setdefault(row['match'], (family, label, row['seat'])) == (family, label, row['seat'])
                and label in OUTCOMES and type(w) in (int, float) and isfinite(w) and w > 0,
                'inconsistent dev parent or weight')
        losses = {}
        for arm in ARMS:
            require(valid_probabilities(row[arm], len(OUTCOMES)), 'invalid dev probabilities')
            series[arm].append(dict(family=family, target=label, weight=w, probs=row[arm]))
            losses[arm] = evaluation._loss(row[arm], label)
        for metric in LOSSES:
            pairs[metric].append(dict(family=family, weight=w, candidate=losses['cold'][metric],
                                      baseline=losses['warm'][metric]))
    for arm in ARMS:
        require(digest(evaluation._summarize(series[arm])) == digest(scores[arm]),
                'paired rows disagree with '+arm+' dev scores')
    report = {}
    for metric, items in pairs.items():
        result = metrics.paired(items, seed=SEED, draws=DRAWS)
        require(isclose(result['delta'], scores['cold'][metric]-scores['warm'][metric], abs_tol=1.e-9),
                'inconsistent paired loss')
        report[metric] = result
    return dict(schema='ab.value-adapt.paired.v1', formal_admission=False, split='dev',
                direction='cold-minus-warm', unit='opening-family', seed=SEED, draws=DRAWS,
                rows=digest([r['row'] for r in rows]), predictions=digest(rows), parents=len(parents),
                **report)
