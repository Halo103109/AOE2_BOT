"""Does Q tell legal actions apart? Diagnostic only, never a reward or a release gate.

The caller supplies an already validated dev or test Q dataset. Only starts whose
simulated siblings ended differently can show discrimination. Scores within TIE of
each other are the same score, so noise and action numbering never pick a winner.
"""
from __future__ import annotations

from itertools import combinations, groupby
from math import isfinite
from statistics import fmean

from . import comparison, metrics
from .predict import Frozen
from .protocol import require

TIE = 1.e-6


def _first(scores, legal):
    """Every legal action that shares first place on the full menu."""
    q = {k: scores[k] for k in legal}
    require(all(v is not None and isfinite(v) for v in q.values()), 'unscored legal action')
    best = max(q.values())
    return [k for k in legal if best-q[k] <= TIE], q


def _over_uniform(first, legal, values):
    """Gain over a uniform draw from the simulated siblings.

    A menu tied throughout is that uniform draw, so it earns exactly nothing.
    An unplayed first choice counts as a loss. Its result is unknown.
    """
    if len(first) == len(legal):
        return 0.
    return fmean(values.get(k, 0.) for k in first)-fmean(values.values())


def _ordering(q, values):
    """Correct share of sibling pairs with different endings. A tied pair is a coin flip."""
    marks = []
    for a, b in combinations(sorted(values), 2):
        if values[a] == values[b]:
            continue
        gap = q[a]-q[b]
        marks.append(.5 if abs(gap) <= TIE else float((gap > 0) == (values[a] > values[b])))
    return marks


def _against(first, other, values):
    """Bound the first choice minus another action, averaged over tied first choices."""
    low = fmean(0. if k == other else values.get(k, 0.)-values.get(other, 1.) for k in first)
    high = fmean(0. if k == other else values.get(k, 1.)-values.get(other, 0.) for k in first)
    return low, high


def report(spec, held, *, draws=2000):
    """Summarize by opening family. No usable contrast yields None, never a zero gain.

    uniform_gain   first choice minus a uniform draw, informative starts only
    pair_accuracy  share of differing sibling pairs in the right order, same starts
    menu_gain      full-menu bounds against base and rule, over every start. A start
                   without labels, unresolved or refused as a comparison, has no
                   scored state and spans [-1, 1]
    """
    scorer = Frozen(spec)
    def records():
        for key, chunk in groupby(held['rows'], lambda r: (r['start'], r['seat'])):
            batch = list(chunk)
            r = batch[0]
            values = {row['action']: row['score'] for row in batch}
            require(len(values) == len(batch), 'duplicate intervention')
            scores = scorer.infer(r['x'], r['mask'], state=r['state'])
            yield key, r['family'], values, r['mask'], scores['q'], dict(base=0, rule=r['expert'])
    return summarize(records(), held['audits'], draws=draws)


def summarize(records, audits, *, draws):
    """The full evaluator can reuse its predictions without decoding another shard."""
    seen, informed = set(), set()
    gains, orders = [], []
    menu = dict(base=[], rule=[])
    informative = pairs = tied_pairs = tied_first = untested_first = 0
    for key, family, values, mask, predictions, controls in records:
        require(key not in seen, 'noncontiguous intervention siblings')
        seen.add(key)
        require(len(values) >= 2 and all(v is not None for v in values.values()),
                'incomplete intervention')
        legal = [k for k, ok in enumerate(mask) if ok]
        first, q = _first(predictions, legal)
        tied_first += len(first) > 1
        untested_first += not any(k in values for k in first)
        for name, other in controls.items():
            menu.setdefault(name, []).append((family, *_against(first, other, values)))
        if len(set(values.values())) < 2:
            continue
        informative += 1
        informed.add(family)
        gains.append(dict(family=family, candidate=_over_uniform(first, legal, values), baseline=0.))
        marks = _ordering(q, values)
        pairs += len(marks)
        tied_pairs += marks.count(.5)
        orders.append(dict(family=family, candidate=fmean(marks), baseline=0.))

    # Rows hold complete groups only. Without the audits, unresolved starts
    # would silently leave the conservative bounds.
    def scored(a):
        return bool(comparison.labelled(a)) if 'comparison' in a else not a['censored']
    complete = {(a['start'], a['seat']) for a in audits if scored(a)}
    require(complete == seen, 'rows and intervention audits disagree')
    unscored = [a['family'] for a in audits if not scored(a)]
    unresolved = sum(a['censored'] for a in audits)
    for bounds in menu.values():
        bounds.extend((family, -1., 1.) for family in unscored)

    def interval(rows):
        return metrics.paired(rows, draws=draws) if rows else None

    def side(bounds, column):
        return interval([dict(family=b[0], candidate=b[column], baseline=0.) for b in bounds])

    return dict(schema='ab.loop.contrast.v1', tolerance=TIE,
                starts=len(seen)+len(unscored), unresolved_starts=unresolved,
                refused_starts=len(unscored)-unresolved,
                informative_starts=informative, informative_families=len(informed),
                tied_first=tied_first, untested_first=untested_first,
                pairs=pairs, tied_pairs=tied_pairs,
                uniform_gain=interval(gains), pair_accuracy=interval(orders),
                menu_gain={name: dict(pessimistic=side(bounds, 1), optimistic=side(bounds, 2))
                           for name, bounds in menu.items()})
