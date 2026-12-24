"""Scaling and context vocabularies, frozen from natural training matches only.

The vocabulary comes first and decides which frames a model may answer. Numbers are then summarized
over the answered training frames alone, so a refused frame cannot move an input, a range or a fit.

Both views share one specification and one tensor shape. The snapshot view masks
every trend column, so the two models differ in information and nothing else.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from training.loop.protocol import require

from .contract import NATURAL, window, weights

VIEWS = ('snapshot', 'history')
MARGIN = .5         # tolerated beyond the training range, as a share of it; clipped and reported after that
MIN_CATEGORY = 2    # a value fitted on one opening family would identify that family


def _scale(x, mask, w):
    """Family-weighted mean and deviation of observed entries, both seats pooled."""
    w = w.reshape(-1, *[1]*(x.ndim-1))*mask
    axes = tuple(i for i in range(x.ndim) if i != 2)
    mass = w.sum(axes)
    seen = mass > 0
    safe = np.where(seen, mass, 1.)
    shape = [1, 1, -1]+[1]*(x.ndim-3)
    mean = (w*x).sum(axes)/safe
    std = np.sqrt((w*(x-mean.reshape(shape))**2).sum(axes)/safe)
    low, high = (np.where(seen, f(np.where(mask > 0, x, fill), axes, initial=fill), 0.)
                 for f, fill in ((np.min, np.inf), (np.max, -np.inf)))
    return dict(mean=mean.tolist(), std=std.tolist(), low=low.tolist(), high=high.tolist(), seen=seen.tolist())


def _vocabulary(train, keep, min_category):
    """Context values that at least min_category opening families of the kept frames share."""
    seen = dict(shared=defaultdict(set), own=defaultdict(set))
    for i in np.flatnonzero(keep):
        for group, entries in (('shared', (train.shared[i],)), ('own', train.own[i])):
            for entry in entries:
                for k, v in entry.items():
                    seen[group][k, v].add(train.meta[i]['family'])
    return {group: [[k, sorted(v for (f, v), fam in seen[group].items() if f == k and len(fam) >= min_category)]
                    for k in fields]
            for group, fields in (('shared', train.fields.shared), ('own', train.fields.own))}


def _unknown(vocab, examples):
    """Per frame, the context fields whose value is not in the vocabulary. Numbers play no part."""
    known = {group: {k: set(values) for k, values in vocab[group]} for group in ('shared', 'own')}
    # A field absent throughout training stays absent here too.
    return [[f'{group}.{k}' for group, entries in (('shared', (shared,)), ('own', own)) for entry in entries
             for k, values in known[group].items() if (k in entry or values) and entry.get(k) not in values]
            for shared, own in zip(examples.shared, examples.own)]


def _supported(train, min_category):
    """(vocabulary, kept frames), narrowed until every value is backed by enough families that are themselves kept.

    One pass is not enough: a value could owe its place to frames refused for another reason, and the
    model would then answer for a value it was hardly or never fitted on.
    """
    keep = np.ones(len(train), bool)
    while True:
        vocab = _vocabulary(train, keep, min_category)
        left = keep & np.array([not fields for fields in _unknown(vocab, train)], bool)
        if (left == keep).all():
            return vocab, keep
        keep = left


def fit_spec(train, exclude=(), min_category=MIN_CATEGORY):
    """Freeze the vocabulary, then scale by the frames it supports. With none, no number counts as seen."""
    require(len(train) and bool((train.target >= 0).all()) and {r['split'] for r in train.meta} == {'train'},
            'scaling needs natural training frames only')
    names, channels = train.manifest.names, train.manifest.channels
    require(set(exclude) <= set(names), 'excluded feature is not in the package')
    vocab, keep = _supported(train, min_category)
    train = train.take(keep)
    w = weights(train.meta)
    return dict(names=list(names), channels=list(channels),
                trend=[window(n) is not None for n in names], excluded=[n in exclude for n in names],
                grid_trend=[window(n) is not None for n in channels],
                values=_scale(train.values.astype(float), train.mask, w),
                grid=_scale(train.grid.astype(float), train.grid_mask, w), vocab=vocab)


def sizes(spec):
    """(scalars, channels, shared one-hot, own one-hot)."""
    return (len(spec['names']), len(spec['channels']),
            *(sum(len(v) for _, v in spec['vocab'][g]) for g in ('shared', 'own')))


def history_support(spec):
    """Windows that were actually observed in training."""
    return sorted({window(n) for n, t, s in zip(spec['names'], spec['trend'], spec['values']['seen']) if t and s})


def _onehot(entry, vocab):
    return [float(entry.get(k) == v) for k, values in vocab for v in values]


def _standard(x, mask, scale, hidden):
    """(scaled values, mask, far) where far marks observed numbers beyond the training range."""
    shape = [1, 1, -1]+[1]*(x.ndim-3)
    mean, std, low, high = (np.array(scale[k]).reshape(shape) for k in ('mean', 'std', 'low', 'high'))
    size = np.maximum(1., np.abs(mean))
    slack = MARGIN*(high-low)+1.e-3*size
    mask = mask*(np.array(scale['seen']) & ~np.array(hidden)).reshape(shape)
    far = (mask > 0) & ((x < low-slack) | (x > high+slack))
    z = (np.clip(x, low-slack, high+slack)-mean)/np.where(std > 1.e-6*size, std, 1.)
    # A placeholder under mask 0 never reaches the model.
    return np.where(mask > 0, z, 0.).astype(np.float32), mask.astype(np.float32), far


def _hidden(spec, view):
    """Columns this view may not read: (scalars, channels). Excluded ones are hidden from both views."""
    snapshot = view == 'snapshot'
    return ([e or t and snapshot for e, t in zip(spec['excluded'], spec['trend'])],
            [t and snapshot for t in spec['grid_trend']])


def encode(spec, examples, view):
    require(view in VIEWS, 'unknown view')
    require(list(examples.manifest.names) == spec['names'] and list(examples.manifest.channels) == spec['channels'],
            'feature list differs from the model')
    hidden = _hidden(spec, view)
    values, mask, _ = _standard(examples.values, examples.mask, spec['values'], hidden[0])
    grid, grid_mask, _ = _standard(examples.grid, examples.grid_mask, spec['grid'], hidden[1])
    n = len(examples)
    _, _, s, p = sizes(spec)
    shared = np.array([_onehot(e, spec['vocab']['shared']) for e in examples.shared], np.float32).reshape(n, s)
    own = np.array([[_onehot(e, spec['vocab']['own']) for e in pair] for pair in examples.own],
                   np.float32).reshape(n, 2, p)
    return dict(values=values, mask=mask, grid=grid, grid_mask=grid_mask, shared=shared, own=own)


def novelty(spec, examples, view):
    """Per frame: context the model cannot read, and observed numbers outside its training range."""
    out = [dict(unsupported=fields, unusual=[]) for fields in _unknown(spec['vocab'], examples)]
    for x, m, scale, hidden, names in (
            (examples.values, examples.mask, spec['values'], _hidden(spec, view)[0], spec['names']),
            (examples.grid, examples.grid_mask, spec['grid'], _hidden(spec, view)[1], spec['channels'])):
        far = _standard(x, m, scale, hidden)[2]
        shape = [1, 1, -1]+[1]*(x.ndim-3)
        unseen = (m > 0) & ~(np.array(scale['seen']) | np.array(hidden)).reshape(shape)
        bad = (far | unseen).any(axis=tuple(i for i in range(x.ndim) if i not in (0, 2)))
        for i, j in zip(*np.nonzero(bad)):
            out[i]['unusual'].append(names[j])
    return [{k: sorted(set(v)) for k, v in r.items()} for r in out]


REFUSED = 'unsupported'


def support(spec, examples, view):
    """(status, reasons) per frame. The only place that decides whether a model may answer.

    ok            context and numbers were seen in training
    out-of-range  answered, but some number lies outside the training range
    unsupported   refused, some context value (policy, map, rule, ...) was not learned
    """
    rows = novelty(spec, examples, view)
    return ([REFUSED if r['unsupported'] else 'out-of-range' if r['unusual'] else 'ok' for r in rows],
            [r['unsupported'] or r['unusual'] for r in rows])


def scope(spec):
    """Context values a model may be asked about. Anything else is refused."""
    return {f'{g}.{k}': list(values) for g in ('shared', 'own') for k, values in spec['vocab'][g]}


def prior(train):
    """Class shares with one vote per opening. Neither seat is favoured."""
    w = weights(train.meta)
    families = len({r['family'] for r in train.meta})
    draw = (float(w[train.target == NATURAL.index('draw')].sum())*families+1)/(families+3)
    return [(1-draw)/2, draw, (1-draw)/2]
