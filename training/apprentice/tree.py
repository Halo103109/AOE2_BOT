"""Shallow deterministic imitation tree: an interpretable static baseline.

Fit one model per topic on training rows only.  A row is a dict with exactly
topic, group, x (feature name -> plain int), legal (distinct ordered actions)
and label (one of legal).  Neither group nor legal is ever a split input.

Correlation inside a group: every group weighs 1 in total (each of its n rows
1/n) and min_leaf counts distinct groups on each side of a split.  So row
order and fully duplicating a group leave the model unchanged.

A split sends x[feature] <= threshold left; thresholds are observed integer
values, never midpoints.  It must strictly raise the exact (rational) Gini
score; ties go to the smaller feature name, then the smaller threshold.  A
node is a leaf when pure, at max_depth, when all values tie, or when no split
keeps min_leaf groups per side, so a model has < 2**(max_depth+1) nodes.
Leaves rank seen actions by support (descending, then name); predict returns
the first legal one, and legal[0] when none is supported (unseen classes,
changed legal sets).  predict runs check again whenever the model's repr
changes.  Row keys are reserved feature names; excluding ids, maps, seeds,
seats and action labels from x is the caller's job.
"""
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from math import lcm

KIND = 'apprentice-tree'
VERSION = 1
ROW = {'topic', 'group', 'x', 'legal', 'label'}
RESERVED = ROW
DEPTH_CAP = 10
MODEL = {'kind', 'version', 'topic', 'features', 'max_depth', 'min_leaf', 'groups', 'nodes'}
_CHECKED = {}  # repr of recently checked models; repr keeps int/bool/float and list/tuple apart


def _text(v):
    return isinstance(v, str) and v != ''


def _int(v):
    return type(v) is int


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _features(x, features):
    _need(isinstance(x, dict) and x and all(_text(k) and _int(v) for k, v in x.items()),
          'x must map feature names to plain ints')
    _need(not RESERVED & x.keys(), 'reserved feature name')
    _need(x.keys() == set(features), 'feature set differs within the topic')


def _legal(legal):
    _need(isinstance(legal, list) and legal and all(map(_text, legal))
          and len(set(legal)) == len(legal), 'legal must list distinct action strings')


def fit(rows, *, max_depth=5, min_leaf=4):
    """Return a JSON-serialisable tree for the rows of a single topic."""
    _need(_int(max_depth) and 0 <= max_depth <= DEPTH_CAP and _int(min_leaf) and min_leaf >= 1,
          'invalid tree budget')
    _need(isinstance(rows, list) and rows, 'need a non-empty list of rows')
    _need(isinstance(rows[0], dict) and isinstance(rows[0].get('x'), dict), 'malformed row')
    features = sorted(rows[0]['x'])
    for r in rows:
        _need(isinstance(r, dict) and r.keys() == ROW, 'row needs exactly five keys')
        _need(_text(r['topic']) and _text(r['group']), 'topic and group must be non-empty strings')
        _need(r['topic'] == rows[0]['topic'], 'fit one topic at a time')
        _features(r['x'], features)
        _legal(r['legal'])
        _need(r['label'] in r['legal'], 'label must be legal')
    size = Counter(r['group'] for r in rows)
    unit = lcm(*size.values())
    gid = {g: i for i, g in enumerate(sorted(size))}
    nodes = []

    def grow(items, depth):
        totals = Counter()
        for _, a, w, _ in items:
            totals[a] += w
        at = len(nodes)
        nodes.append(None)
        best = None
        if depth < max_depth and len(totals) > 1:
            best = _split(items, features, totals, min_leaf)
        if best is None:
            nodes[at] = {'support': [[a, str(Fraction(w, unit))] for a, w in
                                     sorted(totals.items(), key=lambda t: (-t[1], t[0]))]}
            return
        f, t = best
        nodes[at] = {'feature': f, 'threshold': t, 'left': at + 1}
        grow([i for i in items if i[0][f] <= t], depth + 1)
        nodes[at]['right'] = len(nodes)
        grow([i for i in items if i[0][f] > t], depth + 1)

    grow([(r['x'], r['label'], unit // size[r['group']], gid[r['group']]) for r in rows], 0)
    return {'kind': KIND, 'version': VERSION, 'topic': rows[0]['topic'], 'features': features,
            'max_depth': max_depth, 'min_leaf': min_leaf, 'groups': len(size), 'nodes': nodes}


def _split(items, features, totals, min_leaf):
    whole = sum(totals.values())
    square = sum(c * c for c in totals.values())
    best, score = None, Fraction(square, whole)
    for f in features:
        order = sorted(items, key=lambda i: i[0][f])
        low, high = {}, {}
        for x, _, _, g in order:
            low.setdefault(g, x[f])
            high[g] = x[f]
        low, high = sorted(low.values()), sorted(high.values())
        left, sl, sr, wl = Counter(), 0, square, 0
        for k, (x, a, w, _) in enumerate(order):
            c, r = left[a], totals[a] - left[a]
            sl += 2 * c * w + w * w
            sr += w * w - 2 * r * w
            left[a] = c + w
            wl += w
            v = x[f]
            if k + 1 == len(order) or order[k + 1][0][f] == v:
                continue
            if bisect_right(low, v) < min_leaf or len(high) - bisect_right(high, v) < min_leaf:
                continue
            s = Fraction(sl, wl) + Fraction(sr, whole - wl)
            if s > score:
                best, score = (f, v), s
    return best


def _weight(text):
    try:
        w = Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise ValueError('malformed model') from None
    _need(w > 0 and str(w) == text, 'malformed model')
    return w


def check(model):
    """Raise ValueError unless model is a well-formed tree from fit; return it."""
    def need(ok):
        _need(ok, 'malformed model')

    need(isinstance(model, dict) and model.keys() == MODEL)
    need(model['kind'] == KIND and _int(model['version']) and model['version'] == VERSION
         and _text(model['topic']))
    features, depth, nodes = model['features'], model['max_depth'], model['nodes']
    need(isinstance(features, list) and features and all(map(_text, features))
         and features == sorted(set(features)) and not RESERVED & set(features))
    need(_int(depth) and 0 <= depth <= DEPTH_CAP and _int(model['min_leaf'])
         and model['min_leaf'] >= 1 and _int(model['groups']) and model['groups'] >= 1)
    need(isinstance(nodes, list) and 0 < len(nodes) < 2 ** (depth + 1))
    total = Fraction(0)

    def walk(i, level):
        nonlocal total
        need(i < len(nodes) and isinstance(nodes[i], dict))
        n = nodes[i]
        if n.keys() == {'support'}:
            s = n['support']
            need(isinstance(s, list) and s and all(
                isinstance(e, list) and len(e) == 2 and _text(e[0]) and isinstance(e[1], str)
                for e in s))
            ranked = [(_weight(w), a) for a, w in s]
            need(len({a for _, a in ranked}) == len(ranked)
                 and ranked == sorted(ranked, key=lambda t: (-t[0], t[1])))
            total += sum(w for w, _ in ranked)
            return i + 1
        need(n.keys() == {'feature', 'threshold', 'left', 'right'} and _text(n['feature'])
             and n['feature'] in features and _int(n['threshold']) and level < depth
             and _int(n['left']) and n['left'] == i + 1 and _int(n['right']))
        end = walk(i + 1, level + 1)
        need(n['right'] == end)
        return walk(end, level + 1)

    need(walk(0, 0) == len(nodes) and total == model['groups'])
    return model


def predict(model, x, legal):
    """Return the best-supported legal action at x's leaf, else legal[0]."""
    key = repr(model)
    if key not in _CHECKED:
        check(model)
        if len(_CHECKED) >= 16:
            _CHECKED.pop(next(iter(_CHECKED)))
        _CHECKED[key] = True
    _features(x, model['features'])
    _legal(legal)
    nodes, i = model['nodes'], 0
    while 'support' not in nodes[i]:
        n = nodes[i]
        i = n['left'] if x[n['feature']] <= n['threshold'] else n['right']
    allowed = set(legal)
    return next((a for a, _ in nodes[i]['support'] if a in allowed), legal[0])
