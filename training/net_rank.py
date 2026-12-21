"""Disjoint, masked production ranking evaluation for AB-Net. No live orders."""
from hashlib import sha256
from itertools import product
import numpy as np

if __name__ != '__main__' or 'panel' not in globals():
    from training.net_data import SIZES, generate, label, load_kernel, report
    from training.net_panel import GROUPS, panel

EXTRA = 16384
DIAGNOSTIC = 128


def probes():
    """Two full-map diagnostic compositions. Castle upgrades are unknown."""
    return np.array([[0, 0, 13, 0, 0, 0, 7, 5, 0, 0, 0, 0],
                     *[[0, 0, 13, 1, 0, 0, 0, 14, *flags, 8]
                       for flags in product((0, 8), repeat=3)]], dtype=np.uint8)


def _keys(x):
    return x.astype(np.int64) @ (16 ** np.arange(12, dtype=np.int64))


def _fresh(rng, used, n, focused):
    rows = 100000
    castle = rng.random((rows, 1)) < (.55 if focused else .75)
    flags = rng.integers(0, 2, (rows, 3)) * castle
    c = rng.integers(1, 16, (rows, 8)) * (rng.random((rows, 8)) < .60)
    if focused:
        # Blend early small armies with massed ranged units and uneven screens.
        c[:rows // 2] = rng.integers(0, 6, (rows // 2, 8))
        c[rows // 2:, [0, 1, 4, 5]] = rng.integers(0, 4, (rows // 2, 4))
        c[rows // 2:, 2] = rng.integers(1, 16, rows // 2)
        c[rows // 2:, 7] = rng.integers(1, 16, rows // 2)
    c[:, [0, 4]] *= castle
    x = np.column_stack((c, flags * 8, castle * 8)).astype(np.uint8)
    x = x[c[:, 4:].sum(axis=1) > 0]
    keys = _keys(x)
    unique, indices = np.unique(keys, return_index=True)
    indices = indices[~np.isin(unique, used, assume_unique=True)]
    if len(indices) < n:
        raise ValueError('not enough new rows')
    return x[rng.permutation(indices)[:n]]


def sets(raw):
    kernel = load_kernel(raw)
    old, _ = generate(raw)
    n = SIZES[0]
    reserved = probes()
    groups = panel(np.vstack((old, reserved)), DIAGNOSTIC)
    slices = {k: np.array(groups[k], dtype=np.uint8) for k in GROUPS}
    used = np.unique(_keys(np.vstack((old, reserved, *slices.values()))))
    rng = np.random.default_rng(650217)
    wide = _fresh(rng, used, 8192, False)
    used = np.concatenate((used, _keys(wide)))
    special = _fresh(rng, used, EXTRA + 8192, True)
    arrays = dict(train=np.vstack((old[:n], special[:EXTRA])),
                  valid=np.vstack((wide[:4096], special[EXTRA:EXTRA+4096])),
                  test=np.vstack((wide[4096:], special[EXTRA+4096:])),
                  old_test=old[-SIZES[2]:], **slices, probes=reserved)
    return {k: (x, label(kernel, x)) for k, x in arrays.items()}


def fingerprint(datasets):
    h = sha256()
    for name, (x, y) in sorted(datasets.items()):
        h.update(name.encode('ascii') + b'\0')
        h.update(len(x).to_bytes(4, 'little'))
        h.update(x.tobytes())
        h.update(y.astype('<i2').tobytes())
    return h.hexdigest()


def quality(scores, x, y):
    """Mean teacher loss across all legal subsets of size >=2 and the range pair.

    Average subsets *within* each observation, so that a Castle observation
    with more candidate subsets does not outweigh an observed Feudal one.
    """
    base = report(scores, x, y)
    ix = np.arange(len(x))
    total, denom = np.zeros(len(x)), np.zeros(len(x))
    for mask in range(1, 16):
        if mask.bit_count() < 2:
            continue
        cols = [i for i in range(4) if (1 << i) & mask]
        valid = (x[:, -1] == 8) | (0 not in cols)
        ranks = np.array(cols)[scores[:, cols].argmax(axis=1)]
        delta = y[:, cols].max(axis=1).astype(np.int64) - y[ix, ranks]
        if mask == 12:
            pair = float(delta.mean())
        total += delta * valid
        denom += valid
    masked = float((total / denom).mean())
    value = (.5 * masked + .25 * pair + .25 * base['regret_bp'])
    return dict(objective=round(value, 6), subsets=round(masked, 6),
                range_pair=round(pair, 6), full=base['regret_bp'], exact=base['exact'],
                n=base['n'])


def promote(before, after):
    """Fixed gate for an engine trial, never a claim about real win rates."""
    a, b = before['test'], after['test']
    return (b['objective'] < a['objective'] and b['subsets'] < a['subsets']
            and b['range_pair'] <= a['range_pair']
            and after['old_test']['full'] <= before['old_test']['full'] + 1.0)
