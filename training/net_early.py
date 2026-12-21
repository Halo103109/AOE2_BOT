"""Feudal order timing, using only information available at native production time."""
import struct

import numpy as np

if __name__ != '__main__' or 'early_impact' not in globals():
    from training.net_budget import DIVISORS, SAMPLES
    from training.net_choice import digest, score_policy
    from training.net_early_budget import early_economics, early_impact

EARLY_SIZE = {'train': 3072, 'valid': 768, 'test': 1024}
EARLY_ROW = struct.Struct('<7B4i')
# Extra seconds and lost completions have separate prices only during selection.
# Validation always uses the original two resources per second.
EARLY_PENALTIES = ((2, 0), (4, 0), (8, 0), (12, 0), (20, 0), (30, 0), (50, 0),
                   (2, 125), (2, 250), (6, 250), (8, 500), (16, 500))
EARLY_IDLE = .25
EARLY_FEWER = .01


def early_serialize(rows):
    """Reduce each group to the observable formation and four paired margins, never true counts."""
    if len(rows) % 4:
        raise ValueError('expected four seeds per group')
    raw = bytearray()
    for i in range(0, len(rows), 4):
        quartet = rows[i:i+4]
        c = quartet[0]['case']
        if (len({r['case']['seed'] for r in quartet}) != 4
                or any(dict(r['case'], seed=c['seed']) != c for r in quartet)):
            raise ValueError('unaligned quartet')
        raw.extend(EARLY_ROW.pack(*c['own'], *c['known'], int(c['noisy']),
                                  *(round(r['paired']*100000) for r in quartet)))
    return bytes(raw)


def early_panel(rows, split):
    """Generate 32 resource contexts per formation. No hidden state in the 12 MLP inputs."""
    visible = rows[:, :6]
    a, b, aa, ss, p, c = visible.T
    if (len(set(map(tuple, visible))) != len(rows)
            or (a < 4).any() or (2*b >= a).any() or (ss < 2).any()
            or (visible < 0).any() or (visible > 15).any()
            or (p > 6).any() or (c > 6).any() or (p*c).any() or (rows[:, 6] > 1).any()
            or (np.abs(rows[:, 7:]) > 5000*100000).any()):
        raise ValueError('invalid visible roster or outcome')
    stock, income, workers = early_economics(len(visible), split)
    econ = early_impact(stock, income)
    combat = np.repeat(rows[:, 7:].mean(axis=1)/100000, SAMPLES)
    difference = combat + 2*(econ['future'] - econ['idle'])
    x = np.minimum(15, np.column_stack((np.repeat(visible, SAMPLES, axis=0),
                                         stock//DIVISORS, workers))).astype(np.int64)
    y = np.column_stack((combat, econ['future'], econ['idle'], econ['fewer'], difference,
                         econ['worst'], econ['immediate'], econ['first_shortfall']))
    return dict(x=x, targets=y, stock=stock, workers=workers, income=income,
                gate=stock[:, 0] >= 69, noisy=np.repeat(rows[:, 6] == 1, SAMPLES),
                paired=rows[:, 7:].copy())


def early_decode(raw, split):
    if split not in EARLY_SIZE or len(raw) != EARLY_SIZE[split]*EARLY_ROW.size:
        raise ValueError('unexpected early partition')
    return early_panel(np.array(list(EARLY_ROW.iter_unpack(raw)), dtype=np.int64), split)


def early_labels(panel):
    return panel['targets'][:, :4] / [100., 10., 10., 1.]


def early_fold(state, penalty):
    """Combine four predicted causes into one score and zero reference for the original order."""
    if penalty not in EARLY_PENALTIES:
        raise ValueError('unknown safety trade-off')
    w, b, v, c = [np.asarray(z, dtype=np.float64) for z in state]
    weights = np.array([1., .2, -.1*penalty[0], -.01*penalty[1]])

    def combine(z):
        a = np.zeros_like(z)
        a[3] = weights @ z
        return a
    return w, b, combine(v), combine(c)


def early_pick(model, panel):
    return panel['gate'] & (score_policy(model, panel['x'])[:, 3] > 0)


def early_controls(panel):
    g = panel['gate']
    return dict(archer=np.zeros_like(g), unrestricted=np.ones_like(g), reserve=g,
                gatherers=g & (panel['workers'][:, 0] >= 7))


def early_rank(pick, panel):
    y = panel['targets']
    idle = float(np.mean(pick*y[:, 2]))
    fewer = float(np.mean(pick*y[:, 3]))
    pure = np.all(panel['x'][:, 4:6] == 0, axis=1)
    combat = float(np.mean(pick[pure]*y[pure, 0]))
    violation = (max(0., idle-EARLY_IDLE) + 25*max(0., fewer-EARLY_FEWER)
                 + max(0., -2.-combat)/2)
    return violation, -float(np.mean(pick*y[:, 4])), idle, fewer, int(pick.sum())
