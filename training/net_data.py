"""Four-line contact proxy and deterministic, disjoint model inputs for AB-Net."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

KERNEL_SHA256 = '39ab8eb654c03aa5e4504ef58d74a916ff6969fcd82823906935d68705f21d6c'
SIZES = (65536, 8192, 8192)
KEYS = ('train', 'validation', 'test')
SEED = 644081
NAMES = ('knight', 'spearman', 'archer', 'skirmisher')
INPUTS = tuple(side + '_' + name for side in ('own', 'enemy') for name in NAMES) + (
    'pikeman', 'crossbowman', 'elite_skirmisher', 'castle')
BASE = np.array([0, 4, 5, 6])
UP = np.arange(4)


def load_kernel(raw):
    if sha256(raw.replace(b'\r\n', b'\n')).hexdigest() != KERNEL_SHA256:
        raise ValueError('unexpected contact model')
    return json.loads(raw)


def exchange(kernel):
    """Value dealt relative to value received in one equal-budget contact.

    Returns attacker by defender. Assume full contact, no attrition inside the
    volley. This is a decision surrogate, not the independent 0.6.10 simulator.
    """
    prices = np.array([sum(row['cost']) for row in kernel['roster']], dtype=np.float64)
    hp = np.array([row['hp'] for row in kernel['roster']], dtype=np.float64)
    damage = sum(np.array(row) for row in kernel['events'].values())
    dealt = damage * (prices / hp)[None, :] / prices[:, None]
    return dealt / (dealt + dealt.T), prices


def scenarios():
    """No repeated observation even across splits. Canonical order before mixing."""
    rng = np.random.default_rng(SEED)
    n = 220000
    castle = rng.integers(0, 4, (n, 1)) > 0
    upgrades = rng.integers(0, 2, (n, 3)) * castle
    counts = rng.integers(1, 16, (n, 8)) * (rng.integers(0, 10, (n, 8)) < 6)
    counts[:, [0, 4]] *= castle
    xs = np.concatenate((counts, upgrades * 8, castle * 8), axis=1).astype(np.uint8)
    xs = np.unique(xs[counts[:, 4:].sum(axis=1) > 0], axis=0)
    if len(xs) < sum(SIZES):
        raise ValueError('insufficient distinct observations')
    return xs[rng.permutation(len(xs))[:sum(SIZES)]]


def label(kernel, xs):
    """Rate a marginal reinforcement against an uncertain enemy tech level.

    Compare the base and upgraded hypotheses in Castle Age. Existing friendly
    coverage reduces the uncovered value of that opposing line. No orders, map
    positions, game recordings, or internal opponent state are inputs.
    """
    efficiency, cost = exchange(kernel)
    own, seen = xs[:, :4].astype(float), xs[:, 4:8].astype(float)
    ready = np.column_stack((np.ones(len(xs)), xs[:, 8:11])).astype(bool)
    actual = np.where(ready, UP, BASE)
    value = own * cost[actual]
    age = xs[:, -1].astype(bool)
    score = np.zeros_like(own)
    for hypothesis in (BASE, UP):
        enemy = np.where(age[:, None], hypothesis, BASE)
        effective = efficiency[actual[:, :, None], enemy[:, None, :]]
        threat = seen * cost[enemy]
        coverage = (effective * value[:, :, None]).sum(axis=1)
        # Weight the risk relative to a balanced exchange (0.5 per resource).
        residual = threat / (1.0 + 2.0 * coverage / np.maximum(1., threat))
        residual /= residual.sum(axis=1, keepdims=True)
        score += (effective * residual[:, None, :]).sum(axis=2) * 0.5
    return np.rint(score * 10000).astype('<i2')


def generate(raw):
    kernel = load_kernel(raw)
    xs = scenarios()
    ys = label(kernel, xs)
    return xs, ys


def digest(xs, ys):
    return sha256(xs.tobytes() + ys.astype('<i2').tobytes()).hexdigest()


def report(scores, xs, ys):
    """Mask Feudal knights. Compare both the full choice and all legal pairs."""
    if scores.shape != ys.shape or not np.isfinite(scores).all():
        raise ValueError('invalid scores')
    legal = np.ones(ys.shape, dtype=bool)
    legal[:, 0] = xs[:, -1] > 0
    rank = np.where(legal, scores, -np.inf).argmax(axis=1)
    best = np.where(legal, ys, -np.inf).argmax(axis=1)
    delta = ys[np.arange(len(ys)), best] - ys[np.arange(len(ys)), rank]
    i, j = np.triu_indices(4, k=1)
    gaps = ys[:, i] - ys[:, j]
    valid = legal[:, i] & (gaps != 0)
    agree = ((scores[:, i] >= scores[:, j]) == (gaps > 0))
    strong = valid & (abs(gaps) >= 500)
    return dict(n=len(xs), exact=int((best == rank).sum()), optimal=int((delta == 0).sum()),
                regret_bp=round(float(delta.mean()), 4),
                pairs=int(valid.sum()), pairs_right=int(agree[valid].sum()),
                clear_pairs=int(strong.sum()), clear_right=int(agree[strong].sum()),
                teacher_counts=np.bincount(best, minlength=4).tolist(),
                model_counts=np.bincount(rank, minlength=4).tolist())


def baseline(xs, ys):
    """Predict from a least-squares linear fit to the same training examples."""
    x = np.column_stack((xs, np.ones(len(xs))))
    n = SIZES[0]
    return x @ np.linalg.lstsq(x[:n], ys[:n], rcond=None)[0]


def archive(folder, raw):
    folder = Path(folder)
    xs, ys = generate(raw)
    folder.mkdir(exist_ok=True, parents=True)
    for key, x, y in zip(KEYS, np.split(xs, np.cumsum(SIZES)[:-1]), np.split(ys, np.cumsum(SIZES)[:-1])):
        path = folder / (key + '.npz')
        if not path.exists():
            np.savez_compressed(path, x=x, y=y)
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved['x'], x) or not np.array_equal(saved['y'], y):
                raise ValueError('data conflict')
    return digest(xs, ys)
