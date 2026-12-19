"""Compact production actor. Inputs are threshold facts available to a PER adapter."""
import json
from pathlib import Path
import numpy as np

from training.campaign import COUNTER, HP, NAMES, WAIT

# Column order matters for the integer rule compiler. No episode clock, exact
# enemy HP, private opponent queue or future gathering is used at inference.
TESTS = [(name, cut) for name, cuts in (
    ('food', (60, 100, 160, 210, 300)), ('wood', (35, 60, 120, 230, 350)),
    ('gold', (45, 75, 90, 130, 165, 220))) for cut in cuts]
TESTS += [(field+'_'+name, count) for field in ('own', 'seen')
          for name in NAMES for count in (1, 3, 6)]
TESTS += [('ready_'+name, 1) for name in NAMES[1:]]
COLUMNS = ['food', 'wood', 'gold'] + [k+'_'+name for k in ('own', 'seen') for name in NAMES]
COLUMNS += ['ready_'+name for name in NAMES[1:]]
INDEX = np.array([COLUMNS.index(key) for key, _ in TESTS])
THRESHOLDS = np.array([n for _, n in TESTS])
LABELS = ['bias'] + [f'{k}>={n}' for k, n in TESTS]
ACTIONS = NAMES + ['wait']
SCALE = 1024


def warm_start():
    """Use the old counter table at deployment-compatible observation thresholds."""
    w = np.zeros((len(LABELS), len(ACTIONS)))
    w[0, 0] = .8
    w[0, WAIT] = -1
    for i, name in enumerate(NAMES):
        for n, value in ((1, 1.4), (3, 1.), (6, .6)):
            w[LABELS.index(f'seen_{name}>={n}'), COUNTER[i]] = value
        if i:
            w[LABELS.index('ready_'+name+'>=1'), i] = .8
    return w


def facts(env):
    return np.column_stack((np.floor(env.stock), np.ceil(env.hp/HP),
                            env.last_seen, env.tech[:, 1:])).astype(np.int32)


def encode(observed):
    z = observed[:, INDEX] >= THRESHOLDS
    return np.column_stack((np.ones(len(observed), dtype=bool), z))


def quantize(weights):
    if weights.shape != (len(LABELS), len(ACTIONS)) or not np.isfinite(weights).all():
        raise ValueError('bad weight matrix')
    scaled = np.rint(weights * SCALE)
    if np.abs(scaled).sum(axis=0).max() >= 2**30:
        raise ValueError('scores could overflow a signed goal')
    return scaled.astype(np.int32)


def pick(observed, mask, w):
    scores = encode(observed) @ w
    return np.where(mask, scores, -np.inf).argmax(axis=1)


def actor(w):
    def choose(env):
        return pick(facts(env), env.legal(), w)
    return choose


def from_file(path):
    spec = json.loads(Path(path).read_text())
    if spec['features'] != LABELS or spec['actions'] != ACTIONS or spec['scale'] != SCALE:
        raise ValueError('unknown production layout')
    w = np.array(spec['weights'], dtype=float)
    quantize(w)
    return w
