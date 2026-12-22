"""Minimal Colab payload for one-step, full-feedback simulated decisions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

# Only simulated group, binary baseline, the 12 pre-action inputs and paired exchange.
# Integer half-resource units cover 1v1 and per-teammate 2v2 losses exactly.
EXAMPLE = struct.Struct('<IB12Bi')
ALLOWED = {'train': range(751000, 751640), 'valid': range(752000, 752160)}


def compact(rows, split):
    if split not in ALLOWED or not rows:
        raise ValueError('empty split or test data in training package')
    out = []
    prev = None
    for row in rows:
        seed, tick = int(row['group']), row['tick']
        if (seed not in ALLOWED[split] or row['split'] != split or not row['comparable']
                or type(row['rule']) is not bool or type(tick) is not int
                or (prev is not None and prev >= (seed, tick))
                or type(row['gain']) not in (int, float) or not np.isfinite(row['gain'])
                or int(row['gain']*2) != row['gain']*2
                or len(row['x']) != 12 or any(type(n) is not int or not 0 <= n <= 15 for n in row['x'])):
            raise ValueError('invalid simulated example')
        prev = (seed, tick)
        out.append(EXAMPLE.pack(seed, int(row['rule']), *row['x'], int(2*row['gain'])))
    return b''.join(out)


def unpack(data, split):
    if not data or len(data) % EXAMPLE.size or split not in ALLOWED:
        raise ValueError('invalid training panel')
    records = np.asarray(list(EXAMPLE.iter_unpack(data)), dtype=np.int64)
    group, rule, x, gain2 = records[:, 0], records[:, 1], records[:, 2:14], records[:, -1]
    sizes = Counter(group.tolist())
    if (np.any(x > 15) or np.any(rule > 1) or np.any(np.diff(group) < 0)
            or max(sizes.values()) > 4 or any(i not in ALLOWED[split] for i in sizes)):
        raise ValueError('out of range, split leakage or repeated group')
    # 12 is divisible by every permitted group size (1,2,3,4).
    weights = np.asarray([12//sizes[i] for i in group], dtype=np.int64)
    return dict(x=x, gain2=gain2, weight=weights, rule=rule,
                groups=len(sizes), fingerprint=sha256(data).hexdigest())


def checksum(panels):
    if set(panels) != {'train', 'valid'}:
        raise ValueError('only train/valid permitted')
    return sha256(''.join(panels[k]['fingerprint'] for k in ('train', 'valid')).encode()).hexdigest()


def orders(model, panel):
    w, b, v, c = (np.asarray(model[k], dtype=np.int64) for k in ('w1', 'b1', 'w2', 'b2'))
    scores = np.maximum(0, panel['x'] @ w.T + b) @ v.T + c
    return scores[:, 3] > scores[:, 2]


def selection(model, panel):
    """Minimize negative gain vs the fixed rule. Then minimize changes and switches."""
    pred = orders(model, panel)
    delta = pred.astype(np.int64)-panel['rule']
    return (-int((delta * panel['weight'] * panel['gain2']).sum()),
            int((np.abs(delta) * panel['weight']).sum()),
            int((pred * panel['weight']).sum()))
