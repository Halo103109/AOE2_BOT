"""Build only training and validation inputs in Colab. Keep test rosters local."""
from hashlib import sha256
import json
import struct

import numpy as np

if __name__ != '__main__' or 'features' not in globals():
    from training.net_budget import SAMPLES, features

ROW = struct.Struct('<6BiBB')
SEEDS = {'train': 673091, 'valid': 673093, 'test': 673097}
NAMES = {'train': 1536, 'valid': 384, 'test': 512}


def compact(rows, score):
    """Encode only the visible roster, matched exchange, fog flag and old decision."""
    chunks = []
    for r in rows:
        case = r['case']
        a, s = case['own']
        aa, ss, ps, sc = case['known']
        y = score([0, 0, a, s, 0, ps, aa, ss, 0, 0, 0, 0])
        chunks.append(ROW.pack(a, s, aa, ss, ps, sc, round(r['paired'] * 100000),
                               int(case['noisy']), int(y[3] > y[2])))
    return b''.join(chunks)


def expand(raw, name):
    if len(raw) != NAMES[name] * ROW.size:
        raise ValueError('incomplete field data')
    rows, noisy, gate = [], [], []
    for a, s, aa, ss, ps, sc, paired, flag, old in ROW.iter_unpack(raw):
        if not (4 <= a <= 15 and 2 * s < a and aa <= 15 and 2 <= ss <= 15
                and max(ps, sc) <= 6 and not ps * sc and max(flag, old) <= 1):
            raise ValueError('unexpected roster')
        rows.append(dict(case=dict(own=[a, s], known=[aa, ss, ps, sc]), paired=paired / 100000))
        noisy.append(flag)
        gate.append(old)
    result = features(rows, SEEDS[name])
    result.update(noisy=np.repeat(noisy, SAMPLES).astype(bool),
                  gate=np.repeat(gate, SAMPLES).astype(bool))
    return result


def digest(data):
    h = sha256()
    for split in sorted(data):
        for k, a in sorted(data[split].items()):
            if not np.isfinite(a).all():
                raise ValueError('expected finite samples')
            z = a.astype('<f8' if k == 'targets' else '<i8', copy=False)
            h.update(json.dumps([split, k, list(z.shape)], separators=(',', ':')).encode('ascii'))
            h.update(z.tobytes(order='C'))
    return h.hexdigest()


def score_policy(policy, x):
    w, b, v, c = (np.asarray(policy[key], dtype=np.int64) for key in ('w1', 'b1', 'w2', 'b2'))
    return np.maximum(0, x.astype(np.int64) @ w.T + b) @ v.T + c


def decisions(policy, data):
    y = score_policy(policy, data['x'])
    # Auxiliary logits are advice about the replacement only. Ties keep the archer.
    return data['gate'] & (y[:, 3] > y[:, 2])


def regret(decision, targets):
    diff = targets[:, 3]
    return np.maximum(0, np.where(decision, -diff, diff))


def validation_key(policy, data):
    eligible = data['gate']
    decision = decisions(policy, data)
    values = regret(decision, data['targets'])
    # Tie-break in favour of fewer changes to the existing 0.6.6 orders.
    return float(values[eligible].mean()), int(np.sum(decision != eligible))
