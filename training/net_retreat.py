"""Byte contract and integer validation for a side-effect-free maneuver score."""
import struct

import numpy as np

if __name__ != '__main__' or 'score_policy' not in globals():
    from training.net_choice import decisions, digest, regret, score_policy


SIZE = {'train': 2304, 'valid': 576, 'test': 768}
ROW_FIRE = struct.Struct('<12B4d')
COST = .03


def serialize(rows):
    from training.net_danger import summarize
    parts = []
    for row in rows:
        s = summarize(row['samples'], row['cost'])
        parts.append(ROW_FIRE.pack(*row['x'], s['loss_saved'], s['damage_forgone'],
                                   s['sd'], s['mean'] - COST))
    return b''.join(parts)


def decode_fire(raw, split):
    if split not in SIZE or len(raw) != SIZE[split] * ROW_FIRE.size:
        raise ValueError('fire panel size mismatch')
    rows = np.asarray(list(ROW_FIRE.iter_unpack(raw)), dtype=np.float64)
    x, y = rows[:, :12].astype(np.int64), rows[:, 12:].copy()
    if (not np.all(np.isin(x[:, :7], (0, 8))) or not np.all(x[:, :4].sum(1) == 8)
            or not np.all(x[:, 4:7].sum(1) == 8) or not np.isin(x[:, 8], (0, 8)).all()
            or not np.all((1 <= x[:, 7]) & (x[:, 7] <= 8)) or x[:, 9].max() > 15
            or x[:, 10].max() > 4 or x[:, 11].max() > 6 or not np.isfinite(y).all()
            or np.any(y[:, 2] < 0) or np.any(abs(y[:, 0]) > 1.)
            or not np.allclose(y[:, 0] - y[:, 1] - COST, y[:, 3], atol=1.e-12, rtol=0)
            or len(set(map(tuple, x))) != len(x)):
        raise ValueError('bad maneuver labels or inputs')
    return dict(x=x, targets=y, gate=(x[:, 4] == 0) | (x[:, 8] > 0))


def fire_key(model, data):
    order = decisions(model, data)
    missed = regret(order, data['targets'])
    return float(missed.mean()), int(order.sum())


def baselines(data):
    x = data['x']
    active = data['gate']
    # Half-tile units. Half-width is 0.5 (tower) or 2.0 (TC, castle).
    return {'attack': np.zeros_like(active), 'leave': active.copy(),
            'range': active & (x[:, 9] <= 5 + np.where(x[:, 5] == 8, 1, 4))}
