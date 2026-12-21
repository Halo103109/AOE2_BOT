"""Three actions scored from separate exchange and worker predictions."""
import struct
import numpy as np

if __name__ != '__main__' or 'score_policy' not in globals():
    from training.net_choice import digest, score_policy

RAID_SIZE = {'train': 3072, 'valid': 768, 'test': 960}
RAID_ROW = struct.Struct('<12B9d')
RAID_SCALE = 200.
RAID_KEEP = .84
RAID_MULTIPLIERS = (0, 100, 150, 200, 250, 300, 350, 400, 500, 650, 850, 1100)


def raid_serialize(rows):
    from tools.net_raid import ACTIONS
    encoded = bytearray()
    for row in rows:
        ss = row['samples']
        if len(ss) != 6:
            raise ValueError('expected six observations per action')
        data = []
        for a in ACTIONS:
            x = [s[a] for s in ss]
            data.append(sum(u['dealt'] - u['loss'] for u in x)/6)
        for k in ('villagers', 'lost'):
            data.extend(sum(s[a][k] for s in ss)/6 for a in ACTIONS)
        encoded.extend(RAID_ROW.pack(*row['x'], *data))
    return bytes(encoded)


def raid_decode(raw, split):
    if split not in RAID_SIZE or len(raw) != RAID_SIZE[split] * RAID_ROW.size:
        raise ValueError('unexpected raid split')
    rows = np.array(list(RAID_ROW.iter_unpack(raw)), dtype=np.float64)
    x = rows[:, :12].astype(np.int64)
    y = rows[:, 12:].copy()
    if (not np.isin(x[:, :4], (0, 8)).all() or not np.all(x[:, :4].sum(1) == 8)
            or not np.isin(x[:, 4], (1, 2, 3)).all() or not np.isin(x[:, 6], (0, 8)).all()
            or not np.isin(x[:, 5], range(1, 9)).all() or x[:, 7:10].max() > 15
            or x[:, 10].max() > 4 or not np.isin(x[:, 11], range(1, 5)).all()
            or len(set(map(tuple, x))) != len(rows) or not np.isfinite(y).all()
            or (np.abs(y[:, :3]) > 3000).any() or (y[:, 3:] < 0).any()
            or (y[:, 3:6] > x[:, 11:12]).any() or (y[:, 6:] > x[:, 5:6]).any()
            or np.max(abs(y[:, 3:]*6-np.rint(y[:, 3:]*6))) > 1e-9):
        raise ValueError('invalid raid inputs or outcomes')
    return dict(x=x, targets=y)


def raid_labels(data):
    y = data['targets']
    return np.column_stack(((y[:, :2] - y[:, 2:3])/RAID_SCALE, y[:, 3:5] - y[:, 5:6]))


def raid_fold(state, price):
    """Combine linear heads before quantization. Zero is the withdrawal reference."""
    if price not in RAID_MULTIPLIERS:
        raise ValueError('unregistered price')
    w, b, v, c = [np.asarray(p, dtype=np.float64) for p in state]
    t = price / RAID_SCALE

    def fold(z):
        merged = np.zeros_like(z)
        merged[:2] = z[:2] + t*z[2:]
        return merged
    return w, b, fold(v), fold(c)


def raid_argmax(scores):
    # Low commitment first on ties: withdraw, burst, focus.
    return 2 - np.argmax(scores[:, 2::-1], axis=1)


def raid_pick(model, data):
    return raid_argmax(score_policy(model, data['x']))


def raid_metrics(choice, data):
    y = data['targets']
    idx = np.arange(len(y))
    return y[idx, choice], y[idx, choice+3], y[idx, choice+6]


def raid_rank(choice, data):
    net, workers, losses = raid_metrics(choice, data)
    baseline = float(data['targets'][:, 3].sum())
    if baseline <= 0:
        raise ValueError('no visible worker opportunities')
    fraction = float(workers.sum()) / baseline
    return (max(0., RAID_KEEP - fraction), -float(net.mean()), float(losses.mean()))


def raid_controls(data):
    x = data['x']
    # x[:,7] is the edge distance from the building center in half-tiles + 6.
    safe = ((x[:, 4] == 1) & (x[:, 6] == 0)) | (x[:, 7] > 6 + np.where(x[:, 4] == 2, 1, 4))
    return dict(focus=np.zeros(len(x), dtype=np.int64), burst=np.ones(len(x), dtype=np.int64),
                withdraw=np.full(len(x), 2, dtype=np.int64), range=np.where(safe, 0, 2))
