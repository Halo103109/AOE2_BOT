"""An order under cooldown, with uncertainty about previously paid work."""
import struct
import numpy as np

if __name__ != '__main__' or 'early_budget' not in globals():
    from training.net_early_budget import early_budget, SAMPLES, COSTS, TIMES, SECONDS

WAVE_SEED = {'train': 730301, 'valid': 730307, 'test': 730321}
WAVE_SIZE = {'train': 2048, 'valid': 512, 'test': 1024}
WAVE_ROW = struct.Struct('<7B4i')
WAVE_DIV = (2, 1, 2, 2, 1, 1, 50, 25, 25, 2, 2, 2)


def wave_pack(rows):
    """Keep the pre-order counts, never the hidden reinforcement or true enemy counts."""
    if len(rows) % 4:
        raise ValueError('expected a complete quartet')
    raw = bytearray()
    for i in range(0, len(rows), 4):
        q = rows[i:i+4]
        c = q[0]['case']
        a, b = c['visible']
        if (len({r['case']['seed'] for r in q}) != 4
                or any(dict(r['case'], seed=c['seed'], own=c['own']) != c
                       or r['case']['own'] != [a, b+j%2] for j, r in enumerate(q))):
            raise ValueError('mismatched reinforcement trial')
        raw.extend(WAVE_ROW.pack(a, b, *c['known'], int(c['noisy']),
                                 *(round(r['paired']*100000) for r in q)))
    return bytes(raw)


def wave_budget(stock, income, first, busy):
    """Front payment. The range waits for outstanding work before the new order."""
    table = early_budget(stock, income, first)
    n = len(stock)
    busy = np.asarray(busy)
    if (busy.shape != (n,) or busy.dtype.kind not in 'iu'
            or (busy < 0).any() or (busy > 35).any()):
        raise ValueError('invalid prior range work')
    left = np.asarray(stock, dtype=np.int64) - COSTS[first]
    income = np.asarray(income, dtype=np.int64)
    cursor = busy.astype(np.int64) + TIMES[first]
    work, bows = np.zeros(n, dtype=np.int64), np.full(n, int(first == 4), dtype=np.int64)
    for count in (1, 2):
        for k in (1, 2):
            want = np.maximum(0, count*COSTS[4][k]-left[:, k])*60
            rate = income[:, k]
            wait = (want+np.maximum(1, rate)-1)//np.maximum(1, rate)
            due = np.where((rate == 0) & (want > 0), SECONDS, wait)
            cursor = np.maximum(cursor, due)
        work += np.clip(SECONDS-cursor, 0, TIMES[4])
        cursor += TIMES[4]
        bows += cursor <= SECONDS
    return dict(tc_idle=table['tc_idle'], villagers=table['villagers'],
                followup=work, bows=bows, skirms=table['skirms'])


def wave_economics(n, split):
    rng = np.random.default_rng(WAVE_SEED[split])
    stock = rng.integers([125, 52, 45], [801, 401, 391], size=(n, 3))
    # Half the cases are a stress panel near the food and wood boundaries.
    stock[::2] = rng.integers([125, 52, 45], [181, 101, 151], size=stock[::2].shape)
    workers = rng.integers([2, 4, 1], [26, 23, 17], size=(n, 3))
    rates = rng.integers([12, 15, 15], [22, 24, 24], size=(n, 3))
    # Unobservable. Compare both actions for the same busy time.
    busy = rng.integers(0, 36, size=n)
    busy[::3] = 0
    return stock, workers*rates, workers, busy


def wave_panel(rows, split):
    if (rows.ndim != 2 or rows.shape[1] != 11 or rows.dtype.kind != 'i'
            or np.any(rows[:, :7] < 0)
            or np.any(rows[:, :7] > (25, 12, 23, 21, 8, 8, 1))
            or np.any(rows[:, 7:] > 500000000) or np.any(rows[:, 7:] < -500000000)):
        raise ValueError('corrupt wave sample')
    a, b, x, s, p, c = rows[:, :6].T
    if (a < 4).any() or (2*b >= a).any() or (s < 2).any() or (p*c).any():
        raise ValueError('ineligible wave roster')
    n = len(rows)*SAMPLES
    stock, income, workers, busy = wave_economics(n, split)
    observed = np.repeat(rows[:, :6], SAMPLES, axis=0)
    features = np.minimum(15, np.column_stack((observed, stock, workers))//WAVE_DIV)
    if len(set(map(tuple, features[::SAMPLES, :6]))) != len(rows):
        raise ValueError('duplicate visible formation')
    bow, skirm = (wave_budget(stock, income, k, busy) for k in (4, 7))
    combat = np.repeat(rows[:, 7:].mean(1)/100000, SAMPLES)
    future = skirm['followup'] - bow['followup']
    penalty = skirm['tc_idle'] - bow['tc_idle']
    idle = penalty.mean(1)
    fewer = (bow['villagers'] - skirm['villagers']).mean(1)
    utility = combat + 2*(future-idle)
    y = np.column_stack((combat, future, idle, fewer, utility, penalty.max(1)))
    return dict(x=features, targets=y, gate=np.ones(n, dtype=bool), roster=observed,
                income=income, workers=workers, stock=stock, busy=busy, paired=rows[:, 7:].copy(),
                noisy=np.repeat(rows[:, 6] == 1, SAMPLES))


def wave_decode(raw, split):
    if split not in WAVE_SIZE or len(raw) != WAVE_SIZE[split]*WAVE_ROW.size:
        raise ValueError('unexpected wave partition')
    return wave_panel(np.array(list(WAVE_ROW.iter_unpack(raw)), dtype=np.int64), split)


def wave_controls(panel):
    enabled = panel['gate']
    _, _, x, s, _, c = panel['roster'].T
    return dict(archer=np.zeros_like(enabled), always=enabled.copy(),
                ratio=enabled & (s >= x) & (c == 0))
