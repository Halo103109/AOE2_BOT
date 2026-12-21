"""Immediate payment plus all 26 possibilities for remaining, already-paid TC time."""
import numpy as np

if __name__ != '__main__' or 'COSTS' not in globals():
    from training.net_budget import COSTS, TIMES, SECONDS, DIVISORS, SAMPLES

PHASES = np.arange(26)
EARLY_SEEDS = {'train': 700113, 'valid': 700117, 'test': 700121}


def early_budget(stock, income, first):
    """Solve exact integer start times. Only TC uses food after the paid first order."""
    stock, income = np.asarray(stock), np.asarray(income)
    if (first not in COSTS or stock.ndim != 2 or stock.shape[1] != 3 or income.shape != stock.shape
            or any(v.dtype.kind not in 'iu' or np.any(v > 100000) or np.any(v < 0)
                   for v in (stock, income)) or np.any(stock < COSTS[first])):
        raise ValueError('invalid or unaffordable order')
    stock = stock.astype(np.int64) - COSTS[first]
    income = income.astype(np.int64)
    n = len(stock)

    def ready(i, amount):
        missing = np.maximum(0, amount-stock[:, i])*60
        rate = income[:, i]
        return np.where((rate == 0) & (missing > 0), SECONDS,
                        (missing + np.maximum(1, rate) - 1)//np.maximum(1, rate))

    # For any zero stock and zero income this remains idle throughout the window.
    t = np.broadcast_to(PHASES, (n, len(PHASES)))
    work = t.copy()
    villagers = (work > 0).astype(np.int64)
    for k in range(1, 1+(SECONDS+24)//25):
        start = np.maximum(t, ready(0, 50*k)[:, None])
        work += np.clip(SECONDS-start, 0, 25)
        t = start + 25
        villagers += t <= SECONDS
    a = np.full(n, TIMES[first], dtype=np.int64)
    extra = np.zeros(n, np.int64)
    finished = np.zeros(n, np.int64)
    for k in range(1, 1+(SECONDS-TIMES[first]+34)//35):
        a = np.maximum(a, np.maximum(ready(1, 25*k), ready(2, 45*k)))
        extra += np.clip(SECONDS-a, 0, TIMES[4])
        a += TIMES[4]
        finished += a <= SECONDS
    return dict(tc_idle=SECONDS-work, villagers=villagers, followup=extra,
                range_idle=SECONDS-TIMES[first]-extra, bows=finished+int(first == 4),
                skirms=np.full(n, int(first == 7), np.int64))


def early_economics(groups, split):
    """12 below the 69-food floor, 10 at 69..74, 10 with wood below the old reserve."""
    rng = np.random.Generator(np.random.PCG64(EARLY_SEEDS[split]))
    n = SAMPLES*groups
    stock = rng.integers([25, 26, 45], [69, 151, 181], size=(n, 3))
    offset = np.arange(n) % SAMPLES
    stock[offset >= 12, 0] = rng.integers(69, 75, size=20*groups)
    stock[offset >= 22, 0] = rng.integers(75, 161, size=10*groups)
    stock[offset >= 22, 1] = rng.integers(26, 35, size=10*groups)
    workers = rng.integers([2, 4, 1], [19, 20, 12], size=(n, 3))
    rates = rng.integers([12, 15, 15], [22, 24, 24], size=(n, 3))
    return stock, workers*rates, workers


def early_impact(stock, income):
    a, s = (early_budget(stock, income, unit) for unit in (4, 7))
    idle = s['tc_idle'] - a['tc_idle']
    fewer = a['villagers'] - s['villagers']
    return dict(idle=idle.mean(axis=1), fewer=fewer.mean(axis=1),
                future=s['followup'] - a['followup'], worst=idle.max(axis=1),
                immediate=idle[:, 0], first_shortfall=(stock[:, 0] < 69) & (stock[:, 0] >= 50))
