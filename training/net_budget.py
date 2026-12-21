"""A 90-second, one-decision counterfactual. See docs/net-choice.md."""
import numpy as np

COSTS = {4: (0, 25, 45), 7: (19, 26, 0)}
TIMES = {4: 35, 7: 26}
SECONDS = 90
DIVISORS = np.array([10, 10, 15])
SAMPLES = 32


def budget(stock, income, first):
    """Vector form of net_forecast, restricted to one choice then archers."""
    stock, income = np.asarray(stock), np.asarray(income)
    if (stock.ndim != 2 or stock.shape[1] != 3 or income.shape != stock.shape
            or first not in COSTS or any(z.dtype.kind not in 'iu' or (z > 100000).any()
                                         or (z < 0).any() for z in (stock, income))):
        raise ValueError('expected nonnegative integer samples and a legal first order')
    n = len(stock)
    wallet = stock.astype(np.int64) * 60
    flow = income.astype(np.int64)
    waiting = np.ones(n, dtype=bool)
    tc, ar, tc_idle, range_idle, villagers, bows, skirms = np.zeros((7, n), np.int64)
    making_skirm = np.zeros(n, dtype=bool)
    cf, cw, cg = COSTS[first]
    for _ in range(SECONDS):
        start = (tc == 0) & (wallet[:, 0] >= 3000)
        wallet[:, 0] -= start * 3000
        tc[start] = 25
        tc_idle += tc == 0
        opening = waiting & (ar == 0)
        initial = (opening & (wallet[:, 0] >= 60 * cf)
                   & (wallet[:, 1] >= 60 * cw) & (wallet[:, 2] >= 60 * cg))
        repeat = (~waiting & (ar == 0) & (wallet[:, 1] >= 1500) & (wallet[:, 2] >= 2700))
        wallet[:, 0] -= initial * (cf * 60)
        wallet[:, 1] -= initial * (cw * 60) + repeat * 1500
        wallet[:, 2] -= initial * (cg * 60) + repeat * 2700
        waiting[initial] = False
        making_skirm[initial] = first == 7
        making_skirm[repeat] = False
        ar[initial] = TIMES[first]
        ar[repeat] = TIMES[4]
        range_idle += ar == 0
        wallet += flow
        villagers += tc == 1
        bows += (ar == 1) & ~making_skirm
        skirms += (ar == 1) & making_skirm
        tc -= tc > 0
        ar -= ar > 0
    return dict(army=np.column_stack((bows, skirms)), villagers=villagers,
                tc_idle=tc_idle, range_idle=range_idle, stock60=wallet)


def economics(seed, size):
    """Stocks reflect legal existing orders. Rates are nuisance variables."""
    rng = np.random.Generator(np.random.PCG64(seed))
    stock = rng.integers([75, 35, 45], [196, 191, 226], (size, 3))
    low = rng.random(size) < .5
    stock[low] = rng.integers([75, 35, 45], [105, 91, 101], (int(low.sum()), 3))
    workers = rng.integers([2, 4, 1], [19, 20, 12], (size, 3))
    income = workers * rng.integers([12, 15, 15], [22, 24, 24], (size, 3))
    return stock, income, workers


def rollout(stock, income):
    if np.any(stock < [75, 35, 45]):
        raise ValueError('not an eligible, immediately feasible order')
    a, b = (budget(stock, income, unit) for unit in (4, 7))
    tc = a['tc_idle'] - b['tc_idle']
    followup = a['range_idle'] - b['range_idle'] + TIMES[4] - TIMES[7]
    return tc, followup


def features(records, seed):
    """Never expose true opposing army, future income, seed or tactic to the MLP."""
    formations = np.asarray([r['case']['own'] + r['case']['known'] for r in records])
    xs = np.repeat(formations, SAMPLES, axis=0)
    combat = np.repeat([r['paired'] for r in records], SAMPLES)
    stock, income, workers = economics(seed, len(xs))
    tc, military = rollout(stock, income)
    x = np.minimum(15, np.column_stack((xs, stock // DIVISORS, workers))).astype(np.uint8)
    y = np.column_stack((combat, tc, military, combat + 2 * (tc + military)))
    return dict(x=x, targets=y, stock=stock, income=income, workers=workers)
