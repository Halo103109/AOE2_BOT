"""Sensitivity wrapper around tools.net_first_budget.simulate for low-wood orders.

Compares first-order archer (4) against skirmisher (7) on identical stock,
income, TC villager phase, range backlog and optional house due second. Pure
standard library; never borrows against future income or reserved resources.
"""

from __future__ import annotations

from tools.net_first_budget import COSTS, MAX_BUSY, MAX_PHASE, SECONDS, simulate

RAW_LEN = 12
DEFAULT_RATES = (16, 18, 18)
DEFAULT_PHASES = tuple(range(MAX_PHASE + 1))
DEFAULT_BACKLOG = (0, 10, 20, 35)
DEFAULT_DUE = (None, 0, 10, 25, 60)
METRICS = ('tc_idle', 'villagers', 'followup', 'house_delay')


def _check_int(name, value, low, high=None):
    if type(value) is not int:
        raise ValueError(f'{name} must be an int, not {type(value).__name__}')
    if value < low or (high is not None and value > high):
        raise ValueError(f'{name} out of range: {value}')
    return value


def _check_seq(name, value, *, length=None):
    if type(value) not in (list, tuple):
        raise ValueError(f'{name} must be a list or tuple')
    if length is not None and len(value) != length:
        raise ValueError(f'{name} must have length {length}, got {len(value)}')
    if length is None and not value:
        raise ValueError(f'{name} must be non-empty')
    return value


def _check_grid(name, value, low, high, *, allow_none=False):
    items = _check_seq(name, value)
    out = []
    seen = set()
    for i, item in enumerate(items):
        if item is None and allow_none:
            checked = None
        else:
            checked = _check_int(f'{name}[{i}]', item, low, high)
        if checked in seen:
            raise ValueError(f'{name} contains duplicate value: {checked!r}')
        seen.add(checked)
        out.append(checked)
    return out


def _covers(stock, cost):
    return all(have >= need for have, need in zip(stock, cost))


def _stats(values):
    if not values:
        return {
            'count': 0,
            'mean': None,
            'min': None,
            'max': None,
            'positive': 0,
            'negative': 0,
        }
    return {
        'count': len(values),
        'mean': sum(values) / len(values),
        'min': min(values),
        'max': max(values),
        'positive': sum(v > 0 for v in values),
        'negative': sum(v < 0 for v in values),
    }


def summarize(
    raw,
    *,
    rates=DEFAULT_RATES,
    phases=DEFAULT_PHASES,
    backlog=DEFAULT_BACKLOG,
    due=DEFAULT_DUE,
):
    """Sweep TC phase, range backlog and house due time for one observation.

    ``raw`` is a 12-int observation from ``net_first_audit`` (all non-negative);
    ``raw[6:9]`` are food, wood, gold stock and ``raw[9:12]`` are gatherer
    counts. Per-minute income is ``workers * rates``. Deltas are skirmisher (7)
    minus archer (4). Cases with ``house_due is None`` are excluded from
    ``house_delay`` statistics and ``worst_house_delay``. Unaffordable stock
    returns ``affordable=False``, ``case_count=0`` and empty statistics without
    borrowing; invalid inputs always raise ``ValueError``. Ties in
    ``worst_house_delay`` keep the first case in ``(phase, busy, house_due)``
    order.
    """
    obs = [
        _check_int(f'raw[{i}]', v, 0)
        for i, v in enumerate(_check_seq('raw', raw, length=RAW_LEN))
    ]
    rate_list = [
        _check_int(f'rates[{i}]', v, 0)
        for i, v in enumerate(_check_seq('rates', rates, length=3))
    ]
    phase_list = _check_grid('phases', phases, 0, MAX_PHASE)
    backlog_list = _check_grid('backlog', backlog, 0, MAX_BUSY)
    due_list = _check_grid('due', due, 0, SECONDS - 1, allow_none=True)

    stock = obs[6:9]
    workers = obs[9:12]
    income = [w * r for w, r in zip(workers, rate_list)]
    affordable = _covers(stock, COSTS[4]) and _covers(stock, COSTS[7])

    buckets = {name: [] for name in METRICS}
    worst_house = None
    case_count = 0

    if affordable:
        for phase in phase_list:
            for busy in backlog_list:
                for house_due in due_list:
                    archer = simulate(
                        stock, income, 4, phase=phase, busy=busy, house_due=house_due
                    )
                    skirm = simulate(
                        stock, income, 7, phase=phase, busy=busy, house_due=house_due
                    )
                    case_count += 1
                    for name in ('tc_idle', 'villagers', 'followup'):
                        buckets[name].append(skirm[name] - archer[name])
                    if house_due is not None:
                        delta = skirm['house_delay'] - archer['house_delay']
                        buckets['house_delay'].append(delta)
                        if worst_house is None or delta > worst_house['delta']:
                            worst_house = {
                                'phase': phase,
                                'busy': busy,
                                'house_due': house_due,
                                'archer': archer['house_delay'],
                                'skirmisher': skirm['house_delay'],
                                'delta': delta,
                            }

    return {
        'affordable': affordable,
        'stock': stock,
        'workers': workers,
        'rates': rate_list,
        'income': income,
        'case_count': case_count,
        'deltas': {name: _stats(buckets[name]) for name in METRICS},
        'worst_house_delay': worst_house,
    }
