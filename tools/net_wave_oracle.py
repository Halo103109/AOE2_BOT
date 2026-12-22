"""Scalar per-second reference for continuous production under dense resources.

Independent of ``training.net_early_budget``: no numpy, no closed-form start times.
One loop iteration is one second ``t`` in ``0..89``. Orders are placed at the start
of a second, income for that second arrives at its end, and a job whose last second
is ``t`` completes at ``t + 1``. Completions at exactly 90 seconds count.

Balances are held in 1/60 resource units so integer per-minute income accrues exactly.
"""

SECONDS = 90
UNIT = 60
COSTS = {4: (0, 25, 45), 7: (19, 26, 0)}  # food, wood, gold
TIMES = {4: 35, 7: 26}
VILLAGER_FOOD, VILLAGER_TIME = 50, 25
MAX_PHASE, MAX_BUSY = 25, 35


def _int(name, value, low, high=None):
    if type(value) is not int:
        raise ValueError(f'{name} must be an int, not {type(value).__name__}')
    if value < low or (high is not None and value > high):
        raise ValueError(f'{name} out of range: {value}')
    return value


def _triple(name, value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f'{name} must be a list or tuple of three ints')
    return [_int(f'{name}[{i}]', v, 0) for i, v in enumerate(value)]


def simulate(stock, income, first, phase, busy=0):
    """Tick 90 seconds of one TC and one range after paying ``first`` at t=0.

    stock: food, wood, gold balance. income: food, wood, gold per minute.
    first: 4 (bow) or 7 (skirmisher), paid in full immediately.
    phase: remaining seconds of an already paid villager, 0 when the TC is idle.
    busy: remaining seconds of earlier paid range work; ``first`` starts after it.
    After ``first`` the range only queues bows; the TC queues a villager whenever
    it is idle and 50 food is available, paid before the range's order.
    """
    food, wood, gold = (v*UNIT for v in _triple('stock', stock))
    rate = _triple('income', income)
    if type(first) is not int or first not in COSTS:
        raise ValueError(f'first must be 4 or 7, not {first!r}')
    _int('phase', phase, 0, MAX_PHASE)
    _int('busy', busy, 0, MAX_BUSY)
    cf, cw, cg = COSTS[first]
    if food < cf*UNIT or wood < cw*UNIT or gold < cg*UNIT:
        raise ValueError('first order is unaffordable')
    food, wood, gold = food - cf*UNIT, wood - cw*UNIT, gold - cg*UNIT

    bow_food, bow_wood, bow_gold = (c*UNIT for c in COSTS[4])
    tc = phase                  # remaining seconds of the TC job
    villagers = tc_idle = 0
    job, left = ('busy', busy) if busy else (None, 0)
    first_start = first_done = next_start = next_done = None
    followup = bows = skirms = 0

    for t in range(SECONDS):
        # Start of second: place orders.
        if tc == 0 and food >= VILLAGER_FOOD*UNIT:
            food -= VILLAGER_FOOD*UNIT
            tc = VILLAGER_TIME
        if left == 0:
            if first_start is None:
                job, left, first_start = first, TIMES[first], t
            elif food >= bow_food and wood >= bow_wood and gold >= bow_gold:
                food, wood, gold = food - bow_food, wood - bow_wood, gold - bow_gold
                job, left = 'next', TIMES[4]
                if next_start is None:
                    next_start = t
            else:
                job = None
        # During the second: work.
        tc_idle += tc == 0
        followup += job == 'next' and left > 0
        # End of second: income, then completions at t + 1.
        food, wood, gold = food + rate[0], wood + rate[1], gold + rate[2]
        if tc:
            tc -= 1
            villagers += tc == 0
        if left:
            left -= 1
            if left == 0:
                if job == first and first_done is None and first_start is not None:
                    first_done = t + 1
                    bows += first == 4
                    skirms += first == 7
                elif job == 'next':
                    bows += 1
                    if next_done is None:
                        next_done = t + 1
    return dict(tc_idle=tc_idle, villagers=villagers, followup=followup, bows=bows,
                skirms=skirms, first_start=first_start, first_done=first_done,
                next_start=next_start, next_done=next_done)
