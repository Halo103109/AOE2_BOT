"""Scalar per-second economy reference for the first range order under low wood.

Written for independent re-checking: standard library only, no calls into the
training environment or the other oracles. Costs and build times match the
training environment: bow 4 = (0, 25, 45), skirmisher 7 = (19, 26, 0), villager
50 food; bow 35 s, skirmisher 26 s, villager 25 s; house 25 wood.

Timeline. Second ``t`` runs over ``0..seconds-1``. ``order`` is paid in full
before second 0 and may not borrow against income. At the start of each second
payments are tried in a fixed order: the house, then the TC, then the range.
Work happens during the second. At its end the second's income arrives and
every running job advances; a job whose last second is ``t`` completes at
``t + 1``, so completions exactly at ``seconds`` count. Balances are kept in
1/60 resource units, so a per-minute income of ``r`` adds exactly ``r`` units a
second.
"""

UNIT = 60
COSTS = {4: (0, 25, 45), 7: (19, 26, 0)}  # food, wood, gold
TIMES = {4: 35, 7: 26}
VILLAGER_FOOD, VILLAGER_TIME = 50, 25
HOUSE_WOOD = 25
MAX_PHASE, MAX_BUSY = 25, 35
SECONDS = 90


def _check_int(name, value, low, high=None):
    if type(value) is not int:
        raise ValueError(f'{name} must be an int, not {type(value).__name__}')
    if value < low or (high is not None and value > high):
        raise ValueError(f'{name} out of range: {value}')
    return value


def _check_triple(name, value):
    if type(value) not in (list, tuple) or len(value) != 3:
        raise ValueError(f'{name} must be a list or tuple of three ints')
    return [_check_int(f'{name}[{i}]', v, 0) for i, v in enumerate(value)]


def _covers(have, cost):
    return all(h >= c for h, c in zip(have, cost))


def simulate(stock, income, order, *, phase, busy, house_due=None, seconds=SECONDS):
    """Tick ``seconds`` of one TC and one archery range after paying ``order`` at t0.

    stock: food, wood, gold on hand (whole resources).
    income: food, wood, gold gathered per minute.
    order: 4 (bow) or 7 (skirmisher); paid from ``stock`` before second 0.
    phase: remaining seconds of a villager already paid for, 0..25 (0 = TC idle).
    busy: remaining seconds of range work already paid for, 0..35; ``order``
        starts once it ends. Its unit is not counted in ``bows``/``skirms``.
    house_due: ``None`` or a second in ``0..seconds-1``. From that second the
        house's 25 wood is tried first every second until paid once. While it
        is owed the range may not pay for follow-up bows; the TC is unaffected.
        The house only spends wood; population is not modelled.
    seconds: window length, a positive int.

    After ``order`` completes the range keeps queueing bows and the TC queues a
    villager whenever it is idle and 50 food is on hand.

    Returns a dict:
      tc_idle: seconds the TC spent without a job.
      villagers: villagers completed, including the one paid via ``phase``.
      bows, skirms: range units completed, including ``order``.
      followup: seconds the range spent on bows queued after ``order``.
      house_delay: seconds from ``house_due`` to payment; ``seconds - house_due``
        if still unpaid at the end; ``None`` without a house.
      remaining60: final food, wood, gold in 1/60 units.
    """
    have = [v*UNIT for v in _check_triple('stock', stock)]
    rate = _check_triple('income', income)
    if type(order) is not int or order not in COSTS:
        raise ValueError(f'order must be 4 or 7, not {order!r}')
    _check_int('phase', phase, 0, MAX_PHASE)
    _check_int('busy', busy, 0, MAX_BUSY)
    _check_int('seconds', seconds, 1)
    if house_due is not None:
        _check_int('house_due', house_due, 0, seconds - 1)

    order_cost = [c*UNIT for c in COSTS[order]]
    if not _covers(have, order_cost):
        raise ValueError(f'order {order} is unaffordable from stock {list(stock)}')
    have = [h - c for h, c in zip(have, order_cost)]

    bow_cost = [c*UNIT for c in COSTS[4]]
    villager_food = VILLAGER_FOOD*UNIT
    house_wood = HOUSE_WOOD*UNIT

    tc_left = phase
    # Range jobs: 'busy' (pre-paid, uncounted), 'order', 'bow' (follow-up).
    range_job, range_left = ('busy', busy) if busy else (None, 0)
    order_started = False
    house_paid_at = None

    tc_idle = villagers = bows = skirms = followup = 0
    for t in range(seconds):
        # Start of second: house, then TC, then range.
        house_owed = False
        if house_due is not None and house_paid_at is None and t >= house_due:
            if have[1] >= house_wood:
                have[1] -= house_wood
                house_paid_at = t
            else:
                house_owed = True
        if tc_left == 0 and have[0] >= villager_food:
            have[0] -= villager_food
            tc_left = VILLAGER_TIME
        if range_left == 0:
            range_job = None
            if not order_started:
                range_job, range_left, order_started = 'order', TIMES[order], True
            elif not house_owed and _covers(have, bow_cost):
                have = [h - c for h, c in zip(have, bow_cost)]
                range_job, range_left = 'bow', TIMES[4]

        # During the second.
        if tc_left == 0:
            tc_idle += 1
        if range_job == 'bow':
            followup += 1

        # End of second: income, then progress and completions at t + 1.
        have = [h + r for h, r in zip(have, rate)]
        if tc_left:
            tc_left -= 1
            if tc_left == 0:
                villagers += 1
        if range_left:
            range_left -= 1
            if range_left == 0:
                if range_job == 'bow' or (range_job == 'order' and order == 4):
                    bows += 1
                elif range_job == 'order':
                    skirms += 1

    if house_due is None:
        house_delay = None
    elif house_paid_at is None:
        house_delay = seconds - house_due
    else:
        house_delay = house_paid_at - house_due
    return dict(tc_idle=tc_idle, villagers=villagers, bows=bows, skirms=skirms,
                followup=followup, house_delay=house_delay,
                remaining60=tuple(have))
