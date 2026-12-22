"""Lumpy-delivery and wood-outage counterfactuals for ``tools.net_first_budget``.

Offline arithmetic only: standard library, no game, training environment or
replay data. The rules, constants, payment order (house, TC, range) and result
fields are those of ``net_first_budget.simulate`` over its 90 s window. The one
difference is that income arrives as explicit whole-unit deliveries at the end
of each second instead of a constant per-minute rate.

Delivery times are a simplification. Every resource shares one fixed period and
offset, as if all gatherers dropped off together. Walking distance, carry
capacity, staggered villagers and travel after an outage are not modelled, so
results show sensitivity to timing and are not predictions of real matches.
"""
from tools.net_first_budget import (
    COSTS, HOUSE_WOOD, MAX_BUSY, MAX_PHASE, SECONDS, TIMES, UNIT, VILLAGER_FOOD,
    VILLAGER_TIME, _check_int, _check_triple, _covers)

MAX_PERIOD = 30


def schedules(income, *, period, offset, wood_stop):
    """Build the 90 per-second [food, wood, gold] deliveries for ``simulate``.

    income: food, wood, gold gathered per minute, non-negative ints.
    period: seconds between drop-offs, 1..30.
    offset: the first drop-off lands at the end of this second, counted from 1
        and at most ``period``; it carries only what was gathered since t0.
    wood_stop: wood gathers nothing for the first 0..90 seconds. The loss is
        never made up; food, gold and the drop-off times are unaffected.

    A drop-off hands over every whole unit gathered so far. Fractions carry over
    to the next one, and goods gathered after the last drop-off stay undelivered.
    """
    rate = _check_triple('income', income)
    _check_int('period', period, 1, MAX_PERIOD)
    _check_int('offset', offset, 1, period)
    _check_int('wood_stop', wood_stop, 0, SECONDS)
    table = [[0, 0, 0] for _ in range(SECONDS)]
    sent = [0, 0, 0]
    for second in range(offset, SECONDS + 1, period):
        worked = (second, max(0, second - wood_stop), second)
        total = [r*w//UNIT for r, w in zip(rate, worked)]
        table[second - 1] = [a - b for a, b in zip(total, sent)]
        sent = total
    return table


def simulate(stock, deliveries, order, *, phase, busy, house_due=None):
    """Run ``net_first_budget.simulate`` rules with explicit deliveries.

    deliveries: exactly 90 rows of whole food, wood, gold. Row ``t`` arrives at
        the end of second ``t`` and can first be spent at the start of ``t + 1``.

    Every other argument, the returned dict and the ``ValueError`` on bad input
    match the original, including ``remaining60`` in 1/60 units.
    """
    have = _check_triple('stock', stock)
    if type(deliveries) not in (list, tuple) or len(deliveries) != SECONDS:
        raise ValueError(f'deliveries must be a list or tuple of {SECONDS} rows')
    rows = [_check_triple(f'deliveries[{t}]', row) for t, row in enumerate(deliveries)]
    if type(order) is not int or order not in COSTS:
        raise ValueError(f'order must be 4 or 7, not {order!r}')
    _check_int('phase', phase, 0, MAX_PHASE)
    _check_int('busy', busy, 0, MAX_BUSY)
    if house_due is not None:
        _check_int('house_due', house_due, 0, SECONDS - 1)
    if not _covers(have, COSTS[order]):
        raise ValueError(f'order {order} is unaffordable from stock {list(stock)}')
    have = [h - c for h, c in zip(have, COSTS[order])]

    tc_left = phase
    # Range jobs: 'busy' (pre-paid, uncounted), 'order', 'bow' (follow-up).
    range_job, range_left = ('busy', busy) if busy else (None, 0)
    order_started = False
    house_paid_at = None
    tc_idle = villagers = bows = skirms = followup = 0
    for t, row in enumerate(rows):
        # Start of second: house, then TC, then range.
        house_owed = house_due is not None and house_paid_at is None and t >= house_due
        if house_owed and have[1] >= HOUSE_WOOD:
            have[1] -= HOUSE_WOOD
            house_paid_at, house_owed = t, False
        if tc_left == 0 and have[0] >= VILLAGER_FOOD:
            have[0] -= VILLAGER_FOOD
            tc_left = VILLAGER_TIME
        if range_left == 0:
            range_job = None
            if not order_started:
                range_job, range_left, order_started = 'order', TIMES[order], True
            elif not house_owed and _covers(have, COSTS[4]):
                have = [h - c for h, c in zip(have, COSTS[4])]
                range_job, range_left = 'bow', TIMES[4]

        # During the second.
        tc_idle += tc_left == 0
        followup += range_job == 'bow'

        # End of second: deliveries, then progress and completions at t + 1.
        have = [h + d for h, d in zip(have, row)]
        if tc_left:
            tc_left -= 1
            villagers += tc_left == 0
        if range_left:
            range_left -= 1
            if range_left == 0 and range_job != 'busy':
                if range_job == 'order' and order == 7:
                    skirms += 1
                else:
                    bows += 1

    house_delay = None
    if house_due is not None:
        house_delay = (SECONDS if house_paid_at is None else house_paid_at) - house_due
    return dict(tc_idle=tc_idle, villagers=villagers, bows=bows, skirms=skirms,
                followup=followup, house_delay=house_delay,
                remaining60=tuple(h*UNIT for h in have))
