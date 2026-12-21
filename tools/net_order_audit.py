"""Per-seat DUC training attempts, separated from queue advice and later completion."""
from collections import Counter

FACTS = ('can4', 'can7', 'ready4', 'ready7')
BRANCH = {6782: 'from_queue', 6802: 'from_second', 6020: 'worker'}
KEYS = ('total', 'from_queue', 'from_second', 'worker', 'other', 'archer', 'skirm',
        'eligible_both', 'logged', 'redirected', 'receipts', 'queue_nonempty',
        'feasible_archer', 'unlogged_feasible_archer', 'available_food_wood',
        'unlogged_funded_archer', 'ready_both', 'wrong_unit_or_row')


def _key(event):
    return event['seat'], event['seconds'], event['calls']


def summarize(orders, frames):
    """Use the caller and an exact frame key. Never use probe or stale counts as sight."""
    observed = {_key(f): f for f in frames if f['kind'] == 2}
    issued = Counter(_key(f) for f in frames
                     if f['kind'] == 3 and f['changed'] == 1 and f['count'] == 1)
    counts, times = {}, {}
    for row in orders:
        key = _key(row)
        seat, seconds, _ = key
        c = counts.setdefault(seat, dict.fromkeys(KEYS, 0))
        if not 1 <= seat <= 8 or seconds < times.get(seat, 0) or row['order_serial'] != c['total'] + 1:
            raise ValueError('out of order, wrong seat or mixed sessions')
        times[seat] = seconds
        c['total'] += 1
        branch = BRANCH.get(row['return_to'], 'other')
        c[branch] += 1
        unit = row['unit']
        if unit not in (4, 7):
            continue
        c['archer' if unit == 4 else 'skirm'] += 1
        c['queue_nonempty'] += row['queue_length'] > 0
        c['ready_both'] += row['ready4'] == row['ready7'] == 1
        both = all(row[k] == 1 for k in FACTS)
        c['eligible_both'] += both
        sample = observed.get(key)
        active = row['active'] == 1 and sample is not None
        c['logged'] += active
        if active and ('row' in row and 'first' in sample and 'want' in sample):
            c['wrong_unit_or_row'] += (row['row'], unit) != (sample['first'], sample['want'])
        if branch == 'from_queue' and row['original'] == 4:
            if unit == 7 and row['argstate'] == 3:
                c['redirected'] += 1
                if issued[key]:
                    c['receipts'] += 1
                    issued[key] -= 1
            if both:
                c['feasible_archer'] += 1
                c['unlogged_feasible_archer'] += not active
                if row.get('food', -1) >= 75 and row.get('wood', -1) >= 35:
                    c['available_food_wood'] += 1
                    c['unlogged_funded_archer'] += not active
    return [dict(seat=k, **v) for k, v in counts.items()]
