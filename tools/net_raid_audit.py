"""Validate live AB-NetF pursuit observations independently of its PER generator."""
from collections import Counter
from math import hypot

from tools import net_decode, net_raid_geometry
from training.net_raid_vector import encode

COLUMNS = ('unit', 'fort', 'n', 'crew', 'reach', 'distance', 'worker_distance', 'worker_to_fort',
           'army', 'workers')
COUNTERS = ('events', 'decisions', 'targets', 'orders')
ACTIONS = ('focus', 'burst', 'withdraw')


def limits(r):
    """Necessary envelope for the simulation. Does not prove full scene equivalence."""
    tests = {
        'mode': r['mode'] in (0, 1),
        'composition': 1 <= r['n'] <= 8 and r['majority'] == r['n'],
        'unit': r['unit'] in (448, 38, 4, 7) and r['unit'] == r['upgrade'],
        'range': r['reach'] == {109: 600, 79: 800, 82: 800}.get(r['fort']),
        'group_distance': -275 <= r['distance'] - r['reach'] <= 450,
        'visible_target': r['worker_to_fort'] >= 0 and r['workers'] > 0,
        'counts': (0 <= r['army'] <= 4 and 1 <= r['workers'] <= 4
                   and r['workers'] + r['army'] == r['total']),
        'worker_distance': 100 <= r['worker_distance'] <= (355 if r['unit'] in (448, 38) else 555),
    }
    fx, fy = r['fx'] - r['gx'], r['fy'] - r['gy']
    wx, wy = r['wx'] - r['gx'], r['wy'] - r['gy']
    length = hypot(fx, fy)
    tests['direction'] = (length > 0 and 99 <= (fx*wx + fy*wy)/length <= 476
                          and abs(fx*wy - fy*wx)/length <= 351)
    return [k for k, v in tests.items() if not v]


def decision(scores):
    if len(scores) != 4 or any(scores[2:]):
        raise ValueError('only two relative scores expected')
    return ACTIONS[max(range(3), key=lambda i: (scores[i], i))]


def summarize(rows, model, probe):
    """One session, one seat. Kinds 0 and 2 must never count as policy advice."""
    if not rows or rows[0]['kind'] != 0 or rows[0]['x'] != list(probe):
        raise ValueError('missing fixed pursuit probe')
    seat = rows[0]['seat']
    calls = group_count = pairs = 0
    last = None
    histories, inputs, in_scope = set(), set(), set()
    failures, all_actions, actions = Counter(), Counter(), Counter()
    for i, r in enumerate(rows):
        if (r['seat'] != seat or not 1 <= seat <= 8 or r['kind'] not in ((1, 2) if i else (0,))
                or any(r[k] < (last[k] if last else 0) for k in (*COUNTERS, 'seconds', 'serial'))):
            raise ValueError('wrong seat, time, kind or counters')
        last = r
        if r['kind'] == 0:
            if any(r[k] for k in COUNTERS) or r['ack'] != 2 or net_decode.score(model, r['x']) != r['scores']:
                raise ValueError('pursuit self-test failed')
            continue
        pairs += r['worker_to_fort'] >= 0
        group_count += r['workers'] > 0
        if r['kind'] == 1:
            if r['ack'] != 2 or r['worker_to_fort'] < 0:
                raise ValueError('pursuit call not acknowledged or no target')
            x = encode(**{k: r[k] for k in COLUMNS})
            if x != r['x'] or net_decode.score(model, x) != r['scores']:
                raise ValueError('input or score drift')
            calls += 1
            inputs.add(tuple(x))
            histories.add(r['serial'])
            action = decision(r['scores'])
            all_actions[action] += 1
            errors = limits(r) + net_raid_geometry.checks(r)
            if r.get('visible', 1) != 1:
                errors.append('unseen_building')
            if errors:
                failures.update(errors)
            else:
                actions[action] += 1
                in_scope.add(r['serial'])
        if r['decisions'] != calls or r['events'] < calls:
            raise ValueError('missed call in pursuit log')
    quality = net_raid_geometry.quality(rows)
    if not quality['verified']:
        actions.clear()
        in_scope.clear()
    return dict(quality=quality, seat=seat, last_seconds=last['seconds'], last={k: last[k] for k in COUNTERS},
                diagnostics=len(rows)-1-calls, sampled_with_workers=group_count, sampled_pairs=pairs,
                calls=calls, different_inputs=len(inputs), scored_groups=len(histories),
                in_bounds=sum(actions.values()), groups_in_bounds=len(in_scope), excluded=dict(failures),
                all_advice=dict(all_actions), advice_in_bounds=dict(actions),
                geometry=net_raid_geometry.summarize(rows))
