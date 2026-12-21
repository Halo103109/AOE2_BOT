"""Conservative production requirements from cumulative villager counts."""
from math import isfinite


def _slot(row):
    value = row['slot']
    if type(value) is not int or not 1 <= value <= 8:
        raise ValueError('invalid player slot')
    return value


def _count(value):
    if (type(value) not in (float, int) or not isfinite(value) or int(value) != value or value < 0):
        raise ValueError('invalid cumulative count')
    return int(value)


def _buildings(row):
    value = row.get('buildings', {}).get('town_center')
    return None if value is None else _count(value)


def measure(checkpoints, seconds=25):
    """One prepaid completion per producer at the left boundary, then full cycles.

    Assumes no speedups. Counts incorporate any starting villagers by differencing.
    At least this many production lines are needed over the interval. Snapshots do
    not localize construction, losses, cancelations or periods of inactivity.
    """
    if type(seconds) is not int or seconds < 1 or len(checkpoints) < 2:
        raise ValueError('expected a positive cycle and two or more checkpoints')
    result = []
    prev = None
    for c in checkpoints:
        now = c['world_ms']
        rows = c['players']
        if type(now) is not int or now < 0 or not 2 <= len(rows) <= 8:
            raise ValueError('invalid clock or player count')
        curr = {_slot(r): (_count(r['villagers_created']), _buildings(r)) for r in rows}
        if len(curr) != len(rows):
            raise ValueError('duplicate slot')
        if prev is not None:
            ms = now-last
            if ms <= 0 or curr.keys() != prev.keys():
                raise ValueError('invalid slot or clock sequence')
            ceiling = 1 + ms//(seconds*1000)
            players = []
            for slot in sorted(curr):
                d = curr[slot][0]-prev[slot][0]
                if d < 0:
                    raise ValueError('villager count decreased')
                players.append(dict(slot=slot, created=d, required=(d+ceiling-1)//ceiling,
                                    endpoints=[prev[slot][1], curr[slot][1]]))
            result.append(dict(start=last, end=now, ms=ms, ceiling=ceiling, players=players))
        prev, last = curr, now
    return result
