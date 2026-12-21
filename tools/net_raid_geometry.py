"""Compare raw engine distances to measured coordinates, per seat and session."""
from collections import Counter
from math import hypot
from statistics import fmean, median

PAIRS = {'distance': ('g', 'f'), 'worker_distance': ('g', 'w'), 'worker_to_fort': ('w', 'f')}


def checks(r):
    """Legacy logs compute Euclidean distance using the wrong Y. Arithmetic alone cannot catch that."""
    if 'reused_y' not in r:
        return ['legacy_overwritten_y']
    errors = []
    for label, prefix, tile in (('building', 'f', 'tile_'), ('worker', 'w', 'worker_tile_')):
        if prefix == 'w' and r['workers'] == 0:
            continue
        # The precise position is in hundredths of a tile. Allow edge rounding by one unit.
        for axis in 'xy':
            precise, square = r[prefix + axis], r[tile + axis]
            if square < 0 or precise < 0 or not -1 <= precise - 100*square <= 100:
                errors.append(label + '_' + axis)
    for k, (a, b) in PAIRS.items():
        if k != 'distance' and (not r['workers'] or (k == 'worker_to_fort' and not r['visible'])):
            continue
        if (r[k] < 0 or min(r[p + t] for p in (a, b) for t in 'xy') < 0
                or abs(r[k] - hypot(r[a+'x']-r[b+'x'], r[a+'y']-r[b+'y'])) > 1):
            errors.append(k)
    return errors


def quality(frames):
    rows = [r for r in frames if r['kind'] in (1, 2)]
    errors = Counter()
    ok = different = 0
    for r in rows:
        failed = checks(r)
        errors.update(failed)
        ok += not failed
        different += 'reused_y' in r and r['reused_y'] != r['fy']
    return dict(samples=len(rows), consistent=ok, different_y=different,
                verified=bool(rows) and ok == len(rows) and different > 0, failures=dict(errors))


def _summary(rows, key, first, second):
    errors, ratios = [], []
    for r in rows:
        if r['kind'] not in (1, 2) or r[key] < 0:
            continue
        ax, ay, bx, by = (r[p + axis] for p in (first, second) for axis in 'xy')
        if min(ax, ay, bx, by) < 0:
            continue
        actual = hypot(ax - bx, ay - by)
        errors.append(abs(r[key] - actual))
        if actual >= 1:
            ratios.append(r[key] / actual)
    return dict(n=len(errors), within_one=sum(e <= 1 for e in errors),
                max_error=max(errors, default=None), mean_error=fmean(errors) if errors else None,
                ratio_median=median(ratios) if ratios else None)


def summarize(frames):
    if len({f.get('seat') for f in frames}) > 1:
        raise ValueError('separate players before computing geometry')
    return {k: _summary(frames, k, *pair) for k, pair in PAIRS.items()}
