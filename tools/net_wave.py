"""Counterfactual second order while the first response is still cooling down."""
from functools import lru_cache
import json
from math import isfinite
from random import Random

from tools import net_drill as drill, net_early as early

SEED = 7315067
BATCH = 32
SPLITS = {'train': 64, 'valid': 16, 'test': 32}
REPEATS = 4
SCHEMA = 'ab.wave.pairs.v1'
# Fixed exclusions for the first pilot. See docs/net-wave.md for the full order audit.
HELD = {(14, 0, 11, 6), (13, 0, 11, 7), (18, 0, 2, 6), (20, 0, 3, 7),
        (21, 1, 3, 10), (21, 1, 3, 11), (21, 2, 3, 12)}


def features(own, intel):
    # Aligned with integer feature extraction, including counts above fifteen.
    a, b = own
    x, y, p, s = intel
    return a//2, b, x//2, y//2, p, s


@lru_cache(maxsize=1)
def design():
    all_rows, taken, used, bins = {}, set(), set(), set()
    for rows in early.design().values():
        for r in rows:
            taken.update(tuple(r['own'] + r[k]) for k in ('known', 'actual'))
            used.update(r['seeds'])
    for rows in drill.design().values():
        for r in rows:
            taken.update(tuple(r['own'] + r[k]) for k in ('known', 'actual'))
            used.add(r['seed'])
    rng = Random(SEED)
    for split, count in SPLITS.items():
        for part in range(count):
            rows = []
            while len(rows) < BATCH:
                j = len(rows)
                n = rng.randint(4, 25)
                own = (n, rng.randrange((n+1)//2))
                enemy = (rng.randint(0, 23), rng.randint(2, 21),
                         rng.randint(1, 8) if j%4 == 2 else 0, rng.randint(1, 8) if j%4 == 3 else 0)
                noisy = j % 8 >= 4
                actual = tuple(rng.randint(i//3, i+1) if i else 0 for i in enemy) if noisy else enemy
                keys = {o + e for o in (own, (n, own[1]+1)) for e in (enemy, actual)}
                view = features(own, enemy)
                if (not sum(actual) or taken.intersection(keys) or view in bins
                        or any(k[:4] in HELD for k in keys)):
                    continue
                taken.update(keys)
                bins.add(view)
                seeds = []
                while len(seeds) < REPEATS:
                    seed = rng.randrange(1, 2**31)
                    if seed not in used:
                        seeds.append(seed)
                        used.add(seed)
                rows.append(dict(visible=list(own), known=list(enemy), actual=list(actual),
                                 noisy=noisy, distance=rng.choice((5, 9)),
                                 tactic=rng.choice(('focus', 'kite')), seeds=seeds))
            all_rows[split, part] = rows
    return all_rows


def entries(split, part):
    if split not in SPLITS or type(part) is not int or not 0 <= part < SPLITS[split]:
        raise ValueError('invalid wave partition')
    for r in design()[split, part]:
        a, b = r['visible']
        for i, seed in enumerate(r['seeds']):
            yield dict({k: v for k, v in r.items() if k != 'seeds'}, seed=seed, own=[a, b+i%2])


def run(sim_root, profile, split, part, limit=None):
    rows = list(entries(split, part))[:limit]
    return dict(drill.play_entries(sim_root, profile, split, part, rows), schema=SCHEMA)


def verify(r, split, part):
    if (r['schema'] != SCHEMA or r['split'] != split or r['part'] != part
            or r['engine'] != drill.report.ENGINE or r['fingerprint'] != drill.arena.PROFILE
            or r['systems_sha256'] != drill.report.SYSTEMS or r['limit_s'] != drill.HORIZON
            or r['values'] != dict(drill.report.VALUES, spearman=dict(cost=[26, 19, 0, 0], seconds=22),
                                   scout=dict(cost=[80, 0, 0, 0], seconds=30))
            or [v['case'] for v in r['rows']] != list(entries(split, part))):
        raise ValueError('wave conditions, panel or seed drift')
    for v in r['rows']:
        if v['paired'] != drill.arena.paired(v):
            raise ValueError('inconsistent paired outcome')
        for u in v['4'] + v['7']:
            if (not all(isfinite(u[k]) and u[k] >= 0 for k in ('dealt', 'received', 'seconds'))
                    or u['seconds'] > drill.HORIZON+.1
                    or any(type(u[k]) is not int or u[k] < 0 for k in ('kills', 'losses'))
                    or u['margin'] != round(u['dealt']-u['received'], 4)):
                raise ValueError('invalid exchange')


def seal(r, directory=None):
    split, part = r['split'], r['part']
    verify(r, split, part)

    def write(path):
        path.write_text(json.dumps(r, sort_keys=True, separators=(',', ':'), allow_nan=False)
                        + '\n', encoding='utf8', newline='\n')
    path = drill.project_data.publish('simulations', f'ab-wave-{split}-{part}', write, directory=directory)
    drill.project_data.verify(path.parent)
    return path
