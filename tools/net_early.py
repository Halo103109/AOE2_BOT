"""Fresh, repeated pairs for the first feasible Feudal order between regular samples."""
from functools import lru_cache
import json
from math import isfinite
from random import Random

from tools import net_drill as drill

SCHEMA = 'ab.early.paired.v1'
SEED = 7012091
SPLITS = {'train': 48, 'valid': 12, 'test': 16}
BATCH = 64
REPEATS = 4
# External order at 1010s. Only the preceding 1007s sensing cycle logged melee.
RESERVED = (10, 0, 10, 6)


@lru_cache(maxsize=1)
def design():
    """No known or hidden roster can be a known or hidden roster in another partition."""
    rng = Random(SEED)
    batches, used, seeds = {}, set(), set()
    for rows in drill.design().values():
        for r in rows:
            used.update(tuple(r['own'] + r[k]) for k in ('actual', 'known'))
    for split, count in SPLITS.items():
        for part in range(count):
            rows = []
            while len(rows) < BATCH:
                j = len(rows)
                n = rng.randint(4, 15)
                own = (n, rng.randrange((n+1)//2))
                known = (rng.randint(0, 15), rng.randint(2, 15), rng.randint(1, 6) if j%4 == 2 else 0,
                         rng.randint(1, 6) if j%4 == 3 else 0)
                noisy = j % 8 >= 4
                actual = tuple(rng.randint(v//3, v+1) if v else 0 for v in known) if noisy else known
                if (not sum(actual) or any(own + v in used or own + v[:2] == RESERVED
                                           for v in (actual, known))):
                    continue
                used.update((own + known, own + actual))
                sample = []
                while len(sample) < REPEATS:
                    seed = rng.randrange(1, 2**31)
                    if seed not in seeds:
                        sample.append(seed)
                        seeds.add(seed)
                rows.append(dict(own=list(own), known=list(known), actual=list(actual),
                                 noisy=noisy, distance=rng.choice((5, 9)),
                                 tactic=rng.choice(('focus', 'kite')), seeds=sample))
            batches[split, part] = rows
    return batches


def entries(split, part):
    if split not in SPLITS or type(part) is not int or not 0 <= part < SPLITS[split]:
        raise ValueError('bad early partition')
    for row in design()[split, part]:
        base = {k: v for k, v in row.items() if k != 'seeds'}
        for seed in row['seeds']:
            yield dict(base, seed=seed)


def run(sim_root, profile, split, part, limit=None):
    cases = list(entries(split, part))[:limit]
    result = drill.play_entries(sim_root, profile, split, part, cases)
    return dict(result, schema=SCHEMA)


def verify(r, split, part):
    cases = list(entries(split, part))
    if (r['schema'] != SCHEMA or r['split'] != split or r['part'] != part
            or r['engine'] != drill.report.ENGINE or r['fingerprint'] != drill.arena.PROFILE
            or r['systems_sha256'] != drill.report.SYSTEMS or r['limit_s'] != drill.HORIZON
            or r['values'] != dict(drill.report.VALUES,
                                   spearman=dict(cost=[26, 19, 0, 0], seconds=22),
                                   scout=dict(cost=[80, 0, 0, 0], seconds=30))
            or [v['case'] for v in r['rows']] != cases):
        raise ValueError('changed early conditions, roster or seeds')
    for v in r['rows']:
        if v['paired'] != drill.arena.paired(v):
            raise ValueError('paired exchange drift')
        for result in v['4'] + v['7']:
            if (not all(isfinite(result[k]) and result[k] >= 0 for k in ('dealt', 'received', 'seconds'))
                    or result['seconds'] > drill.HORIZON + 0.1
                    or any(type(result[k]) is not int or result[k] < 0 for k in ('kills', 'losses'))
                    or result['margin'] != round(result['dealt'] - result['received'], 4)):
                raise ValueError('invalid damage or losses')


def seal(record, directory=None):
    split, part = record['split'], record['part']
    verify(record, split, part)

    def write(path):
        path.write_text(json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False)
                        + '\n', encoding='utf8', newline='\n')
    path = drill.project_data.publish('simulations', f'ab-early-{split}-{part}', write, directory=directory)
    drill.project_data.verify(path.parent)
    return path
