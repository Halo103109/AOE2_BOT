"""Weak supervision. Historical quota plans are not unit-level decisions or game traces."""
from __future__ import annotations

from hashlib import sha256
from math import fsum
from pathlib import Path

from . import batch, policy
from .collect import collect

HISTORY = '529ae46a53acdb92787f8484e71f8d3c4a3845dc82427d15d050893813a1b889'


def records(folder, jobs):
    manifest = batch.read(folder/'plan.json')
    if batch.digest(manifest['jobs']) != batch.digest(jobs):
        raise ValueError('schedule mismatch')
    key = batch.digest(manifest)
    rows = []
    for i, job in enumerate(jobs):
        item = batch.read(folder/f'{i:05d}.json')
        row = item['row']
        if (item['id'] != i or item['plan'] != key or item['hash'] != batch.digest(row)
                or any(row[k] != job[k] for k in ('seed', 'slot', 'arm', 'sample'))):
            raise ValueError(f'rollout mismatch {i}')
        rows.append(row)
    if batch.read(folder/'summary.json') != dict(plan=key, records=batch.digest(rows), n=len(rows)):
        raise ValueError('rollout digest mismatch')
    return rows


def allocations(path):
    from tools.net_eco_teacher import examples
    if sha256(path.read_bytes()).hexdigest() != HISTORY:
        raise ValueError('expected archived worker-clone-01 labels')
    seen = set()
    for r in examples(path):
        seen.add((r['age'], r['workers'], tuple(r['shares'])))
    if len(seen) != 49:
        raise ValueError('unrecognized historical labels')
    return sorted(seen)


def demand(phase, x):
    # A light inventory heuristic. No access to future outcomes or enemy plans.
    food, wood, gold = [round(v*600) for v in x[6:9]]
    if phase == 0:
        return 0 if wood >= 40 else 3
    if phase == 1:
        return 4 if food < 250 and wood >= 100 else 0
    if phase == 2:
        return 2 if wood < 80 else 0
    if wood < 150:
        return 2
    if gold < 100:
        return 3
    if food < 120:
        return 1
    if phase == 4 and wood > 300:
        return 4
    return 0


def target(phase, x, history):
    """Soft labels keep uncertainty over contradictory historical openings."""
    menu = policy.MENU[phase]
    mix = [0.05/len(menu)]*len(menu)
    mix[0] += 0.15
    mix[demand(phase, x)] += 0.45
    if phase == 2 or history is None:
        # Plans have no separate promotion state, fall back to Shift.
        mix[0] += 0.35
        return mix
    age = 1 if phase < 2 else 2
    n = round(x[5]*40)
    rows = [(abs(total-n), shares) for a, total, shares in history if a == age]
    closest = min(d for d, _ in rows)
    shares = [s for d, s in rows if d == closest]
    for s in shares:
        dist = [sum(abs(a-b) for a, b in zip(entry, s, strict=True)) for entry in menu]
        actions = [i for i, d in enumerate(dist) if d == min(dist)]
        for a in actions:
            mix[a] += 0.35/len(shares)/len(actions)
    if abs(fsum(mix)-1) > 1e-9:
        raise ValueError('invalid target')
    return mix


def dataset(directory, history, *, expanded=False):
    rows = records(directory/'demonstrations', list(collect()))
    if expanded:
        rows += records(directory/'expanded', list(collect(800148, 800356)))
    data = dict(train=[], valid=[])
    for row in rows:
        valid = 800140 <= row['seed'] < 800148 or row['seed'] >= 800332
        split = 'valid' if valid else 'train'
        for step in row['decisions']:
            x = step['x']
            entry = [x, target(step['phase'], x, history)]
            if expanded:
                entry.append(target(step['phase'], x, None))
            data[split].append(entry)
    version = 'ab.eco.paired-clone.v1' if expanded else 'ab.eco.clone.v1'
    return dict(schema=version, records=batch.digest(rows), history=HISTORY,
                features=policy.FEATURES, menus=policy.MENU, **data)


if __name__ == '__main__':
    from argparse import ArgumentParser
    p = ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('labels', type=Path)
    p.add_argument('--expand', action='store_true')
    args = p.parse_args()
    data = dataset(args.directory, allocations(args.labels), expanded=args.expand)
    batch.save(args.directory/('paired.json' if args.expand else 'imitation.json'), data)
    print(batch.digest(data), len(data['train']), len(data['valid']))
