"""Counterfactual raid probes, independent of any DE save or opponent script."""
from functools import lru_cache
from hashlib import sha256
import json
from math import dist
from pathlib import Path
from random import Random
import subprocess

from tools import net_arena as arena, net_arena_report as report, project_data


SCHEMA = 'ab.fire.pair.v1'
TROOPS = ('scout', 'knight', 'archer', 'skirmisher')
DEFENSES = ('town_center', 'tower', 'castle')
REACH = dict(zip(DEFENSES, (6, 8, 8)))
SPLITS = {'train': 48, 'valid': 12, 'test': 16}
BATCH = 48
HORIZON = 12
WIDTH = 46
HEIGHT = 24


def vector(case):
    """One hot unit and structure IDs, then counts, occupancy and range offset."""
    actor, danger = case['unit'], case['fort']
    if actor not in TROOPS or danger not in DEFENSES:
        raise ValueError('unsupported encounter')
    return [8 * int(k == actor) for k in TROOPS] + [8 * int(k == danger) for k in DEFENSES] + [
        case['n'], 8 * int(case['occupied']), case['band'], case['army'], case['workers']]


@lru_cache(maxsize=1)
def design():
    # Each observable context belongs to exactly one split, including all
    # repetitions, formations and seat reflections. No outcomes are inspected.
    rng = Random(680217)
    batches, seen = {}, set()
    for split, count in SPLITS.items():
        for part in range(count):
            rows = []
            for actor in TROOPS:
                for fort in DEFENSES:
                    for n in range(4):
                        while True:
                            case = dict(unit=actor, fort=fort, n=rng.randint(1, 8),
                                        occupied=bool(n % 2), band=rng.randrange(16),
                                        army=rng.choice((0, 0, 1, 2, 3, 4)),
                                        workers=rng.choice((0, 0, 1, 2, 3, 4, 5, 6)))
                            key = tuple(vector(case))
                            if key not in seen:
                                seen.add(key)
                                case['seeds'] = [680000000 + 3 * len(seen) + j for j in range(3)]
                                rows.append(case)
                                break
            batches[split, part] = rows
    return batches


def load(sim_root, profile):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(sim_root), *args]).decode().strip()

    if git('rev-parse', 'HEAD') != report.ENGINE or git('status', '--porcelain'):
        raise ValueError('need clean pinned engine')
    _, rules, systems, settings = arena.load(sim_root, profile)
    if settings != report.SYSTEMS:
        raise ValueError('unexpected simulator settings')
    from sim import scenario
    return scenario, rules, systems


def scene(case, seed, reverse, leave, systems):
    """Generate hidden crew and escort detail once per seed, identical for both arms."""
    rng = Random(seed)
    direction = -1 if reverse else 1
    fort, unit = case['fort'], case['unit']
    cx = 30.5 if fort == 'tower' else 30.0
    cy = 12.5 if fort == 'tower' else 12.0
    crew = rng.choice((1, 3, 5) if fort == 'tower' else (1, 4, 8, 12)) if case['occupied'] else 0

    def point(x, y):
        return (WIDTH - x if reverse else x, y)

    units = [dict(label='fort', kind=fort, owner=2, pos=point(cx, cy), garrison=crew)]
    orders, placed = [], []
    distance = REACH[fort] + (case['band'] - 5) * .5
    for i in range(case['n']):
        dy = .84 * (i - (case['n'] - 1) / 2)
        pos = point(cx - distance, cy + dy)
        placed.append(pos)
        name = 'raider-' + str(i)
        units.append(dict(label=name, kind=unit, owner=1, pos=pos))
        orders.append(dict(owner=1, actor=name, verb='move' if leave else 'assault',
                           point=point(2 if leave else cx + 4, cy + dy)))

    # Opponents are never inputs beyond their aggregate numbers. The army
    # presses forward and the exposed workers try to escape past the defense.
    spots = [(cx - x, cy + y) for x in (2.6, 3.7, 4.8, 5.9)
             for y in (-4.4, -3.3, -2.2, -1.1, 0, 1.1, 2.2, 3.3, 4.4)]
    rng.shuffle(spots)
    for i in range(case['army'] + case['workers']):
        soldier = i < case['army']
        kind = rng.choice(('spearman', 'archer', 'skirmisher', 'scout')) if soldier else 'villager'
        while spots:
            x, y = spots.pop()
            pos = point(x, y)
            if all(dist(pos, other) >= 1.0 for other in placed):
                break
        else:
            raise ValueError('insufficient placement space')
        placed.append(pos)
        name = 'defender-' + str(i)
        units.append(dict(label=name, kind=kind, owner=2, pos=pos))
        orders.append(dict(owner=2, actor=name, verb='assault' if soldier else 'move',
                           point=point(4 if soldier else cx + 5, y)))
    age = 3 if unit == 'knight' or fort == 'castle' else 2
    slots = [dict(id=k, civ='byzantines', age=age, facing=d)
             for k, d in ((1, direction), (2, -direction))]
    return dict(schema='sim.scenario.v1', map=dict(width=WIDTH, height=HEIGHT), slots=slots,
                seed=seed, hz=10, victory='sandbox', limit_s=HORIZON, units=units,
                orders=orders, systems=systems)


def play(context, case, seed, reverse, leave):
    scenario, rules, systems = context
    w = scenario.reset(scene(case, seed, reverse, leave, systems), rules=rules, trace=False)
    old = {u.id: (u.owner, u.kind, u.hp, sum(w.spec(u).cost)) for u in w.units.values()}
    cost = sum(value for owner, _, _, value in old.values() if owner == 1)
    if cost <= 0 or any(w.spec(u).reach != REACH[case['fort']] for u in w.units.values()
                        if u.kind == case['fort']):
        raise ValueError('check unit and defense profiles')
    w.advance(until=HORIZON)
    if w.tick != HORIZON * w.hz:
        raise ValueError('incomplete scene')
    totals = [0., 0., 0.]
    dead = [0, 0, 0]
    for uid, (owner, kind, initial, value) in old.items():
        left = w.units[uid].hp if uid in w.units else 0.
        if not 0 <= left <= initial:
            raise ValueError('unexpected healing or damage')
        totals[owner] += value * (1. - left / initial)
        dead[owner] += int(left == 0)
        if kind == 'villager':
            dead[0] += int(left == 0)
    return cost, dict(loss=round(totals[1], 5), dealt=round(totals[2], 5),
                      lost=dead[1], kills=dead[2], villagers=dead[0])


def evaluate(context, case):
    samples, values = [], set()
    for seed in case['seeds']:
        for reverse in (False, True):
            sample = dict(seed=seed, reverse=reverse)
            for leave, key in ((False, 'stay'), (True, 'leave')):
                value, sample[key] = play(context, case, seed, reverse, leave)
                values.add(value)
            samples.append(sample)
    cost, = values
    return dict(case=case, x=vector(case), cost=cost, samples=samples)


def run(sim_root, profile, split, part):
    context = load(sim_root, profile)
    rows = [evaluate(context, case) for case in design()[split, part]]
    return dict(schema=SCHEMA, engine=report.ENGINE, fingerprint=arena.PROFILE,
                systems_sha256=report.SYSTEMS, limit_s=HORIZON, split=split, part=part, rows=rows)


def verify(record, split, part):
    if split not in SPLITS or type(part) is not int or not 0 <= part < SPLITS[split]:
        raise ValueError('unsupported partition')
    if (record['schema'] != SCHEMA or record['engine'] != report.ENGINE
            or record['fingerprint'] != arena.PROFILE or record['systems_sha256'] != report.SYSTEMS
            or record['limit_s'] != HORIZON or record['split'] != split or record['part'] != part
            or len(record['rows']) != BATCH):
        raise ValueError('invalid combat panel')
    for row, wanted in zip(record['rows'], design()[split, part], strict=True):
        if row['case'] != wanted or row['x'] != vector(wanted):
            raise ValueError('wrong encounter')
        value = dict(scout=80, knight=135, archer=70, skirmisher=45)[wanted['unit']]
        if row['cost'] != value * wanted['n']:
            raise ValueError('incorrect actual roster value')
        pairs = [(seed, rev) for seed in wanted['seeds'] for rev in (False, True)]
        if [(r['seed'], r['reverse']) for r in row['samples']] != pairs:
            raise ValueError('missing or misplaced reflection')
        for pair in row['samples']:
            if type(pair['reverse']) is not bool:
                raise ValueError('invalid direction')
            for arm in ('stay', 'leave'):
                r = pair[arm]
                if (not 0 <= r['loss'] <= row['cost'] or not 0 <= r['dealt'] < 3000
                        or not 0 <= r['villagers'] <= wanted['workers']
                        or not 0 <= r['lost'] <= wanted['n']
                        or not r['villagers'] <= r['kills'] <= wanted['workers'] + wanted['army'] + 1
                        or any(type(r[k]) is not int for k in ('lost', 'villagers', 'kills'))):
                    raise ValueError('invalid outcome')


def seal(record, directory=None):
    split, part = record['split'], record['part']
    verify(record, split, part)

    def write(path):
        path.write_text(json.dumps(record, sort_keys=True, separators=(',', ':'),
                                   allow_nan=False) + '\n', encoding='utf8', newline='\n')

    path = project_data.publish('simulations', f'ab-fire-{split}-{part}', write, directory=directory)
    project_data.verify(path.parent)
    return path


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--sim-root', type=Path, required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--part', type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.part < SPLITS[args.split]:
        parser.error('invalid part')
    path = seal(run(args.sim_root, args.profile, args.split, args.part))
    print(path, sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
