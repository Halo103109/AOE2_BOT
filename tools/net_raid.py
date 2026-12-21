"""Paired short raids against a currently visible villager at a known defense."""
from functools import lru_cache
import json
import math
from random import Random

from tools import net_lure as prev

SCHEMA = 'ab.raid.choices.v1'
ACTIONS = ('focus', 'burst', 'withdraw')
REACTIONS = ('stay', 'escape', 'cross')
SPLITS = {'train': 64, 'valid': 16, 'test': 20}
BATCH = 48
WIDTH, HEIGHT, HZ, HORIZON = 52, 36, 10, 12
UNIT = dict(zip(prev.TROOPS, (448, 38, 4, 7)))
FORT = dict(zip(prev.DEFENSES, (109, 79, 82)))
COST = dict(zip(prev.TROOPS, (80, 135, 70, 45)))
SIGHT = dict(zip(prev.TROOPS, (4, 4, 6, 6)))


def vector(case):
    """Reference conversion from scene coordinates. Distances in hundredths."""
    dx, dy = case['offset']
    d, reach = case['d'], 100 * prev.REACH[case['fort']]

    def band(x):
        return min(15, max(0, (round(x) + 25) // 50))

    return [8 * int(k == case['unit']) for k in UNIT] + [
        list(FORT).index(case['fort']) + 1, min(15, case['n']), 8 * int(case['occupied']),
        band(d - reach + 300), band(math.hypot(dx, dy)),
        band(math.hypot(d - dx, dy) - reach + 300), case['army'], case['workers']]


def raiders(c):
    return [(0, (2*i - c['n'] + 1)*42) for i in range(c['n'])]


def clear(p, d, fort):
    edge = 100 if fort == 'tower' else 250
    return max(abs(p[0] - d), abs(p[1])) >= edge


@lru_cache(maxsize=1)
def design():
    """Group by observed vector across ALL variants, seeds, sides, and splits."""
    rng = Random(690218)
    seen, parts = set(), {}
    for split, n in SPLITS.items():
        for part in range(n):
            rows = []
            for unit in UNIT:
                for fort in FORT:
                    for occupied in (False, True, False, True):
                        while True:
                            c = dict(unit=unit, fort=fort, occupied=occupied,
                                     n=rng.randint(1, 8), army=rng.choice((0, 0, 1, 2, 3, 4)),
                                     workers=rng.randint(1, 4),
                                     d=100 * prev.REACH[fort] + rng.randrange(-275, 451, 25))
                            # A real target, at least one tile from the squad.
                            offset = [rng.randrange(100, 476, 25), rng.randrange(-350, 351, 25)]
                            if (not clear(offset, c['d'], fort)
                                    or math.hypot(*offset) > 100*SIGHT[unit] - 45):
                                continue
                            c['offset'] = offset
                            key = tuple(vector(c))
                            if key not in seen:
                                seen.add(key)
                                break
                        c['seeds'] = [690000000 + len(seen)*3 + i for i in range(3)]
                        rows.append(c)
            parts[split, part] = rows
    return parts


def screen(case, seed):
    """Visible guards and other workers, none nearer than the focus worker."""
    rng = Random(seed)
    occupied = [*raiders(case), case['offset']]
    d, fort = case['d'], case['fort']
    radius = SIGHT[case['unit']] * 100
    need = case['army'] + case['workers'] - 1
    if not need:
        return []
    candidates = [(x, y) for x in range(-500, 501, 60) for y in range(-550, 551, 60)
                  if clear((x, y), d, fort)
                  and min(math.dist((x, y), a) for a in occupied[:-1]) < radius-1]
    rng.shuffle(candidates)
    other = []
    for xy in candidates:
        if (len(other) >= case['army'] and math.hypot(*xy) <= math.hypot(*case['offset'])):
            continue
        if min(math.dist(xy, a) for a in occupied) >= 70:
            occupied.append(xy)
            other.append(xy)
            if len(other) == need:
                return other
    raise RuntimeError('insufficient positions for visible targets')
def scene(case, reverse, reaction, action, systems):
    if action not in ACTIONS or type(reverse) is not bool:
        raise ValueError('unknown raid arm')
    seed = case['seeds'][REACTIONS.index(reaction)]
    rng = Random(seed + 13)
    fort, u = case['fort'], case['unit']
    cx, cy = (32.5, 18.5) if fort == 'tower' else (32., 18.)
    d = case['d']

    def point(x, y):
        px = cx + (x - d)/100
        return WIDTH-px if reverse else px, cy+y/100

    crew = rng.choice((1, 3, 5) if fort == 'tower' else (1, 4, 8, 12)) if case['occupied'] else 0
    units = [dict(label='defense', kind=fort, owner=2, pos=point(d, 0), garrison=crew)]
    orders = []
    for i, (x, y) in enumerate(raiders(case)):
        name = f'ally{i}'
        units.append(dict(label=name, kind=u, owner=1, pos=point(x, y)))
        if action == 'withdraw':
            orders.append(dict(owner=1, actor=name, verb='move', point=point(-1800, y)))
        else:
            orders.append(dict(owner=1, actor=name, verb='attack', target='focus'))

    for i, (x, y) in enumerate([case['offset'], *screen(case, seed)]):
        guard = 1 <= i <= case['army']
        kind = rng.choice(('archer', 'skirmisher', 'scout', 'spearman')) if guard else 'villager'
        name = 'focus' if i == 0 else f'foe{i}'
        units.append(dict(label=name, kind=kind, owner=2, pos=point(x, y)))
        if guard:
            orders.append(dict(owner=2, actor=name, verb='assault', point=point(0, 0)))
        elif reaction != 'stay':
            dst = (d+450, y) if reaction == 'escape' else (x, 1550 if y >= 0 else -1550)
            orders.append(dict(owner=2, actor=name, verb='move', point=point(*dst)))
    facing = -1 if reverse else 1
    age = 3 if fort == 'castle' or u == 'knight' else 2
    return dict(schema='sim.scenario.v1', map=dict(width=WIDTH, height=HEIGHT),
                slots=[dict(id=i, civ='byzantines', age=age, facing=f)
                       for i, f in ((1, facing), (2, -facing))],
                hz=HZ, victory='sandbox', limit_s=HORIZON, seed=seed, systems=systems,
                units=units, orders=orders)


def play(context, case, reverse, reaction, action):
    from sim.model import Order
    scenario, rules, systems = context
    w = scenario.reset(scene(case, reverse, reaction, action, systems), rules=rules, trace=False)
    view = w.observe(1)
    movable = [c for c in view.visible if c.kind != case['fort']]
    if (len(movable) != case['army'] + case['workers']
            or sum(c.kind == 'villager' for c in movable) != case['workers']):
        raise ValueError('a mobile input was outside sight')
    center = [sum(u.pos[j] for u in view.own)/case['n'] for j in range(2)]
    near = min((c for c in movable if c.kind == 'villager'), key=lambda c: math.dist(c.pos, center))
    if action != 'withdraw' and any(u.order.target != near.id for u in view.own):
        raise ValueError('actor not focused on closest worker')
    base = {u.id: (u.owner, u.kind, u.hp, sum(w.spec(u).cost)) for u in w.units.values()}
    if sum(v for o, _, _, v in base.values() if o == 1) != case['n']*COST[case['unit']]:
        raise ValueError('invalid roster')
    if action == 'burst':
        w.advance(until=3)
        orders = [Order(u.id, 'move', point=(u.pos[0] + (18 if reverse else -18), u.pos[1]))
                  for u in view.own if u.id in w.units]
        if any(reason for _, _, reason in w.issue({1: orders})):
            raise RuntimeError('failed withdrawal')
    w.advance(until=HORIZON)
    if w.tick != HORIZON * HZ:
        raise ValueError('short raid')
    totals, dead = [0., 0., 0.], [0, 0, 0]
    for uid, (owner, kind, hp, value) in base.items():
        left = w.units[uid].hp if uid in w.units else 0.
        if not 0 <= left <= hp:
            raise ValueError('unexpected healing')
        dead[owner] += int(left == 0)
        totals[owner] += value * (1 - left/hp)
        if kind == 'villager':
            dead[0] += int(left == 0)
    return dict(loss=round(totals[1], 5), dealt=round(totals[2], 5),
                lost=dead[1], kills=dead[2], villagers=dead[0])


def evaluate(context, case):
    samples = []
    for reaction, seed in zip(REACTIONS, case['seeds'], strict=True):
        for reverse in (False, True):
            outcomes = {a: play(context, case, reverse, reaction, a) for a in ACTIONS}
            samples.append(dict(reverse=reverse, reaction=reaction, seed=seed, **outcomes))
    return dict(case=case, x=vector(case), cost=case['n'] * COST[case['unit']], samples=samples)

def run(sim_root, profile, split, part):
    context = prev.load(sim_root, profile)
    rows = [evaluate(context, case) for case in design()[split, part]]
    return dict(schema=SCHEMA, engine=prev.report.ENGINE, fingerprint=prev.arena.PROFILE,
                systems_sha256=prev.report.SYSTEMS, limit_s=HORIZON, split=split, part=part, rows=rows)


def verify(record, split, part):
    if split not in SPLITS or type(part) is not int or not 0 <= part < SPLITS[split]:
        raise ValueError('unsupported partition')
    if (record['schema'] != SCHEMA or record['engine'] != prev.report.ENGINE
            or record['fingerprint'] != prev.arena.PROFILE
            or record['systems_sha256'] != prev.report.SYSTEMS
            or record['limit_s'] != HORIZON or record['split'] != split or record['part'] != part
            or len(record['rows']) != BATCH):
        raise ValueError('invalid raid panel')
    for row, c in zip(record['rows'], design()[split, part], strict=True):
        if row['case'] != c or row['x'] != vector(c) or row['cost'] != COST[c['unit']] * c['n']:
            raise ValueError('raid roster or inputs changed')
        expected = [(r, seed, direction) for r, seed in zip(REACTIONS, c['seeds'], strict=True)
                    for direction in (False, True)]
        if [(s['reaction'], s['seed'], s['reverse']) for s in row['samples']] != expected:
            raise ValueError('missing or misplaced paired outcome')
        for s in row['samples']:
            if type(s['reverse']) is not bool:
                raise ValueError('invalid orientation')
            for a in ACTIONS:
                r = s[a]
                if (any(type(r[k]) is not int for k in ('kills', 'villagers', 'lost'))
                        or any(type(r[k]) not in (float, int) for k in ('loss', 'dealt'))
                        or not 0 <= r['villagers'] <= c['workers']
                        or not r['villagers'] <= r['kills'] <= c['workers'] + c['army'] + 1
                        or not 0 <= r['lost'] <= c['n'] or not 0 <= r['loss'] <= row['cost']
                        or not 0 <= r['dealt'] < 3000):
                    raise ValueError('invalid raid outcome')


def seal(record, directory=None):
    split, part = record['split'], record['part']
    verify(record, split, part)

    def write(path):
        path.write_text(json.dumps(record, sort_keys=True, separators=(',', ':'),
                                   allow_nan=False) + '\n', encoding='utf8', newline='\n')

    path = prev.project_data.publish('simulations', f'ab-raid-{split}-{part}', write, directory=directory)
    prev.project_data.verify(path.parent)
    return path
