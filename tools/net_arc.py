"""Rotated encounters with upgraded ranged units, a visible worker and a firing site."""
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random

from tools import net_raid as old

SCHEMA = 'ab.arc.choices.v1'
SPLITS = dict(train=64, valid=16, test=20)
BATCH, HORIZON, HZ = 32, 12, 10
WIDTH, HEIGHT = 88, 44
ACTIONS, REACTIONS = old.ACTIONS, old.REACTIONS
UNITS = {4: 'archer', 24: 'crossbowman', 7: 'skirmisher', 6: 'elite_skirmisher'}
LINE = {4: 4, 24: 4, 7: 7, 6: 7}
FORTS = {109: 'town_center', 79: 'tower'}
TECHS = ('fletching', 'bodkin_arrow')
EXCLUDE = Path(__file__).resolve().parents[1]/'experiments/teachers/ab-net-069b-arc.json'


def distances(case):
    dx, dy = case['offset']
    return case['d'], round(math.hypot(dx, dy)), round(math.hypot(case['d']-dx, dy))


def encode(upgrade, fort, crew, n, army, workers, reach, d, near, far):
    def band(value, step=100):
        return max(0, min(15, (value+step//2)//step))
    if (upgrade not in LINE or fort not in FORTS or crew not in (0, 1)
            or not 1 <= n <= 15 or not 0 <= army <= 8 or not 1 <= workers <= 8
            or not 0 <= near <= 800 or not 0 <= far <= 3000 or not 0 <= d <= 2000
            or reach not in ((600,) if fort == 109 else (800, 900, 1000))
            or 2*max(d, near, far) > d+near+far+3):
        raise ValueError('unexpected ranged encounter')
    return [8*int(LINE[upgrade] == 7), 8*int(LINE[upgrade] != upgrade), 8*int(fort == 79),
            8*int(crew), n, army, workers, reach//100, band(d-reach+500), band(near, 50),
            band(far-reach+500), band(d-far+800)]


def vector(case):
    return encode(*(case[k] for k in ('upgrade', 'fort', 'crew', 'n', 'army', 'workers', 'reach')),
                  *distances(case))


def signature(x):
    return sha256(bytes(x)).hexdigest()


def sight(c):
    return (6 + int(c['upgrade'] in (24, 6)) + c['arrows'])*100


def approach(r):
    """Classify the measured displacement along the group-to-building axis."""
    dx, dy = r['fx']-r['gx'], r['fy']-r['gy']
    a, b = r['wx']-r['gx'], r['wy']-r['gy']
    if not math.hypot(dx, dy)*math.hypot(a, b):
        return 'unknown'
    dot = (a*dx+b*dy)/(math.hypot(dx, dy)*math.hypot(a, b))
    return 'forward' if dot >= .5 else 'rear' if dot <= -.5 else 'side'


def supported(r):
    checks = dict(visible=r.get('visible') == 1, mode=r['mode'] in (0, 1),
                  line=LINE.get(r['upgrade']) == r['unit'],
                  count=1 <= r['n'] <= 15 and r['majority'] == r['n'],
                  roster=0 <= r['army'] <= 8 and 1 <= r['workers'] <= 8
                         and r['army'] + r['workers'] == r['total'],
                  fort=(r['fort'] == 109 and r['reach'] == 600
                        or r['fort'] == 79 and r['reach'] in (800, 900, 1000)),
                  group=350 <= r['distance'] <= 2000, crew=r['crew'] in (0, 1),
                  target=100 <= r['worker_distance'] <= (800 if r['upgrade'] in (24, 6) else 695),
                  outside=r['worker_to_fort'] >= (200 if r['fort'] == 109 else 50))
    return [k for k, ok in checks.items() if not ok]


def observation(r):
    return encode(*(r[k] for k in ('upgrade', 'fort', 'crew', 'n', 'army', 'workers', 'reach',
                                    'distance', 'worker_distance', 'worker_to_fort')))


def crew_cost(c):
    return c['n']*(70 if LINE[c['upgrade']] == 4 else 45)


def formation(c):
    return old.raiders(c)


def _clear(c, x, y):
    return max(abs(x-c['d']), abs(y)) >= (225 if c['fort'] == 109 else 75)


def _sighted(c, x, y):
    return any(x*x+(y-oy)**2 < (sight(c)-1)**2 for _, oy in formation(c))


def _sample(rng, uid, fort, crew, large):
    arrows = rng.choice((1, 2, 2) if uid in (24, 6) else (0, 1, 1))
    enemy = rng.choice((0, 1, 1, 2, 2))
    c = dict(upgrade=uid, n=rng.randint(6, 15) if large else rng.randint(1, 5),
             arrows=arrows, enemy=enemy, fort=fort, crew=crew, reach=600 if fort == 109 else (8+enemy)*100,
             d=rng.randint(350, 2000), army=rng.choice((0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8)),
             workers=rng.choice((1, 1, 2, 2, 3, 4, 5, 6, 7, 8)))
    # One or more raiders must see the worker. No fabricated sight or privileged order.
    for _ in range(128):
        angle = rng.random()*math.tau
        distance = rng.randint(100, min(800, sight(c)-5))
        x, y = round(distance*math.cos(angle)), round(distance*math.sin(angle))
        if (not 100 <= round(math.hypot(x, y)) <= min(800, sight(c)-5)
                or not _clear(c, x, y) or not _sighted(c, x, y)
                or any(x*x+(y-oy)**2 < 60**2 for _, oy in formation(c))):
            continue
        return dict(c, offset=[x, y])
    raise RuntimeError('missing worker position')


@lru_cache(maxsize=1)
def design():
    """Never train or validate on a recorded G input. Mirrors stay with the same vector."""
    rng = Random(710229)
    excluded = json.loads(EXCLUDE.read_bytes())
    seen = set(excluded['reserved'])
    if len(seen) != excluded['unique'] or not seen:
        raise ValueError('missing reserved live inputs')
    parts = {}
    index = 0
    for split, count in SPLITS.items():
        for part in range(count):
            rows = []
            for uid in UNITS:
                for fort in FORTS:
                    for occupied in (0, 1):
                        for large in (False, True):
                            while True:
                                c = _sample(rng, uid, fort, occupied, large)
                                key = signature(vector(c))
                                if key not in seen:
                                    break
                            seen.add(key)
                            start = 710000000 + index*3
                            index += 1
                            rows.append(dict(c, seeds=list(range(start, start+3)),
                                             cover=rng.choice((-1, -1, 0, 1, 2))))
            parts[split, part] = rows
    return parts


def screen(c, seed):
    """Sample a visible ring for workers, with spacing and a unique closest target."""
    rng = Random(seed)
    reserved = [*formation(c), c['offset']]
    near = math.hypot(*c['offset'])
    other = []
    for i in range(c['army']+c['workers']-1):
        for _ in range(512):
            angle = math.tau*rng.random()
            radius = rng.uniform(near+1 if i >= c['army'] else 60, min(899, sight(c)-2))
            x, y = round(math.cos(angle)*radius), round(math.sin(angle)*radius)
            if i >= c['army'] and math.hypot(x, y) <= near+.1:
                continue
            if (not _clear(c, x, y) or not _sighted(c, x, y)
                    or any((x-a)**2+(y-b)**2 < 60**2 for a, b in reserved)):
                continue
            reserved.append((x, y))
            other.append((x, y))
            break
        else:
            raise RuntimeError('could not place visible screen')
    return other


def scene(c, reverse, reaction, action, systems):
    if type(reverse) is not bool or action not in ACTIONS:
        raise ValueError('invalid orientation or action')
    index = REACTIONS.index(reaction)
    seed = c['seeds'][index]
    rng = Random(seed+71)
    fort, name = FORTS[c['fort']], UNITS[c['upgrade']]
    d = c['d']
    mid = .5 if c['fort'] == 79 else 0.
    def point(x, y):
        px = 54 + mid + (x-d)/100
        return WIDTH-px if reverse else px, 22+mid+y/100
    crew = rng.choice((1, 3, 5) if fort == 'tower' else (1, 4, 8, 12)) if c['crew'] else 0
    units = [dict(owner=2, kind=fort, label='main', pos=point(d, 0), garrison=crew)]
    if c['cover'] == index:
        extra = 'tower' if c['fort'] == 109 else 'town_center'
        units.append(dict(owner=2, kind=extra, label='secondary', garrison=rng.choice((0, 3)),
                          pos=point(d+450, rng.choice((-1150, 1150)))))
    orders = []
    for i, (x, y) in enumerate(formation(c)):
        label = f'ally{i}'
        units.append(dict(owner=1, kind=name, label=label, pos=point(x, y)))
        if action == 'withdraw':
            orders.append(dict(owner=1, actor=label, verb='move', point=point(-1800, y)))
        else:
            orders.append(dict(owner=1, actor=label, verb='attack', target='focus'))
    for i, (x, y) in enumerate([c['offset'], *screen(c, seed)]):
        guard = 0 < i <= c['army']
        label = 'focus' if not i else f'foe{i}'
        kinds = ('crossbowman', 'elite_skirmisher', 'knight', 'pikeman') if c['enemy'] == 2 else (
            'archer', 'skirmisher', 'scout', 'spearman')
        kind = rng.choice(kinds) if guard else 'villager'
        units.append(dict(owner=2, kind=kind, label=label, pos=point(x, y)))
        if guard:
            orders.append(dict(owner=2, actor=label, verb='assault', point=point(0, 0)))
        elif reaction != 'stay':
            dest = (d+450, y) if reaction == 'escape' else (x, 1800 if y >= 0 else -1800)
            orders.append(dict(owner=2, actor=label, verb='move', point=point(*dest)))
    facing = -1 if reverse else 1
    slots = [dict(id=1, facing=facing, age=3 if c['upgrade'] in (24, 6) else 2,
                  techs=list(TECHS[:c['arrows']]), civ='byzantines'),
             dict(id=2, facing=-facing, age=3 if c['enemy'] == 2 else 2,
                  techs=list(TECHS[:c['enemy']]), civ='byzantines')]
    return dict(schema='sim.scenario.v1', map=dict(width=WIDTH, height=HEIGHT), slots=slots,
                seed=seed, hz=HZ, limit_s=HORIZON, victory='sandbox', systems=systems, units=units, orders=orders)


def play(context, case, reverse, reaction, action, *, build=scene):
    from sim.model import Order
    scenario, rules, systems = context
    w = scenario.reset(build(case, reverse, reaction, action, systems), rules=rules, trace=False)
    view = w.observe(1)
    visible = [u for u in view.visible if u.kind not in FORTS.values()]
    focus = [u for u in visible if u.kind == 'villager']
    if (len(focus) != case['workers'] or len(visible)-len(focus) != case['army']
            or len(view.own) != case['n']):
        raise ValueError('visibility or counts changed')
    center = tuple(sum(u.pos[j] for u in view.own)/case['n'] for j in range(2))
    nearest = min(focus, key=lambda u: math.dist(center, u.pos))
    if action != 'withdraw' and any(u.order.target != nearest.id for u in view.own):
        raise ValueError('raiders are not targeting the selected worker')
    defense, = [u for u in w.units.values() if u.kind == FORTS[case['fort']]]
    if w.spec(defense).reach*100 != case['reach']:
        raise ValueError('wrong effective building range')
    measured = (math.dist(center, defense.pos), math.dist(center, nearest.pos), math.dist(nearest.pos, defense.pos))
    if tuple(round(n*100) for n in measured) != distances(case):
        raise ValueError('misaligned geometry')
    before = {u.id: (u.owner, u.kind, u.hp, sum(w.spec(u).cost)) for u in w.units.values()}
    if sum(value for who, _, _, value in before.values() if who == 1) != crew_cost(case):
        raise ValueError('unexpected unit price')
    if action == 'burst':
        w.advance(until=3)
        commands = [Order(u.id, 'move', point=(u.pos[0]+(18 if reverse else -18), u.pos[1]))
                    for u in view.own if u.id in w.units]
        if any(reason for _, _, reason in w.issue({1: commands})):
            raise RuntimeError('failed withdrawal')
    w.advance(until=HORIZON)
    if w.tick != HORIZON*HZ:
        raise ValueError('short skirmish')
    value, dead = [0., 0., 0.], [0, 0, 0]
    for uid, (who, kind, hp, cost) in before.items():
        left = w.units[uid].hp if uid in w.units else 0.
        if not 0 <= left <= hp:
            raise ValueError('unexpected healing')
        value[who] += cost*(1-left/hp)
        dead[who] += int(left == 0)
        if kind == 'villager':
            dead[0] += int(left == 0)
    return dict(loss=round(value[1], 5), dealt=round(value[2], 5),
                lost=dead[1], kills=dead[2], villagers=dead[0])


def evaluate(context, c):
    samples = []
    for reaction, seed in zip(REACTIONS, c['seeds'], strict=True):
        for reverse in (False, True):
            results = {k: play(context, c, reverse, reaction, k) for k in ACTIONS}
            samples.append(dict(reaction=reaction, seed=seed, reverse=reverse, **results))
    return dict(case=c, x=vector(c), cost=crew_cost(c), samples=samples)


def batch(split, part):
    if split not in SPLITS or type(part) is not int or not 0 <= part < SPLITS[split]:
        raise ValueError('invalid arc partition')
    return design()[split, part]


def _meta(split, part):
    return dict(schema=SCHEMA, engine=old.prev.report.ENGINE, fingerprint=old.prev.arena.PROFILE,
                systems_sha256=old.prev.report.SYSTEMS, limit_s=HORIZON, split=split, part=part,
                reserved_sha256=sha256(EXCLUDE.read_text(encoding='utf8').encode()).hexdigest())


def run(sim_root, profile, split, part):
    context = old.prev.load(sim_root, profile)
    return dict(**_meta(split, part), rows=[evaluate(context, c) for c in batch(split, part)])


def verify(record, split, part):
    expected = batch(split, part)
    rows = record['rows']
    if {k: v for k, v in record.items() if k != 'rows'} != _meta(split, part) or len(rows) != BATCH:
        raise ValueError('unexpected arc panel')
    verify_rows(rows, expected, ACTIONS)


def verify_rows(rows, expected, actions):
    for r, c in zip(rows, expected, strict=True):
        if r['case'] != c or r['x'] != vector(c) or r['cost'] != crew_cost(c):
            raise ValueError('wrong arc source or observer')
        pairs = [(reaction, seed, reverse) for reaction, seed in zip(REACTIONS, c['seeds'], strict=True)
                 for reverse in (False, True)]
        if [(s['reaction'], s['seed'], s['reverse']) for s in r['samples']] != pairs:
            raise ValueError('unexpected mirror or reaction')
        for s in r['samples']:
            if type(s['reverse']) is not bool:
                raise ValueError('invalid mirror')
            for key in actions:
                v = s[key]
                if (any(type(v[k]) is not int for k in ('villagers', 'kills', 'lost'))
                        or any(type(v[k]) not in (int, float) for k in ('dealt', 'loss'))
                        or not 0 <= v['villagers'] <= c['workers']
                        or not v['villagers'] <= v['kills'] <= c['workers']+c['army']+2
                        or not 0 <= v['lost'] <= c['n'] or not 0 <= v['loss'] <= r['cost']
                        or not 0 <= v['dealt'] < 3000):
                    raise ValueError('illegal arc outcomes')


def seal(record, directory=None):
    split, part = record['split'], record['part']
    verify(record, split, part)
    def write(path):
        path.write_text(json.dumps(record, sort_keys=True, separators=(',', ':'),
                                   allow_nan=False)+'\n', encoding='utf8', newline='\n')
    location = old.prev.project_data.publish('simulations', f'ab-arc-{split}-{part}', write,
                                             directory=directory)
    old.prev.project_data.verify(location.parent)
    return location
