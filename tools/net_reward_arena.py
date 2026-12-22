"""Two decisions about a contested mine. Only AOE2_sim runs the branches.

The fixture is a duel. All directions use the tested seat's local coordinates.
The observation is public information for that seat; only the referee sees values.
"""
from copy import deepcopy
from itertools import product
from math import dist
import random


WIDTH, HEIGHT = 48, 22
HOME, FRONT, ROAD, REAR = (13., 11.), (35., 11.), (15., 11.), (7., 11.)
TICK_S, TURN, TRAIN_END, EXTENDED, FOLLOW = 2, 36, 72, 108, 144
FAMILIES = ('exposed', 'incursion', 'ambush', 'reserve', 'quiet')
POSTURES = ('attack', 'protect', 'regroup', 'idle')
PRODUCTION = ('save', 'worker', 'army')
STARTS = tuple(product(PRODUCTION, POSTURES))
TROOPS = ('archer', 'skirmisher', 'scout', 'spearman')
FEATURES = ('own_archer', 'own_skirm', 'own_villager', 'own_archer_hp', 'own_skirm_hp',
            'front', 'in_rear', 'visible_archer', 'visible_skirm', 'visible_scout',
            'visible_worker', 'visible_fort', 'near_home', 'near_troops', 'near_mine',
            'working', 'hurt_worker', 'under_fort', 'queued', 'time')


def point(seat, xy):
    return (WIDTH-xy[0], xy[1]) if seat == 2 else tuple(xy)


def create(rules, family, seed, seat, *, hz=4):
    """Vary initial armies, working population, and local positions by seed."""
    from sim import World, Grid, Slot, Order
    if family not in FAMILIES or seat not in (1, 2):
        raise ValueError('unknown fixture')
    rng = random.Random(seed)
    enemy = 3 - seat
    world = World(Grid(['.' * WIDTH] * HEIGHT),
                  [Slot(i, i, (70, 120, 45, 0), age=3, civ='byzantines',
                        facing=1 if i == 1 else -1) for i in (1, 2)],
                  rules=rules, hz=hz, limit_s=FOLLOW, victory='conquest',
                  trace=False, seed=seed)

    def spawn(owner, kind, xy):
        world.spawn(owner, kind, point(seat, xy))

    def squad(owner, kind, n, x, y=11.):
        for i in range(n):
            shift = (i%2)*.72
            spawn(owner, kind, (x+shift+rng.uniform(-.20, .20),
                               y+.73*(i-(n-1)*.5)+rng.uniform(-.10, .10)))

    gold = {}
    for i in (seat, enemy):
        def place(x, y):
            return point(1 if i == seat else 2, (x, y))
        spawn(i, 'town_center', place(4, 11))
        spawn(i, 'mining_camp', place(10, 11))
        spawn(i, 'outpost', place(20.5, 7.5))
        for y in (7.5, 14.5):
            spawn(i, 'range', place(8.5, y))
        for y in (3, 6, 16, 19):
            spawn(i, 'house', place(3, y))
        target = place(*HOME)
        gold[i] = world.resource('gold', point(seat, target), 2000)
        for j in range(rng.randint(4, 6)):
            spawn(i, 'villager', place(11.8, 9.5+j*.58))

    force = rng.randint(3, 5)
    if family in ('exposed', 'ambush'):
        squad(seat, 'archer', force, rng.choice((29.5, 30., 30.5)))
        if family == 'ambush':
            spawn(enemy, 'castle', (33., 6.))
            squad(enemy, 'skirmisher', rng.randint(1, 3), 34.)
        else:
            squad(enemy, 'archer', rng.randint(0, 2), 36.5, 13.)
    elif family == 'quiet':
        spawn(enemy, 'castle', (33., 6.))
    else:
        squad(seat, 'archer', force if family == 'incursion' else 0, 15.)
        squad(enemy, 'archer', rng.randint(2, 4) if family == 'incursion' else rng.randint(3, 5),
              20.5 if family == 'incursion' else 23.)
        if family == 'incursion':
            squad(enemy, 'scout', rng.randint(0, 1), 21., 10.)
    orders = {i: [Order(u.id, 'gather', world.resource_handle(i, gold[i]))
                  for u in world.observe(i).own if u.kind == 'villager'] for i in (seat, enemy)}
    if any(reason for _, _, reason in world.issue(orders)):
        raise ValueError('miner was not assigned')
    return world


def observe(view):
    """Fixed tactical waypoints are part of the exercise. No hidden enemy positions."""
    troops = [u for u in view.own if u.kind in TROOPS]
    miners = [u for u in view.own if u.kind == 'villager']
    home, target = (point(view.owner, p) for p in (HOME, FRONT))
    seen = [c for c in view.visible if c.owner not in view.allies]
    foes = [c for c in seen if c.kind in TROOPS]
    forts = [c for c in seen if c.kind in ('castle', 'tower')]
    values = [sum(u.kind == k for u in view.own) for k in ('archer','skirmisher','villager')]
    values += [sum(u.hp for u in troops if u.kind == k)/30 for k in ('archer','skirmisher')]
    values += [sum(dist(u.pos, target) <= 9 for u in troops),
               sum(dist(u.pos, home) > 6 and dist(u.pos, target) > 19 for u in troops)]
    values += [sum(c.kind == k for c in seen) for k in ('archer','skirmisher','scout','villager')]
    values += [len(forts), sum(dist(home,c.pos) <= 10 for c in foes),
               sum(any(dist(c.pos,u.pos) <= 5 for u in troops) for c in foes),
               sum(dist(u.pos,home) <= 5 for u in troops),
               sum(u.order.verb == 'gather' for u in miners), sum(u.hp < 25 for u in miners),
               sum(any(dist(u.pos,f.pos) < 10 for f in forts) for u in troops),
               sum(len(u.queue) for u in view.own if u.kind == 'range'), view.tick/view.hz/TURN]
    if len(values) != len(FEATURES):
        raise ValueError('observation drift')
    return [round(v, 5) for v in values]


def own(view, posture, production='save'):
    """Choose what to pay for once. Idling also cancels prior movement."""
    from sim import Order
    home, front, road, rear = [point(view.owner, p) for p in (HOME, FRONT, ROAD, REAR)]
    threats = [c for c in view.visible if c.owner not in view.allies and c.kind in TROOPS
               and dist(c.pos,home) <= 10]
    if production not in PRODUCTION or (production != 'save' and view.tick):
        raise ValueError('recruitment outside the first decision')
    for u in view.own:
        if u.kind == 'villager' and u.order.verb == 'idle' and view.resources:
            site = min(view.resources, key=lambda r: dist(r[2], home))
            yield Order(u.id, 'gather', site[0])
        if production == 'worker' and u.kind == 'town_center' and not u.queue:
            yield Order(u.id, 'train', item='villager')
        if production == 'army' and u.kind == 'range' and not u.queue:
            yield Order(u.id, 'train', item='skirmisher')
        if u.kind not in TROOPS:
            continue
        if posture == 'idle':
            order = Order(u.id, 'idle')
        elif posture == 'regroup':
            order = (Order(u.id, 'guard') if dist(u.pos,rear) < 2 else
                     Order(u.id, 'move', point=rear))
        elif posture == 'attack':
            order = Order(u.id, 'assault', point=front)
        elif posture == 'protect':
            if threats:
                target = min(threats, key=lambda c: (dist(c.pos,home),c.hp,c.id))
                order = Order(u.id, 'attack', target.id)
            elif dist(u.pos,road) > 3:
                order = Order(u.id, 'assault', point=road)
            else:
                order = Order(u.id, 'guard')
        else:
            raise ValueError('unknown posture')
        if u.order != order:
            yield order


def opposition(view, seat, raid_at):
    from sim import Order
    for u in view.own:
        if u.kind not in TROOPS:
            continue
        if view.tick >= raid_at*view.hz:
            action = Order(u.id, 'assault', point=point(seat, HOME))
        else:
            action = Order(u.id, 'guard')
        if u.order != action:
            yield action

def step(world, seat, family, posture, until, production='save'):
    """Advance at the same cadence for every choice, confirming payments and orders."""
    from sim.economy import audit
    enemy = 3 - seat
    raid_at = {'incursion': 0, 'exposed': TRAIN_END, 'ambush': TRAIN_END, 'reserve': 20, 'quiet': FOLLOW}[family]
    while world.time < until:
        if world.outcome:
            raise ValueError('early game end, training labels would be mismatched')
        orders = {seat: list(own(world.observe(seat), posture, 'save' if world.tick else production)),
                  enemy: list(opposition(world.observe(enemy), seat, raid_at))}
        if not world.tick and sum(o.verb == 'train' for o in orders[seat]) != PRODUCTION.index(production):
            raise ValueError('recruitment not paired')
        failures = [r for r in world.advance(orders, until=world.time+TICK_S) if r[2]]
        if failures:
            raise ValueError(f'unexpected action rejection {failures[:2]}')
    audit(world)
    if world.time != until:
        raise ValueError('unequal comparison time')
    return ledger(world, seat)


def ledger(world, seat):
    """Referee only. Avoid credit for saving resources instead of queueing units."""
    from sim.run import report
    end = report(world)
    both = []
    for slot in (seat, 3-seat):
        r = end['players'][str(slot)]
        units = [u for u in world.units.values() if u.owner == slot]
        queued = sum(sum(job.spent) for u in units for job in u.queue)
        cargo = sum(u.cargo for u in units)
        both.append(dict(loss=r['loss_value'], hp=r['hp_value'], stock=sum(r['stock']),
                         paid=queued, cargo=cargo, miners=r['alive'].get('villager', 0),
                         delivered=sum(r['totals'].get('delivered', ())),
                         military=sum(r['alive'].get(k, 0) for k in TROOPS),
                         made=r['produced'].get('skirmisher', 0), workers=r['produced'].get('villager', 0)))
    return dict(time=end['time'], own=both[0], other=both[1])


def simulate(world, seat, family, *, second=POSTURES):
    """Copy before every choice. All continuations after 72 s use the same plans."""
    history = []
    initial = ledger(world, seat)
    x = observe(world.observe(seat))
    start = world.checksum()
    for production, first in STARTS:
        middle = deepcopy(world)
        point1 = step(middle, seat, family, first, TURN, production)
        if (point1['own']['made'] != 2*int(production == 'army') or
                point1['own']['workers'] != int(production == 'worker')):
            raise ValueError('recruitment was not completed')
        inputs = observe(middle.observe(seat))
        ref = middle.checksum()
        branches = []
        for after in second:
            end = deepcopy(middle)
            point2 = step(end, seat, family, after, TRAIN_END)
            extra = step(end, seat, family, 'protect', EXTENDED)
            tail = step(end, seat, family, 'protect', FOLLOW)
            branches.append(dict(action=after, end=point2, extra=extra, tail=tail, checksum=end.checksum()))
        if ref != middle.checksum():
            raise ValueError('mutated shared state')
        history.append(dict(production=production, action=first, middle=point1,
                            x=inputs, checksum=ref, branches=branches))
    if start != world.checksum():
        raise ValueError('mutated origin')
    return dict(start=start, initial=initial, x=x, history=history)
