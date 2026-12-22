"""Paired simulator experiment on holding a production option during unseen raids."""
from copy import deepcopy
from itertools import product

from tools import net_reward_arena as arena, net_reward_delay as delay, net_study as study

MODULES = [*delay.MODULES, 'net_risk_response']
# Numbers index the two ranges in local north/south order. V is the town center.
OPEN = {'hold': (), 'worker': ('V',), 'army': (0, 1), 'one': (0,),
        'mixed': (0, 'V'), 'wait36': (), 'wait_seen': (), 'split36': (0,), 'split_seen': (0,)}
REACTIVE = ('wait36', 'wait_seen', 'split36', 'split_seen')
HORIZONS = (arena.TRAIN_END, arena.EXTENDED, arena.FOLLOW)


def protocol(*, smoke=False):
    jobs = []
    base = 773000 if smoke else 774000
    for _, x, n, seat in product(range(1 if smoke else 3), (32.5, 34.5, 37.5),
                                   (3, 4, 5), (1, 2)):
        if smoke and n != {32.5: 3, 34.5: 4, 37.5: 5}[x]:
            continue
        jobs.append(dict(seed=base+len(jobs), seat=seat, attackers=n, x=x))
    return dict(schema='ab.risk.options.v1', smoke=smoke, jobs=jobs,
                hidden=list(delay.FUTURES), policies=list(OPEN), times=list(HORIZONS),
                observe_every=arena.TICK_S, deadline=arena.TURN, enemy_departure=20,
                authority='none', primary='split_seen', reference='army',
                fixed='protect, no tech, one initial budget, one conditional purchase',
                compare='by opening and future, 144s capital, survivors, loss of all miners',
                requirement='quiet gains vs army; on each raid no additional wipes or decrease in '
                            'mean original survivors, paired capital lower bound >= 0 vs army',
                danger='no future flag, starting distance, opening seed or enemy schedule as input')


def response(policy, second, archers):
    """The controller may call this until it receives its one follow-up order."""
    if policy not in OPEN or second not in range(arena.TICK_S, arena.TURN+1, arena.TICK_S):
        raise ValueError('invalid policy or follow-up clock')
    if policy not in REACTIVE:
        return ()
    if second != arena.TURN and not (policy.endswith('_seen') and archers):
        return ()
    if not archers:
        return ('V',)
    return (1,) if policy.startswith('split') else (0, 1)


def buy(world, seat, labels, ranges, tc):
    from sim import Order
    if not labels:
        return []
    orders = [Order(tc if k=='V' else ranges[k], 'train',
                    item='villager' if k=='V' else 'skirmisher') for k in labels]
    result = world.issue({seat:orders})
    if len(result) != len(orders) or any(reason for _,_,reason in result):
        raise ValueError('unavailable production plan')
    receipts = []
    for _, key, _ in result:
        job = world.units[key].queue[-1]
        receipts.append(dict(second=world.time, unit=job.item, paid=list(job.spent),
                             duration=job.ticks/world.hz))
    return receipts


def branch(world, seat, future, policy):
    start = world.observe(seat)
    ranges = [u.id for u in sorted(start.own, key=lambda u:(u.pos[1], u.id)) if u.kind=='range']
    tc, = (u.id for u in start.own if u.kind == 'town_center')
    originals = {u.id for u in start.own if u.kind == 'villager'}
    receipts = buy(world, seat, OPEN[policy], ranges, tc)
    follow = visible = loss = None
    history = []
    points = {}
    for sec in range(arena.TICK_S, arena.FOLLOW+1, arena.TICK_S):
        point = delay._advance(world, seat, future, sec)
        view = world.observe(seat)
        seen = arena.observe(view)[7]
        if visible is None and seen:
            visible = sec
        survivors = len(originals.intersection(u.id for u in view.own))
        if loss is None and survivors < len(originals):
            loss = sec
        if sec <= arena.TURN:
            history.append(seen)
            if follow is None:
                orders = response(policy, sec, seen)
                if orders:
                    follow = sec
                    receipts.extend(buy(world, seat, orders, ranges, tc))
        if sec in HORIZONS:
            point['original'] = survivors
            points[str(sec)] = point
    if (policy in REACTIVE) != (follow is not None):
        raise ValueError('incomplete decision')
    return dict(receipts=receipts, follow=follow, sightings=history, seen=visible, first_loss=loss,
                times=points)


def play(job, rules, _book, _model):
    seat = job['seat']
    world = arena.create(rules, 'quiet', job['seed'], seat)
    for n in range(job['attackers']):
        world.spawn(3-seat, 'archer', arena.point(seat, (job['x'], 13.+n*.7)))
    x = arena.observe(world.observe(seat))
    if x[7] or x[0]+x[1]:
        raise ValueError('unexpected early warning or army')
    start = world.checksum()
    results = {future:{p:branch(deepcopy(world), seat, future, p) for p in OPEN}
               for future in delay.FUTURES}
    if world.checksum()!=start:
        raise ValueError('opening changed')
    return dict(checksum=start, initial=arena.ledger(world,seat), x=x, results=results)


if __name__ == '__main__':
    p = study.options(__doc__)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    study.run(args, protocol(smoke=args.smoke), MODULES, play)
