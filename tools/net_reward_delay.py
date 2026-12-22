"""Separate a delayed purchase after scouting from never producing. No model fitting."""
from copy import deepcopy

from tools import net_reward_arena as arena, net_study as study

MODULES = ['net_reward_delay', 'net_reward_arena']
PATHS = ('now_worker', 'now_army', 'hold', 'later_worker', 'later_army')
FUTURES = ('quiet', 'raid', 'bypass')


def protocol(*, smoke=False):
    start, count = (768000, 4) if smoke else (768100, 40)
    return dict(schema='ab.reward.delay.v1', jobs=[
                    dict(seed=start+i, seat=i%2+1, attackers=3+(i//2)%3) for i in range(count)],
                smoke=smoke, decisions=[0,36], horizons=[72,108,144], fixed=list(PATHS),
                futures=list(FUTURES), policy='protect throughout, one budget',
                response='wait at time zero, army iff at least one enemy archer seen at 36s, else worker',
                purpose='paired diagnostic only; no training, no game orders',
                separate='same observation and world at t0; three subsequent enemy policies per seed')


def _buy(world, seat, plan):
    """Pay for at most one plan. Let the simulator validate food, capacity and queues."""
    from sim import Order
    building, item, count = {'worker':('town_center','villager',1),
                             'army':('range','skirmisher',2)}[plan]
    batch = [Order(u.id, 'train', item=item) for u in world.observe(seat).own
             if u.kind == building and not u.queue]
    if len(batch) != count or any(reason for _,_,reason in world.issue({seat:batch})):
        raise ValueError('delayed purchase unavailable')


def respond(visible):
    """One deterministic rule with no access to the future, ledger or scenario label."""
    return 'later_army' if visible[arena.FEATURES.index('visible_archer')] > 0 else 'later_worker'


def _advance(world, seat, future, until, production='save'):
    """Control for opponent path choice. Both raids start at 20 seconds."""
    if future != 'bypass':
        family = 'reserve' if future == 'raid' else 'quiet'
        return arena.step(world, seat, family, 'protect', until, production)
    from sim import Order
    from sim.economy import audit
    enemy = 3-seat
    home = arena.point(seat, arena.HOME)
    while world.time < until:
        team = world.observe(seat)
        view = world.observe(enemy)
        orders = {seat:list(arena.own(team, 'protect', 'save' if world.tick else production)),
                  enemy:[]}
        for u in view.own:
            if u.kind != 'archer':
                continue
            if world.time < 20:
                move = Order(u.id, 'guard')
            else:
                miners = [c for c in view.visible if c.owner == seat and c.kind == 'villager']
                if miners:
                    target = min(miners, key=lambda c:(arena.dist(c.pos, home), c.hp, c.id))
                    move = Order(u.id, 'attack', target.id)
                else:
                    move = Order(u.id, 'move', point=home)
            if u.order != move:
                orders[enemy].append(move)
        rejected = world.advance(orders, until=world.time+arena.TICK_S)
        if any(reason for _,_,reason in rejected):
            raise ValueError('rejected bypass order')
    audit(world)
    if world.time != until or world.outcome and world.time < arena.FOLLOW:
        raise ValueError('unexpected endpoint')
    return arena.ledger(world, seat)


def _outpost(world, seat):
    return sum(u.hp for u in world.observe(seat).own if u.kind=='outpost')


def _finish(world, seat, future, plan):
    if plan.startswith('later_'):
        _buy(world, seat, plan.split('_')[1])
    points = {}
    for t in (arena.TRAIN_END, arena.EXTENDED, arena.FOLLOW):
        point = _advance(world, seat, future, t)
        point['outpost_hp'] = _outpost(world, seat)
        own = point['own']
        if (own['made'] != 2*int(plan.endswith('_army')) or
                own['workers'] != int(plan.endswith('_worker'))):
            raise ValueError('unmatched purchases')
        points[str(t)] = point
    return points


def play(job, rules, _book, _model):
    seat = job['seat']
    world = arena.create(rules, 'quiet', job['seed'], seat)
    for n in range(job['attackers']):
        world.spawn(3-seat, 'archer', arena.point(seat, (34.5, 13.+n*.7)))
    start = world.checksum()
    x = arena.observe(world.observe(seat))
    if x[arena.FEATURES.index('visible_archer')] or x[0]+x[1]:
        raise ValueError('expected hidden enemy and no friendly army')
    results = {}
    for future in FUTURES:
        # Only the opponent order schedule differs, beginning at 20 seconds.
        outcomes = {}
        for production in ('worker','army','save'):
            w = deepcopy(world)
            _advance(w, seat, future, arena.TURN, production)
            if production == 'save':
                visible = arena.observe(w.observe(seat))
                before = w.checksum()
                for plan in ('hold','later_worker','later_army'):
                    outcomes[plan] = _finish(deepcopy(w), seat, future, plan)
                if before != w.checksum():
                    raise ValueError('mutated decision point')
            else:
                plan = 'now_'+production
                outcomes[plan] = _finish(w, seat, future, plan)
        results[future] = dict(visible=visible, choice=respond(visible), paths=outcomes)
    if start != world.checksum():
        raise ValueError('mutated start')
    return dict(checksum=start, initial=arena.ledger(world, seat), outpost_hp=_outpost(world, seat), x=x, results=results)


if __name__ == '__main__':
    p = study.options(__doc__)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    study.run(args, protocol(smoke=args.smoke), MODULES, play)
