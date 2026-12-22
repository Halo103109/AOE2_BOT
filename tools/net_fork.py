"""Same-position order experiments. Only AOE2_sim worlds can be forked here."""
from copy import deepcopy
from dataclasses import replace

from tools import net_league as lab, net_opening, net_match_policy as policy, net_branch_value

HORIZON = 180
COOLDOWN = 45
PERIOD = 3
MAX_ORDERS = 4
DIV = (1, 1, 1, 1, 1, 1, 50, 5, 25, 1, 1, 60)
NAMES = ('archer', 'skirmisher')


def encode(raw):
    if (len(raw) != len(DIV) or any(type(n) is not int for n in raw)
            or any(n < 0 for i, n in enumerate(raw) if i != 9)):
        raise ValueError('expected integral seat observation')
    return [min(15, max(0, v-(600 if i == 11 else 0))//d)
            for i, (v, d) in enumerate(zip(raw, DIV))]


def eligible(order):
    """Allow a study even with 2/3 archers or little wood. Do not skip legality."""
    x, budget = order['inputs'], order['budget']
    return (order['item'] == 'archer' and x[2] >= 2 and x[2] > 2*x[3] and x[7] >= 2
            and budget[0] >= 69 and budget[1] >= 26 and budget[2] >= 45
            and not set(order['blocked'])-{'mass', 'food', 'wood'})


def observe(view, order):
    """All features are available at decision time, before either action is applied."""
    if (view.tick != order['tick'] or view.age != 2 or view.civ != 'byzantines'
            or not eligible(order)):
        raise ValueError('invalid decision point')
    target, x = policy.observe(view)
    if (target, x) != (order['target'], order['inputs']):
        raise ValueError('target or roster drift')
    intel = {u.id: u for u in view.memory if 0 <= view.tick-u.tick <= policy.MEMORY_S*view.hz}
    intel.update((u.id, u) for u in view.visible)
    scouts = sum(u.owner == target and u.kind in ('scout', 'light_cavalry', 'hussar')
                 for u in intel.values())
    raw = [x[2], x[3], x[6], x[7], x[5], scouts, *view.stock[:3],
           view.limit-view.pop, sum(len(u.queue) for u in view.own), view.tick//view.hz]
    return dict(raw=raw, x=encode(raw), target=target, actor=order['actor'],
                tick=order['tick'], prior_x=x, scores=order['scores'],
                blockers=order['blocked'], budget=order['budget'])


def redirected(actions, slot, actor, item):
    """Do not change issue time, producer, any other order, or any other seat."""
    row = actions[slot]
    indices = [i for i, o in enumerate(row) if o.actor == actor]
    if len(indices) != 1 or item not in NAMES:
        raise ValueError('ambiguous producer or option')
    i = indices[0]
    if row[i].verb != 'train' or row[i].item != 'archer':
        raise ValueError('not an existing archer request')
    return {**actions, slot: (*row[:i], replace(row[i], item=item), *row[i+1:])}


def _evidence(world, frame, name):
    actor = frame['actor']
    found = False
    for event in world.events:
        if event['actor'] != actor or event['tick'] < frame['tick']:
            continue
        if event['event'] == 'queued':
            if found:
                break
            if event['tick'] != frame['tick'] or event['item'] != name:
                raise ValueError('production order was not accepted')
            found = True
        elif found and event['event'] in ('interrupted', 'cancelled'):
            break
        elif found and event['event'] == 'trained':
            if event['kind_name'] not in (('archer', 'crossbowman') if name == 'archer'
                                          else ('skirmisher', 'elite_skirmisher')):
                raise ValueError('unrelated training completion')
            return dict(tick=event['tick'], kind=event['kind_name'])
    if not found:
        raise ValueError('no queue receipt at the intervention')
    return None


def _measure(world, frame, name):
    from sim.run import report
    result = report(world)
    if result['status'] == 'running':
        if world.tick != frame['tick'] + HORIZON*world.hz:
            raise ValueError('wrong truncation time')
        result.update(status='timeout', reason='branch horizon')
    return dict(report=result, trained=_evidence(world, frame, name), checksum=world.checksum())


def branch(world, governors, actions, slot, frame, end, item):
    from sim.run import run
    fork, bots = deepcopy((world, governors))
    if fork.checksum() != frame['start']:
        raise ValueError('fork lost world state')
    orders = redirected(actions, slot, frame['actor'], item)
    fork.advance(orders, until=(world.tick+world.hz*PERIOD)/world.hz)
    run(fork, bots, interval=PERIOD, until=end/world.hz)
    return _measure(fork, frame, item)


def generate(game, rules, book, model, *, profile="league", verify_reference=False, until=1800, cap=MAX_ORDERS):
    """Run the uninterrupted bow trajectory once, sharing its endpoints across forks."""
    from sim.match import Match, setup
    from sim.economy import audit
    if (lab.identify(game) != lab.REFERENCE or game['map'] != 'open' or type(until) is not int
            or not 0 < until <= 3600 or until % PERIOD or type(cap) is not int or not 1 <= cap <= 16):
        raise ValueError('expected a valid passive opening')
    slot = game['slot']
    names = {lab.REFERENCE: 'balanced', 'sim-skirm': 'boom', 'sim-raid': 'rush'}
    cfg = Match(teams=tuple(game['teams']), terrain=game['map'], cap=200,
                limit_s=until+HORIZON, strategies=tuple(names[n] for n in game['players']),
                interval=PERIOD, stock=(200, 200, 100, 200), civs=('byzantines',)*len(game['teams']))
    world, gov = setup(cfg, seed=game['seed'], rules=rules, book=net_opening.opening(book, profile), trace=True)
    log, samples, pending = [], [], {}
    if profile == 'league':
        brains = dict(gov)
        brains[slot] = policy.attach(gov[slot], lab.REFERENCE, model, log)
    else:
        gov = {k: (v if v.name == 'rush' else net_opening.Opening(
                   v, profile, model if k == slot else None, log if k == slot else None))
               for k, v in gov.items()}
        brains = gov
    resume = 0
    while world.outcome is None:
        if not pending and (world.tick >= until*world.hz or len(samples) == cap
                            or world.players[slot].age > 2 or world.players[slot].defeated):
            break
        views = {k: world.observe(k) for k in sorted(brains) if not world.players[k].defeated}
        before = len(log)
        actions = {k: tuple(brains[k](v)) for k, v in views.items()}
        if (len(log) > before and resume <= world.tick < until*world.hz
                and len(samples) < cap and eligible(log[-1])):
            frame = observe(views[slot], log[-1])
            frame['start'] = world.checksum()
            end = world.tick+HORIZON*world.hz
            # Dropping past observer events from the copy cannot affect the world.
            previous = world.events
            try:
                world.events = []
                alt = branch(world, gov, actions, slot, frame, end, 'skirmisher')
                control = branch(world, gov, actions, slot, frame, end, 'archer') if verify_reference else None
            finally:
                world.events = previous
            if frame['start'] != world.checksum():
                raise ValueError('future contaminated the running reference')
            pending[end] = dict(frame=frame, skirm=alt, control=control)
            samples.append(pending[end])
            resume = world.tick+COOLDOWN*world.hz
        world.advance(actions, until=(world.tick+PERIOD*world.hz)/world.hz)
        for end in list(pending):
            if world.tick != end and world.outcome is None:
                continue
            pair = pending.pop(end)
            base = _measure(world, pair['frame'], 'archer')
            check = pair.pop('control')
            if verify_reference and check != base:
                raise ValueError('replayed control drifted from the uninterrupted reference')
            pair.update(bow=base, delta=net_branch_value.evaluate(
                base['report'], pair['skirm']['report'], slot=slot))
    audit(world)
    if pending:
        raise ValueError('incomplete simulated forks')
    return dict(schema='ab.forks.v1', source='simulation', game=game, profile=profile, hz=world.hz,
                opportunity_cap=cap, order_cutoff=until, horizon=HORIZON,
                verified_reference=verify_reference, orders=len(log), samples=samples)
