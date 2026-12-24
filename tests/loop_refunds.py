"""Real buildings, renewals, refunds and completions for test_loop_q_payments.

fork() plays the reported intervention with the ordinary Runner: both arms place a house, the
second also trains an archer, and the shared controller may cancel the house later. record()
does that on the pinned external engine in its own process and asks its compare_forks too.
"""
from __future__ import annotations

import json

import loop_cases
from training.loop import comparison, data
from training.loop.branches import intervene
from training.loop.protocol import digest
from training.loop.runner import Binding, Runner
from training.loop.trace import PAYMENT, Payments

# When the house is cancelled (None: never) and when the last enemy is attacked.
CASES = dict(refunded=(2, 6), kept=(None, 6), finished=(None, 70), late=(60, 70))


class House:
    """Sees only its own View. Places a house, may cancel it, then ends the game."""
    def __init__(self, cancel, strike):
        self.cancel, self.strike = cancel, strike

    def __call__(self, view):
        from sim.model import Order
        own = {k: next((u.id for u in view.own if u.kind == k), None) for k in ('villager', 'house', 'knight')}
        if view.tick == 0:
            return (Order(own['villager'], 'build', item='house', point=(6., 12.)),)
        if view.tick == self.cancel and own['house']:
            return (Order(own['house'], 'cancel_build'),)
        if view.tick == self.strike and view.visible:
            return (Order(own['knight'], 'attack', view.visible[0].id),)
        return ()


def scene():
    config = loop_cases.scenario(limit=60, decisive=True)
    config['units'][-2]['pos'], config['units'][-1]['pos'] = [18.5, 8.5], [22.5, 8.5]
    config['units'].append(dict(label='worker', owner=1, kind='villager', pos=[8.5, 12.]))
    config['systems'] = dict(construction={})
    return config


def runner(case):
    key = digest(['house', *CASES[case]])
    return Runner(scene(), {1: dict(kind='base', scope='period', bottom=key), 2: dict(kind='hold')},
                  mode='scenario', seed=81, family='house', salt='test', source='sim', interval=1, period=60,
                  engine=loop_cases.ENGINE, bindings={key: Binding(key, lambda: House(*CASES[case]))})


def fork(case, choices=(0, 2)):
    run = runner(case)
    return run, intervene(run, 1, choices)


def judged(run, rows):
    ds = data.dataset('q', episodes=[rows], reference=loop_cases.REFERENCE, engine=loop_cases.ENGINE,
                      salt=run.salt, split=run.partition)
    stats = data.validate(ds)
    return dict(comparison=ds['audits'][0]['comparison'], samples=stats['samples'],
                targets=[r['target'] for r in rows], stops=[r['stop'] for r in rows],
                finals=[r['final'] for r in rows], charged=[r['execution']['charged'] for r in rows],
                paid=[r['execution']['paid'] for r in rows], notes=[r['execution']['turns'][0][3] for r in rows])


def ledger_world():
    """One World in which every kind of debit ends in every way it can. Returns events and turns."""
    from sim.map import Grid
    from sim.model import Order, Slot
    from sim.world import World
    w = World(Grid.plain(40, 24), [Slot(1, age=3, stock=[2000]*4), Slot(2, age=3, stock=[0]*4)],
              hz=2, limit_s=400, systems=dict(construction={}))
    w.spawn(1, 'town_center', (6, 6))
    w.spawn(2, 'town_center', (34, 18))
    line, stable = w.spawn(1, 'range', (11.5, 6.5)), w.spawn(1, 'stable', (15.5, 6.5))
    w.spawn(1, 'mill', (20, 14))
    farms = [w.spawn(1, 'farm', (x, 18)) for x in (20, 25)]
    hands = [w.spawn(1, 'villager', (4.+3*i, 11.)) for i in range(3)]
    hands += [w.spawn(1, 'villager', (x, 16.2)) for x in (20., 25.)]
    for farm in farms:
        w.nodes[w.units[farm].resource_id].amount = 0
    turns, first = [], len(w.events)

    def play(orders, ticks=1):
        turns.append((w.tick, {1: [dict(actor=o.actor, verb=o.verb, item=o.item) for o in orders]}))
        w.issue({1: orders})
        for _ in range(ticks):
            w.step()

    def houses():
        return [u.id for u in w.units.values() if u.kind == 'house' and u.builders_needed]
    play([Order(hands[0], 'build', item='house', point=(4., 14.)),
          Order(hands[1], 'build', item='house', point=(8., 14.)),
          Order(hands[2], 'build', item='house', point=(12., 14.)),
          Order(hands[3], 'renew', farms[0]), Order(hands[4], 'renew', farms[1]),
          Order(line, 'train', item='archer'), Order(stable, 'train', item='scout')], 2)
    one, two, _ = houses()
    play([Order(line, 'train', item='skirmisher'), Order(one, 'cancel_build'), Order(farms[0], 'cancel_build'),
          Order(stable, 'cancel'), Order(hands[0], 'build', item='castle', point=(4., 14.))], 1)
    w.kill(w.units[two], 2)
    play([Order(line, 'cancel_job', 1), Order(hands[0], 'move', point=(5., 11.))], 200)
    return w, w.events[first:], turns


def ends(charge):
    """A comparable summary of one charge, whichever of the two trackers wrote it."""
    if charge['status'] != 'paid':
        return charge['status'].replace('_', '-')
    how = [k for k in ('refund', 'completed', 'lost') if charge[k] is not None]
    refund = charge['refund'] and [charge['refund']['tick'], list(charge['refund']['amount'])]
    return [list(charge['cost']), how, refund]


def attributed(events, turns):
    """The BOT tracker fed turn by turn, as the Ledger does."""
    tracker, out = Payments(), []
    clocks = [t for t, _ in turns]+[float('inf')]
    for (tick, orders), later in zip(turns, clocks[1:], strict=True):
        part = [e for e in events if tick <= e['tick'] < later]
        out += tracker.attribute([dict(tick=tick, seat=1, issued=orders[1])], part, ())
    return [[ends(c) for c in batch] for batch in out]


def record(out):
    from tools import rl_training_eligibility as rl
    facts = dict(engine=rl.engine_fingerprint(), cases={})
    for case in CASES:
        run, rows = fork(case)
        referees = []
        for row in rows:
            arm = run.fork()
            arm.step({1: row['action']})
            while not arm.session.done:
                arm.step()
            if arm.session.checksum != row['final']:
                raise ValueError('a sibling did not repeat')
            origins = {str(k): dict(controller=digest(c), input='seat-view', assists=[], approximations=[],
                                    diagnostic=False) for k, c in arm.players.items()}
            referees.append(rl.export(arm.session.dumps(), family='house', origins=origins)['referee'])
        verdict = rl.compare_forks(referees)
        facts['cases'][case] = dict(judged(run, rows), refusals=verdict['refusals'],
                                    payments=[[ends(p) for p in b['payments']] for b in verdict['branches']],
                                    reasons=[r['terminal']['reason'] for r in referees])
    _, events, turns = ledger_world()
    engine = [[ends(p) for p in batch[1]] for batch in rl._payments(events, turns)]
    facts['world'] = dict(engine=engine, bot=attributed(events, turns))
    (out/'facts.json').write_text(json.dumps(facts), encoding='utf8')
