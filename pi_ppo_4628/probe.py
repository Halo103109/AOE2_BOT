"""Tick-zero public compatibility check. No session step, outcome, rollout or archive."""
from copy import deepcopy

from training.loop import actions, data, games, pool, trace
from training.loop.protocol import digest, require

from . import registration as reg


def python_backend():
    from sim import native
    from sim.native import ai, combat, command, economy, research
    handles = (native.current(), ai.current_ai(), combat.current(), command.current(),
               economy.current(), research.current())
    require(all(handle is None for handle in handles), 'unregistered native backend')


def _seats(actors, rules, book, opponent):
    """Exercise each offered production choice on its own fresh copy of the initial state."""
    from sim.session.orders import prepare
    config = reg.target()
    job, = games.schedule(config['cases'], [reg.QA_SEED], ['rule'], [opponent],
                          salt=reg.QA_SALT, split='train', stage='fixture', mirrors=(False,))
    run, _ = games.setup(actors, job, rules=rules, book=book, source='diagnostic',
                         period=config['settings']['period'])
    session = run.session
    seats = []
    for seat in session.seats:
        row = run.preview(seat)
        data._features(row)
        choices = row['state']['choices']
        require(len(row['mask']) == len(actions.ACTIONS) == 40 and sorted(row['orders']) == choices
                and row['suggested'] in choices and max(choices) < len(actions.PRODUCTION),
                'unexpected legal menu, stance or suggestion')
        executions = []
        for action in choices:
            orders = row['orders'][action]
            batch = prepare(session.observe(seat), orders, 4096)
            # World.issue is the simulator's command executor. Use it only on a
            # disposable copy, after the visible decision, without advancing time.
            world = deepcopy(session._world)
            start = len(world.events)
            receipts = world.issue({seat: batch})
            charges, = trace.Payments().attribute([dict(tick=0, seat=seat, issued=orders)],
                                                  world.events[start:], [world.observe(seat)])
            lines = []
            for order, (owner, actor, reason), charge in zip(batch, receipts, charges, strict=True):
                require((owner, actor) == (seat, order.actor) and not reason,
                        f'fixture command refused at seat {seat}, choice {action}: {reason}')
                if order.verb == 'train' and order.item in actions.LINES:
                    require(charge['status'] == 'paid' and sum(charge['cost']) > 0, 'unpaid production')
                    lines.append(order.item)
            require(world.tick == 0, 'fixture clock advanced')
            executions.append(dict(choice=action, orders=digest(orders), receipts=digest([list(r) for r in receipts]),
                                   charges=digest(charges), accepted=len(batch), lines=lines))
        seats.append(dict(seat=seat, x=len(row['x']), visible=digest([row['x'], row['state']]),
                          mask=len(row['mask']), choices=choices, suggested=row['suggested'],
                          options=len(row['state']['tables']['options']), execution=executions))
    require(any(e['lines'] for e in seats[0]['execution']) and session.tick == 0 and not run.tape,
            'missing production evidence or unexpected simulation')
    return seats


def fixture(actors, rules, book):
    python_backend()
    cases = {name: _seats(actors, rules, book, name) for name in reg.target()['known']}
    return dict(interface=reg.interface(), terminal=reg.reward(), cases=cases, ticks=0,
                backend='python', training_eligible=False)


def check(engine, profile):
    from pi_match import contract
    from tools import loop_reference
    from training.loop import engines
    engines.checkout(engine, reg.PIN)
    loop_reference.use_engine(engine)
    engines.running(reg.PIN)
    python_backend()
    require(pool.build_id() == reg.SOURCES, 'unregistered loop, siege or simulator sources')
    study = loop_reference.build(reg.target(), profile)
    require(contract.ordered_profile(study.rules, study.book) == reg.ORDERED,
            'expected original siege-course-v4 profile key order')
    require((study.engine, study.reference, study.id) == (reg.ENGINE, reg.REFERENCE, reg.STUDY),
            'wrong engine, policy reference or study identity')
    report = fixture(study.pool(), study.rules, study.book)
    require(digest(report) == reg.CONTROL, 'tick-zero visible state, menu or execution differs from public control')
    return study, report
