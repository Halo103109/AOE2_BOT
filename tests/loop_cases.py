"""Small deterministic protocol fixtures. Never use these as training examples."""
from importlib.util import find_spec
from itertools import count
import unittest

from training.loop import comparison
from training.loop.branches import EXECUTION, _production
from training.loop.rewards import bounds
from training.loop.runner import Runner
from training.loop.splits import partition
from training.loop.protocol import digest

def simulator_available():
    # An uninitialized gitlink can look like a Python namespace package.
    # Probe the actual required modules. Do not catch import-time faults in
    # an existing implementation: a broken simulator must fail its tests.
    return find_spec('sim') is not None and all(
        find_spec(name) is not None for name in ('sim.rules', 'sim.session'))


SIM = unittest.skipUnless(simulator_available(), 'initialize AOE2_sim (sim.rules and sim.session)')
ENGINE = digest('synthetic-engine')
REFERENCE = digest('synthetic-pool')


def executed(row, paid=None, *, orders=None):
    """A hand-written receipt of one decision window. By default each action buys something else."""
    action = row['action']
    bought = [[f'item-{action}' if paid is None else paid, 'train', [0, 10, 0, 0]]] if paid != '' else []
    issued = digest(['issued', action if orders is None else orders])
    lines, n = digest(bought), len(bought)
    return dict(schema=EXECUTION, stop=row['stop'], complete=True, production=_production(action),
                submitted=1, accepted=1, rejected=0, accepted_digest=issued, paid=n, paid_digest=lines,
                line_paid=n, line_paid_digest=lines, turns=[[0, issued, lines, []]],
                ending=None if row['target'] == 'unresolved' else 'conquest')


def q_audits(split, salt, openings=2, targets=('win', 'loss')):
    """Complete intervention audits of independent openings, one start each. No rows."""
    names = (n for n in (f'audited-{i}' for i in count()) if partition(n, salt) == split)
    out = []
    for seed, family in zip(range(openings), names):
        match, tick = digest([family, 'match']), 60
        trials = [dict(action=k, target=e, stop=tick+30, match=digest([match, tick, [(1, k)]]),
                       final=digest([match, k, e]), order_digest=digest(['order', k]))
                  for k, e in enumerate(targets)]
        trials = [dict(t, execution=executed(t)) for t in trials]
        out.append(dict(source='sim-branch', family=family, split=split, seed=int(family.split('-')[1]),
                        tick=tick, continuation=digest('rule'), match=match, legal=list(range(len(targets))),
                        start=digest([family, 'start']), seat=1, censored='unresolved' in targets,
                        bounds={str(k): list(bounds(e)) for k, e in enumerate(targets)},
                        comparison=comparison.compare(trials), count=len(trials), attempts=trials))
    return out


def scenario(limit=12, decisive=False):
    config = {
        'schema': 'sim.scenario.v1', 'hz': 2, 'limit_s': limit, 'map': ['.'*48 for _ in range(30)],
        'slots': [dict(id=1, stock=[600, 600, 600, 50], age=2), dict(id=2, age=2)],
        'units': [dict(label='tc', owner=1, kind='town_center', pos=[6, 6]),
                  dict(label='ar', owner=1, kind='range', pos=[11.5, 6.5]),
                  dict(label='ar2', owner=1, kind='range', pos=[15.5, 6.5]),
                  dict(label='army', owner=1, kind='archer', pos=[18.5, 8.5]),
                  dict(label='red', owner=2, kind='skirmisher', pos=[23.5, 8.5])]}
    if decisive:
        config['victory'] = 'last_standing'
        config['units'][-2]['kind'] = 'knight'
        config['units'][-1].update(hp=1, pos=[19.5, 8.5])
    return config


def micro(config=None, subject=None, **kwargs):
    opts = dict(mode='scenario', seed=81, family='synthetic-micro', salt='test',
                source='synthetic', interval=3, engine=ENGINE)
    opts.update(kwargs)
    slots = {1: dict(kind='base', tactics=True) if subject is None else subject, 2: dict(kind='hold')}
    return Runner(scenario() if config is None else config, slots, **opts)


def complete(run):
    while not run.session.done:
        run.step()
    return run
