"""Small deterministic protocol fixtures. Never use these as training examples."""
from importlib.util import find_spec
import unittest

from training.loop.runner import Runner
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
