"""Freeze both sampling laws and the entire greedy comparison before any results exist."""
from pathlib import Path

from pi_match import contract
from pi_ppo import plan as ppo
from pi_ppo_4628 import bridge, registration as reg
from training.loop import games, pool, study
from training.loop.protocol import require
from training.loop.splits import partition

FIRST = 2810000
SALT = 'ab-pi-explore-225-v1'
ARMS = {'control': 1., 'explore': 2.}
SUBJECTS = ('warm', *ARMS)
FAMILIES = 4
MIN_PAID_FAMILIES = 2


def protocol(device, batch, workers):
    config = bridge.protocol(ppo, device, batch, workers)
    # Match IDs include the salt. Use separate namespaces without changing the
    # RNG (seed, seat, counter, stream) or taking a dev family in either arm.
    salts = {name: SALT+'-'+name for name in ARMS}
    reserved = contract.exclusions() | {contract.SEED, contract.SMOKE_SEED, reg.QA_SEED}
    for group in study.assignments(reg.target()).values():
        reserved.update(group)
    require(max(reserved) < FIRST < reg.FIRST < reg.LEGACY_FIRST, 'overlapping seed range')
    train, dev = [], []
    for seed in range(FIRST, reg.FIRST):
        family = games.family(seed)
        splits = {partition(family, salt) for salt in (SALT, *salts.values())}
        if splits == {'train'} and len(train) < 8:
            train.append(seed)
        elif splits == {'dev'} and len(dev) < FAMILIES:
            dev.append(seed)
        if len(train) == 8 and len(dev) == FAMILIES:
            break
    require(len(train) == 8 and len(dev) == FAMILIES, 'insufficient independent openings')
    cases, opponents = config['cases'], config['opponents']
    require(opponents == ['pressure', 'range-pressure'] and len(cases) == 1, 'unregistered opponent slate')
    arms = {}
    for name, temp in ARMS.items():
        jobs = []
        for i, seed in enumerate(train):
            jobs.extend(games.schedule(cases, [seed], ['behavior'], [opponents[i % 2]], salt=salts[name],
                                       split='train', stage='ppo', mirrors=(bool(i & 2),)))
        require(len(jobs) == 8, 'wrong parent budget')
        arms[name] = dict(actor_temperature=temp, salt=salts[name], jobs=jobs)
    audit = list(games.schedule(cases, dev, SUBJECTS, opponents, salt=SALT, split='dev', stage='audit'))
    require(len(audit) == FAMILIES*len(opponents)*2*len(SUBJECTS), 'wrong comparison budget')
    return dict(config, schema='ab.pi-explore.v1', parent_schema=config['schema'],
                exploration=pool._tree(Path(__file__).parent), first=FIRST, before=reg.FIRST, salt=SALT,
                attempts=1, stream=1, arms=arms, audit=audit, openings=dict(train=train, dev=dev),
                gates=dict(run='sample', min_changed_paid_families=MIN_PAID_FAMILIES,
                           greedy='explore-differs-from-both-on-same-explore-row', explicit_audit=True),
                evaluation=dict(sampling=False, actor_temperature=1., unit='family',
                                balance='opponent-then-mirror', shared_clock=config['settings']['economy_s'],
                                diagnostic_only=True))
