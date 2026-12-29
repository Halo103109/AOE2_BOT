"""The whole train/dev prefix is determined without importing Torch or the simulator."""
from dataclasses import asdict
from pathlib import Path

from pi_match import contract
from pi_parallel.runner import Limits
from pi_ppo import plan as native
from pi_ppo_4628 import registration as abi
from training.loop import games, pool
from training.loop.protocol import digest, require

SCHEMA = 'ab.land-ppo.v1'
FLAGS = dict(native.FLAGS, original_game=False)
SIM = '1ef3afd4081ec8fc3359634e6574116927f86c98efd90321440e111a8ac1a669'
PPO = '04feb1c8dffc5ebc9184b002e5115254eede8dc39055cdf8006ee5250a29df44'
# Above the public match/smoke, below joint_review, four_net and both castle streams.
FIRST, BEFORE, MAX_ROUNDS = 2580000, 2690000, 1024
SALT = 'ab-land-ppo-258-v1'
DEFAULT = ('rule', 'pressure')
OPPONENTS = ('rule', 'pressure', 'economy', 'range-pressure', 'stable-pressure', 'screen-pressure')
GAME = dict(teams=[1, 2], terrain='open', ages=[1, 1], stock=[200, 200, 100, 150],
            spacing=36, cap=200, hz=2, interval=3, limit_s=5400)


def protocol(opponents=DEFAULT, *, device='cuda', batch=128, workers=4):
    base = native.protocol(device, batch, workers)
    require(digest(abi.PIN) == SIM and base['adapter'] == PPO, 'unregistered simulator or PPO adapter')
    require(len(opponents) == len(set(opponents)) == 2 and set(opponents) <= set(OPPONENTS),
            'choose two different public opponents')
    cfg = base['learner']
    settings = {k: base['settings'][k] for k in ('period', 'scope', 'tactics', 'reserve', 'siege',
                                                 'economy_s', 'gamma', 'lam')}
    require(settings['period'] == 15 and settings['scope'] == 'period' and not settings['tactics']
            and cfg['min_families'] == 8 and cfg['max_censored'] == base['limits']['max_timeout'] == .1
            and cfg['max_kl'] == .02 and digest(abi.SOURCES) == abi.ENGINE, 'unexpected native contract')
    entries = pool.builtin()
    bindings = {}
    for name in opponents:
        entry = entries[name]
        require(entry['origin'] in ('sim-proxy', 'visible-rule'), 'public controllers only')
        key = digest(dict(engine=abi.ENGINE, strategy=entry['strategy'], controller=entry['controller']))
        bindings[name] = dict(entry=entry, policy=key, weight=.5)
    require(len({b['policy'] for b in bindings.values()}) == 2, 'aliased opponents')
    case = dict(name='land-dark-1v1', game=GAME, lineup=['@', '?'])
    domain = dict(schema=SCHEMA, simulator=abi.PIN, engine=abi.ENGINE, sources=abi.SOURCES,
                  backend='python', cases=[case], interface=abi.interface(), settings=settings,
                  strategy=entries['base']['strategy'], opponents=list(opponents), bindings=bindings,
                  profile=dict(rules=abi.PIN['rules'], book=abi.PIN['openings']), actor_temperature=1.)
    reference = digest(domain)
    p = dict(**domain, **FLAGS, reference=reference, salt=SALT, first=FIRST, before=BEFORE,
             exclusions=contract.ALLOCATIONS, max_rounds=MAX_ROUNDS, stop_no_contrast=2,
             per_round=dict(train=12, dev=8, train_families=12, dev_families=2),
             initialization=dict(file=contract.FILE, adaptation=contract.SEAL, acceptance=contract.ACCEPTANCE,
                                 source_actor=contract.MODELS['warm'], copy='actor+actor-vocab',
                                 fresh_seed=258, resume_optimizer=False),
             terminal=abi.reward(), resources=asdict(Limits(workers=workers)),
             producer=pool._tree(Path(__file__).parent),
             **{k: base[k] for k in ('learner', 'workers', 'threads', 'adapter', 'limits',
                                      'verification', 'reward', 'critic')})
    p['study'] = digest(p)
    require({p['study'], reference}.isdisjoint({abi.STUDY, abi.REFERENCE, contract.STUDY, contract.REFERENCE}),
            'historical domain')
    return p


def schedules(p, rounds):
    require(type(rounds) is int and 1 <= rounds <= MAX_ROUNDS, 'expected 1..1024 cumulative rounds')
    require((p['schema'], p['salt'], p['first'], p['before']) == (SCHEMA, SALT, FIRST, BEFORE),
            'wrong opening namespace')
    blocked = contract.exclusions() | {contract.SEED, contract.SMOKE_SEED}
    seeds = games.allocate(FIRST, dict(train=12*rounds, dev=2*rounds), SALT)
    used = seeds['train'] + seeds['dev']
    require(len(set(used)) == len(used) == 14*rounds and max(blocked) < FIRST <= min(used)
            and max(used) < BEFORE < abi.QA_SEED < abi.FIRST < native.FIRST,
            'reserved or duplicate opening')
    attempts = []
    for i in range(rounds):
        train, dev = [], []
        for j, seed in enumerate(seeds['train'][12*i:12*i+12]):
            train.extend(games.schedule(p['cases'], [seed], ['behavior'], [p['opponents'][j % 2]],
                                        salt=SALT, split='train', stage='ppo', mirrors=(bool(j & 2),)))
        for seed, opponent in zip(seeds['dev'][2*i:2*i+2], p['opponents'], strict=True):
            dev.extend(games.schedule(p['cases'], [seed], ['behavior', 'candidate'], [opponent],
                                      salt=SALT, split='dev', stage='audit'))
        require(len(train) == 12 and len(dev) == 8, 'invalid slate')
        attempts.append(dict(round=i+1, train=train, dev=dev))
    return attempts


def budget(rounds):
    return dict(rounds=rounds, train=12*rounds, dev=8*rounds, families=14*rounds,
                max_games=20*rounds, max_sim_seconds=20*rounds*GAME['limit_s'])
