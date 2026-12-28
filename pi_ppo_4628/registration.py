"""Public pins, model lineage and opening allocation. No simulator or Torch imports."""
from pathlib import Path

from pi_match import contract
from training.loop import actions, games, identity, observation, pool, predict, representation, rewards, study
from training.loop.protocol import OUTCOMES, digest, label, require
from training.referee_data import schema

PIN = dict(revision='4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb', tree='51eec5734c8fd0346bc2067a5deb95ed36f9a147',
           kernel='644f52137a6330e582617ce0b17c07ac67635cd64053a30ebdc3eee662e7e4f5',
           build='6d88e000e2580dcc7a055bb250b882dc2d7888b0a6bf67f8a11d09715943f1f6',
           rules='f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4',
           openings='22f95ae3af4ff0593fe0810fb4bd77abd8f39b7fd12641e73095b6715dd166a2')
SOURCES = dict(schema.V4.sources, sim=PIN['build'])
ENGINE = 'ca3083c571560d3ba31e139722707928fa51178c286037e9f6e2894d215f81a6'
PROFILE = dict(rules=PIN['rules'], book='8459d351dc99b35660a8fa9c3145a04551f3415a8a8b2fd47928433cd3fdd8a3')
ORDERED = 'bc715da2dfd5578fa493ec5c8bc1a0446761d6e5a22903aec9e549e3bb239095'
STUDY = 'c7724436380b65a3976aba0ffe8fdd5265615136fc9552ffb54934991026f693'
REFERENCE = 'bd36e187fc2483f64b8aa707cdd513a4fa26cd9390678ec1194ee0e64757f9ba'
PLAN = 'e4f5dc57d4a60654e9239f7a90b98ce47ff5263cb2b14a52131b3e2bb4e9d8ba'
FLAGS = dict(formal_admission=False, champion_registration=False, research_only=True)
QA_SEED, QA_SALT = 2790000, 'ab-ppo-4628b3e-qa-v1'
FIRST, SALT = 2820000, 'ab-ppo-4628b3e-v1'
# #218's stream grows upward without a round ceiling. Stay below its entire range.
LEGACY_FIRST = 3211000
INIT_SEED = 4628
# Reproduced with tests.pi_ppo_4628_fixture on both public source snapshots.
CONTROL = '1601d8c72bbb71aeb1148253c95a552377cdb66c2c367e43e8f1e1c6df169b15'


def target():
    base = contract.target()
    require(base['engine'] == schema.PIN_V4 and base['profile'] == PROFILE, 'unexpected historical plan')
    plan = dict(base, name='pi-ppo-4628b3e', engine=dict(PIN), profile=dict(PROFILE),
                first_seed=2800000, salt='ab-ppo-4628b3e-study-v1')
    require(digest(plan) == PLAN and digest(SOURCES) == ENGINE, 'unregistered study or engine build')
    return plan


def interface():
    return dict(runner=identity.VERSION, observation=observation.SCHEMA,
                flat=digest([observation.FIELDS, observation.HISTORY]), length=predict.STATE,
                seat=representation.SCHEMA_ID, menu=actions.ACTIONS_ID, slots=len(actions.ACTIONS),
                production=list(actions.PRODUCTION), tactics=False, extras=False)


def reward():
    scores = {k: rewards.terminal(k) for k in OUTCOMES}
    signed = {k: None if v is None else 2*v-1 for k, v in scores.items()}
    require(rewards.REWARD == 'terminal-signed-v1' and signed == dict(win=1, draw=0, loss=-1, unresolved=None)
            and label('draw', [], 1, 'time') == label('timeout', [], 1, 'timeout') == 'unresolved',
            'unexpected PPO reward or censoring')
    return signed


def registration():
    p = target()
    history = dict(simulator=schema.PIN_V4, engine=schema.V4.build, study=contract.STUDY,
                   reference=contract.REFERENCE, producer=contract.PRODUCER, bot=contract.BOT,
                   file=contract.FILE, adaptation=contract.SEAL, acceptance=contract.ACCEPTANCE,
                   pretraining=contract.PRETRAIN, warm=contract.MODELS['warm'])
    return dict(schema='ab.pi-ppo.4628b3e.v1', **FLAGS, bridge=pool._tree(Path(__file__).parent),
                simulator=PIN, sources=SOURCES, engine=ENGINE, profile=ORDERED, explicit=PROFILE,
                study=STUDY, study_plan=PLAN, reference=REFERENCE, interface=interface(),
                history=history, initialization=dict(copy='actor+actor-vocab', fresh_seed=INIT_SEED,
                                                     warm_v=False, warm_q=False, resume_optimizer=False),
                backend='python', critic='actor.baseline/zero', reward=rewards.REWARD, terminal=reward(),
                cases=p['cases'], settings=p['settings'], opponents=p['known'], limits=p['gate'],
                exclusions=contract.ALLOCATIONS, first=FIRST, salt=SALT, before=LEGACY_FIRST,
                fixture=dict(seed=QA_SEED, salt=QA_SALT, expected=CONTROL))


def openings(count):
    require(type(count) is int and 0 < count <= (LEGACY_FIRST-FIRST)//10, 'invalid round count or seed range')
    blocked = contract.exclusions() | {contract.SEED, contract.SMOKE_SEED}
    reserved = {seed for group in study.assignments(target()).values() for seed in group}
    require(max(blocked) < QA_SEED < min(reserved) and max(reserved) < FIRST,
            'overlap with public, fixture or study openings')
    seeds = games.allocate(FIRST, dict(train=8*count, dev=2*count), SALT)
    used = seeds['train'] + seeds['dev']
    require(len(set(used)) == 10*count and FIRST <= min(used) and max(used) < LEGACY_FIRST,
            'duplicate opening or overlap with #218')
    return seeds
