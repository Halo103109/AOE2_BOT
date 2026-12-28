"""Fixed public population and disjoint small batches. Planning needs neither Torch nor a game."""
from __future__ import annotations

from pathlib import Path

from pi_match import contract
from training.loop import engines, games, pool, predict, rewards
from training.loop.protocol import digest, require
from training.open_parallel import safeio
from training.referee_data import schema

SALT = 'ab-research-ppo-211-v1'
FIRST = 3211000
MODEL_TOL = 1.e-5  # FP32 atol and rtol, as in learner._ppo_check(origin=True)
MIN_DELTA = 1.e-6  # same-device maximum absolute probability change per decision
# pool._tree(pi_ppo) at d65c409a7b330eead2c4bb816fc74f3cdf72b29f
ADAPTER_214 = '8562c2e2b51eb862b6a7650914f76c0c9ad933d495668cfe644a95713fc44f82'
FLAGS = dict(formal_admission=False, champion_registration=False, research_only=True)


def protocol(device, batch, workers):
    require(device in ('cpu', 'cuda') and type(batch) is int and 1 <= batch <= 256,
            'expected cpu/cuda and batch 1..256')
    require(type(workers) is int and 1 <= workers <= 4, 'expected 1..4 CPU workers')
    config = contract.target()
    cfg = dict(config['learner'])
    cfg.update(cfg.pop('tasks')['ppo'], device=device, batch=batch)
    require(cfg['min_families'] == 8 and config['known'] == list(contract.OPPONENTS)
            and config['settings']['gamma'] == 1 and config['settings']['lam'] == .95,
            'unexpected target PPO contract')
    return dict(schema='ab.pi-ppo.v1', **FLAGS, adapter=pool._tree(Path(__file__).parent),
                simulator=schema.PIN_V4, engine=schema.V4.build, profile=contract.ORDERED_PROFILE,
                study=contract.STUDY, reference=contract.REFERENCE, warm=contract.MODELS['warm'],
                adaptation=contract.SEAL, file=contract.FILE, acceptance=contract.ACCEPTANCE,
                critic='actor.baseline/zero', reward=rewards.REWARD, settings=config['settings'],
                verification=dict(tape='ordered-frame-digest', model='visible-input-rescore',
                                  atol=MODEL_TOL, rtol=MODEL_TOL, sealed_replay=False,
                                  min_delta=MIN_DELTA, warm_v=False),
                learner=cfg, workers=workers, threads=1, salt=SALT, first=FIRST,
                cases=config['cases'], opponents=config['known'], limits=config['gate'],
                exclusions=contract.ALLOCATIONS)


def schedules(plan, count):
    """Round numbers count attempts, including holds. Extending the ceiling preserves the prefix."""
    require(type(count) is int and count > 0, 'expected positive round count')
    blocked = contract.exclusions() | {contract.SEED, contract.SMOKE_SEED}
    salt, cases, opponents = plan['salt'], plan['cases'], plan['opponents']
    seeds = games.allocate(plan['first'], dict(train=8*count, dev=2*count), salt)
    used = seeds['train']+seeds['dev']
    require(len(set(used)) == len(used) and blocked.isdisjoint(used), 'reserved or reused opening')
    for i in range(count):
        # Eight independent families, four per opponent, balanced orientation.
        train, dev = [], []
        for k, seed in enumerate(seeds['train'][8*i:8*i+8]):
            train.extend(games.schedule(cases, [seed], ['behavior'], [opponents[k % 2]],
                                        mirrors=(bool(k & 2),), salt=salt, split='train', stage='ppo'))
        for seed, foe in zip(seeds['dev'][2*i:2*i+2], opponents, strict=True):
            dev.extend(games.schedule(cases, [seed], ['behavior', 'candidate'], [foe],
                                      salt=salt, split='dev', stage='audit'))
        require(len(train) == len(dev) == 8, 'unexpected parent count')
        yield dict(round=i+1, train=train, dev=dev)


def load(engine, profile, result):
    """Accept the exact 88+32 adaptation, never a loose model, rolling interval or gate file."""
    from tools import loop_reference
    with safeio.reader(result) as stream:
        warm = contract.accepted(stream)['warm']
    predict.validate(warm)
    t = warm['tensors']
    require(digest(warm) == contract.MODELS['warm'] and warm['temperature'] == 1
            and not any(t['actor.baseline.bias']) and not any(t['actor.baseline.weight'][0]),
            'expected accepted clone with independent zero critic')
    engines.checkout(engine, schema.PIN_V4)
    loop_reference.use_engine(engine)
    study = loop_reference.build(contract.target(), profile)
    require(study.id == contract.STUDY and study.reference == contract.REFERENCE
            and study.engine == schema.V4.build and pool.build_id() == schema.V4.sources
            and contract.ordered_profile(study.rules, study.book) == contract.ORDERED_PROFILE,
            'unexpected simulator, study, reference or ordered public profile')
    return study, warm
