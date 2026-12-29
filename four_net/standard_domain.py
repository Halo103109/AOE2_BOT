"""One standard-land PPO update. No historical population, datasets, optimizer or gate."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from pi_match import contract
from pi_parallel.runner import Limits
from pi_ppo import plan as ppo
from pi_ppo_4628 import registration as abi
from training.loop import games, league, pool, predict, representation
from training.loop.protocol import digest, require
from training.open_parallel import safeio


@dataclass(frozen=True)
class Study:
    """The fields used by the native Cycle and the verified-script participant pool."""
    id: str
    reference: str
    engine: str
    rules: dict
    book: dict
    authority: dict
    strategy: str
    limits: league.Limits


def schedule(p):
    require(p['stage'] == 'official' and set(p['scripts']) == {'official'}, 'official research only')
    train = []
    for i, seed in enumerate(p['seeds']['train']):
        train.extend(games.schedule(p['cases'], [seed], ['behavior'], ['official'], salt=p['salt'],
                                    split='train', stage='ppo', mirrors=(bool(i % 2),)))
    dev = list(games.schedule(p['cases'], p['seeds']['dev'], ['behavior', 'candidate'], ['official'],
                              salt=p['salt'], split='dev', stage='audit'))
    return dict(train=train, dev=dev)


def protocol(p, bindings, *, device, batch, workers):
    """Whitelist compatible settings. The reference depends on the actual standard host, not its approval."""
    from . import plan
    base = ppo.protocol(device, batch, workers)
    require(set(bindings) == {'official'} and p['engine'] == base['engine']
            and p['simulator'] == base['simulator'], 'wrong research population or simulator')
    settings = {k: base['settings'][k] for k in ('period', 'economy_s', 'gamma', 'lam', 'scope', 'reserve',
                                                 'tactics', 'siege')}
    jobs = schedule(p)
    reference = digest(dict(domain=p['domain'], engine=p['engine'], cases=p['cases'], profile=p['profile'],
                            bindings=bindings, strategy=pool.builtin()['base']['strategy'],
                            interface=abi.interface(), settings=settings))
    study = digest(dict(schema=p['schema'], reference=reference, simulator=p['simulator'], salt=p['salt'],
                        stage=p['stage'], seeds=p['seeds'], jobs=jobs, reward=base['reward'],
                        limits=base['limits'], strict_percent=p['strict_percent']))
    require(reference != contract.REFERENCE and study != contract.STUDY, 'historical identity')
    init = dict(file=contract.FILE, adaptation=contract.SEAL, source_actor=contract.MODELS['warm'],
                copy='actor+actor-vocab', fresh_seed=base['learner']['seed'], resume_optimizer=False)
    budget = dict(rounds=1, games={k: len(v) for k, v in jobs.items()}, seconds=p['cases'][0]['game']['limit_s'],
                  resources=asdict(Limits(workers=workers)), stream=1)
    return dict(p, study=study, reference=reference, jobs=jobs, bindings=bindings, settings=settings,
                initialization=init, budget=budget, terminal=abi.reward(), interface=abi.interface(),
                verification=dict(base['verification'], sealed_replay=True, external_acknowledge=True),
                bot=plan.bot(), **{k: base[k] for k in ('learner', 'workers', 'threads', 'limits', 'adapter',
                                                       'reward', 'critic')})


def initialize(path, protocol):
    """Only the independently accepted clone can supply weights. Rebuild all inactive modules."""
    with safeio.reader(path) as stream:
        source = contract.accepted(stream)['warm']
    require(digest(source) == contract.MODELS['warm'] and source['reference'] == contract.REFERENCE
            and source['features'] == digest(source['layout']) == representation.SCHEMA_ID
            and source['width'] == protocol['learner']['width'] and source['phases'] == ['clone']
            and source['temperature'] == 1 and not any(source['tensors']['actor.baseline.bias'])
            and not any(source['tensors']['actor.baseline.weight'][0]), 'incompatible clone or critic')
    from training.loop.rich import Structured
    words = dict(actor=source['vocab']['actor'], reference=[], intervention=[])
    target = Structured(source['width'], words, seed=protocol['initialization']['fresh_seed'])
    target.actor.load_state_dict(Structured.restore(source).actor.state_dict(), strict=True)
    warm = target.export(protocol['reference'], phases=['clone'])
    predict.validate(warm)

    def actor(spec):
        return digest({k: v for k, v in spec['tensors'].items() if k.startswith('actor.')})

    require(warm['reference'] != source['reference'] and warm['vocab'] == words
            and actor(warm) == actor(source), 'changed actor or wrong target identity')
    return warm


def bind(p, hosts, profile, paths, checks, *, device, batch, workers):
    from pi_ppo import __main__ as producer
    from . import runtime
    bindings = {k: h.receipt['binding'] for k, h in hosts.items()}
    spec = protocol(p, bindings, device=device, batch=batch, workers=workers)
    config = p['requested']
    require(not spec['bot']['dirty'], 'use a clean BOT checkout')
    require(config['study'] == spec['study'] and config['reference'] == spec['reference'],
            'wrong standard study or reference')
    version = producer.runtime(device)
    warm = initialize(paths['pi'], spec)
    key = digest(warm)
    require(config['heads'] == {'pi': key}, 'unregistered standard behavior')
    authority = {k: spec['settings'][k] for k in ('scope', 'reserve', 'tactics', 'siege')}
    study = Study(spec['study'], spec['reference'], spec['engine'], **profile, authority=authority,
                  strategy=pool.builtin()['base']['strategy'], limits=league.Limits(**spec['limits']))
    status = dict(mode='ppo-research', pi=key, critic='actor.baseline', v='UNBOUND', q='UNBOUND', g='UNBOUND',
                  reward_from_g=False)
    spec.update(warm=key, vocabulary=digest(warm['vocab']['actor']), heads=status, torch=version,
                preflight=checks, roles=dict(pi='sample-train/greedy-dev', critic='own-visible-scalar'))
    return runtime.Experiment(spec, study, warm, None, hosts, (None, None, None))
