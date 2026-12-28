"""Public schedule and the independently retained acceptance pins. No engine or Torch here."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from training.loop import games, pool
from training.loop.protocol import digest, require, unseal
from training.open_data import migration, sheet
from training.referee_data import schema

# 2026-12-28 independent CPU acceptance of continuity adapt clone, BOT 2ab4c6d.
# A fresh self-seal, a checkpoint digest or a pair of loose models is insufficient.
BOT = '2ab4c6dfa6a30591829017fb61a8fb45d263b2b5'
PRODUCER = '7c6ff35decae0de56fe21eacd898b8f19a411af7'
SIZE = 57987452
FILE = '4792db6cfba49fb7aad5746e1c9a299ab33f5ce700d3e7017ad785b5231c0370'
SEAL = 'aeaba69bcce731de89579f28b3acef931a9db0affd8daf9f2d70ced263b1a827'
PRETRAIN = '56aa8336a8594eca36e67e370e5eb22ae8491bd9f9f6be628ebcc66e6a2d1b86'
ACCEPTANCE = {
    'history': '52b702fcf153503788ac78bd71638ecaa248077b31547fd3cc95e85297ac0fa2',
    'target': '5b7fdef5a4d1b230ae5860e68bef7fb7513fff91299146424a181e4f9d15e918',
    'evaluate': '0cb633a7b3ec4af25151206407a0654cf7d0718afcfe631971b707b7649e6451',
}
MODELS = {
    'warm': '454984aae8172d612a23dce9f4065a098fa0a764f878ec2d8d75d87de1451c11',
    'cold': 'df0e6321eb50a5d7cff5f778e5f193f76d4817f3a344995d70290f097ed1ffe8',
}
# The engine consumes some mapping keys in insertion order. The study's
# ordinary value digest alone does not detect a re-sorted public profile.
ORDERED_PROFILE = 'bc715da2dfd5578fa493ec5c8bc1a0446761d6e5a22903aec9e549e3bb239095'
POOL = '549e4f8073a6c3ff76d870792167a5d07b111439468d8823e1c788f41a223977'
OPTIONS = '53950ad5cbf2659bce3643a2ed91cffb2efe7e4368cb61b630c82cedb1f8dd7f'
STUDY = '4365ab46b59d107baa9e51619fe311dd6b4f03f97f39e511c55e4177ddc0f48c'
REFERENCE = '65b7bcdbda270daf1f829684d5b50583b70f1e42c29213762a73ce4fa440124e'
# Includes the actual public referee reservation list on each side. If a list
# ever moved, the committed allocation alone would no longer be sufficient.
ALLOCATIONS = {
    'open-study-v1': '2c3a4378c0c938ab2310c17c34053929932c83ff7148556fb09db841f08f8594',
    'open-study-v2': 'd04788b685a501ec2956d2acd41aa436a746f4b3e13c83b306a1e3868eb94206',
}
ARMS = ('warm', 'cold', 'base')
OPPONENTS = ('pressure', 'range-pressure')
FLAGS = dict(formal_admission=False, training_eligible=False, champion_registration=False)
SEED, SALT = 2528018, 'ab-pi-public-20261228-1'
SMOKE_SEED, SMOKE_SALT = 2530012, 'ab-pi-smoke-20261228-1'


def target():
    config = sheet.load(migration.TARGET)
    require(digest(config) == migration.TARGET_ID, 'changed target sheet')
    return sheet.formal(config, 'open-matrix-v2-5400-early', sheet.FULL)


def exclusions():
    old, new = sheet.load(), sheet.load(migration.TARGET)
    require((digest(old), digest(new)) == (migration.SOURCE_ID, migration.TARGET_ID),
            'changed source or target sheet')
    blocked = set()
    for config in (old, new):
        allocation = migration.allocation(config)
        require(digest(allocation) == ALLOCATIONS[config['name']], 'unconfirmed public reservations')
        seeds = migration.seeds(allocation)
        require(blocked.isdisjoint(seeds), 'overlapping registered openings')
        blocked.update(seeds)
    return blocked


def registration(*, smoke=False, fixtures=False):
    """One public family. Never construct, freeze or extend an Experiment."""
    require(not fixtures or smoke, 'untrained fixtures only on short QA')
    config = target()
    case = config['cases'][0]
    require(config['engine'] == schema.PIN_V4 and config['known'] == list(OPPONENTS)
            and case['name'] == 'castle-push' and case['game']['limit_s'] == 5400,
            'wrong public match conditions')
    blocked = exclusions()
    require(SEED != SMOKE_SEED and blocked.isdisjoint((SEED, SMOKE_SEED)),
            'public opening already reserved')
    seed, salt = (SMOKE_SEED, SMOKE_SALT) if smoke else (SEED, SALT)
    if smoke:
        case['game']['limit_s'] = 18
    jobs = list(games.schedule([case], [seed], ARMS, OPPONENTS, salt=salt, split='dev',
                               stage='pi-public-smoke' if smoke else 'pi-public-diagnostic'))
    require(len(jobs) == 12 and len({j['pair'] for j in jobs}) == 4, 'incomplete paired schedule')
    pins = None if fixtures else dict(file=FILE, seal=SEAL, pretraining=PRETRAIN,
                                  acceptance=ACCEPTANCE, models=MODELS, bot=BOT,
                                  producer=PRODUCER, pool=POOL, settings=OPTIONS)
    return dict(schema='ab.pi-match.plan.v1', **FLAGS, smoke=smoke, fixtures=fixtures,
                jobs=jobs, acceptance=pins,
                adapter=pool._tree(Path(__file__).parent), study=STUDY, reference=REFERENCE,
                simulator=config['engine'], engine=schema.V4.build, profile=config['profile'],
                ordered_profile=ORDERED_PROFILE, settings=config['settings'],
                allocations=ALLOCATIONS, excluded=len(blocked),
                source='diagnostic', sampling=False, branches=False, tasks=[])


def ordered_profile(rules, book):
    return digest(json.dumps([rules, book], ensure_ascii=True, allow_nan=False, separators=(',', ':')))


def accepted(stream):
    """Only the exact exported JSON, read once. Never load a pickle or a study archive."""
    raw = stream.read(SIZE + 1)
    require(len(raw) == SIZE and hashlib.sha256(raw).hexdigest() == FILE, 'wrong adaptation JSON bytes')
    report = unseal(json.loads(raw), SEAL)
    require(report['schema'] == 'ab.continuity.adapt.v2' and report['formal_admission'] is False
            and report['head'] == 'clone' and report['device'] == 'cpu'
            and report['pretraining'] == PRETRAIN and set(report['inputs']) == set(ACCEPTANCE),
            'wrong adaptation provenance')
    for role, pin in ACCEPTANCE.items():
        part = report['inputs'][role]
        origin = part['origin']
        old = role == 'history'
        require(part['acceptance'] == pin and origin['role'] == role
                and origin['allocation'] == ALLOCATIONS['open-study-v1' if old else 'open-study-v2'],
                'wrong acceptance or allocation: '+role)
        if not old:
            require(origin['reference'] == REFERENCE and origin['study'] == STUDY
                    and origin['engine'] == schema.V4.build and origin['producer'] == PRODUCER,
                    'wrong target study or producer')
    models = {}
    for name, key in (('warm', 'adapted'), ('cold', 'target_only')):
        model = report[key]['model']
        require(digest(model) == MODELS[name] and model['reference'] == REFERENCE
                and model['phases'] == ['clone'] and model['temperature'] == 1
                and model['schema'] == 'ab.loop.structured.v2' and model['width'] == 64,
                'wrong model: '+name)
        models[name] = model
    return models
