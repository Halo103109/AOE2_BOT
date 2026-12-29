"""One frozen update, its development pairs and a separately invoked, sealed test slate."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import subprocess

from joint_review import plan as joint
from pi_match import contract
from pi_parallel.runner import Limits
from pi_ppo import plan as ppo
from pi_ppo_4628 import registration
from training.loop import games, pool
from training.loop.protocol import digest, fingerprint, require
from training.open_parallel import safeio

ROOT = Path(__file__).resolve().parents[1]
STAGES = ('official', 'teachers', 'self')
SCRIPT = ('official', 'immortal', 'rehoboam')
TRAIN = dict(official=['official'], teachers=['immortal', 'rehoboam'], self=['history'])
THRESHOLDS = dict(official=95, immortal=90, rehoboam=90)
DEFAULT = Path(__file__).with_name('prototype.json')
SCHEMA = 'ab.four-net.v0.1/evidence-2'
CASTLE = 'castle-push/diagnostic-only'
ROLES = dict(pi='sample-train/greedy-elsewhere', v='own-visible-four-outcomes',
             q='legal-estimates-only/no-control/no-label', g='new-game-post-hoc-only/no-reward')
FLAGS = dict(**ppo.FLAGS, automatic_progression=False, deployment=False, backend='sim', original_game=False)


def read(path):
    def unique(items):
        result = dict(items)
        require(len(result) == len(items), 'duplicate JSON field')
        return result
    with safeio.reader(path) as stream:
        return json.load(stream, object_pairs_hook=unique)


def bot():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()
    return dict(commit=git('rev-parse', 'HEAD'), adapter=pool._tree(Path(__file__).parent),
                dirty=bool(git('status', '--porcelain', '--untracked-files=normal')))


def catalog():
    base = ROOT/'experiments/teachers'
    official = read(base/'sources.json')
    local = read(base/'local-library.json')['entries']
    game = official['game']
    require(game['build'] == 188329 and game['test_difficulty'] == 'Extreme', 'changed game registration')
    result = dict(official=dict(version=str(game['build']), package=official['official']['tree_sha256'],
                                source='local-game', file_version=game['file_version']))
    for name, key in [('immortal', 'mirror010f'), ('rehoboam', 'rehoboam180k')]:
        entry = local[key]
        result[name] = dict(version=entry['folder'][1], package=entry['per_sha256'], source=key,
                            provenance=digest(entry), authorship_verified=False, header=entry.get('header'))
    require(len({v['package'] for v in result.values()}) == 3, 'duplicate script package')
    return result


def schedule(config, stage, cohort, n):
    # SIM uses the opening seed for the map as well. Never name a mirror as a new opening.
    require(type(n) is int and 1 <= n <= 256 and type(cohort) is int and 0 <= cohort < 4,
            'expected 1..256 evaluation families and cohort 0..3')
    first = 2700000 + 7000*(4*STAGES.index(stage)+cohort)
    salt = f'ab-four-net-235-{stage}-{cohort}'
    seeds = games.allocate(first, dict(train=8, dev=2, test=n), salt)
    used = sum(seeds.values(), [])
    reserved = contract.exclusions() | {contract.SEED, contract.SMOKE_SEED}
    require(max(reserved) < 2690000 and max(used) < first+7000 <= registration.QA_SEED
            and len(set(used)) == len(used), 'reused or reserved opening')
    cases = config['cases']
    case, = cases
    require(case['lineup'] == ['@', '?'] and case['name'] == 'castle-push', 'expected duel')
    train, dev = [], []
    opponents = TRAIN[stage]
    for i, seed in enumerate(seeds['train']):
        train.extend(games.schedule(cases, [seed], ['behavior'], [opponents[i % len(opponents)]],
                                    salt=salt, split='train', stage='ppo', mirrors=(bool(i & 2),)))
    for i, seed in enumerate(seeds['dev']):
        dev.extend(games.schedule(cases, [seed], ['behavior', 'candidate'], [opponents[i % len(opponents)]],
                                  salt=salt, split='dev', stage='audit'))
    # A fresh partition, the opposite slot and both spawn orientations, greedy only.
    tests = ['official'] if stage == 'official' else list(SCRIPT)
    if stage == 'self':
        tests.append('history')
    test = list(games.schedule([dict(case, lineup=['?', '@'])], seeds['test'], ['candidate'], tests,
                               salt=salt, split='test', stage='independent'))
    require(len(train) == len(dev) == 8 and len(test) == 2*n*len(tests), 'wrong game budget')
    return salt, seeds, dict(train=train, dev=dev, test=test)


def protocol(config):
    require(set(config) == {'stage', 'cohort', 'families', 'device', 'batch', 'workers', 'heads',
                            'hosts', 'prior', 'history'}, 'unexpected prototype configuration')
    stage, hosts = config['stage'], config['hosts']
    require(stage in STAGES and isinstance(hosts, dict) and isinstance(config['heads'], dict),
            'unknown stage, heads or script approvals')
    names = ['official'] if stage == 'official' else list(SCRIPT)
    require(hosts.keys() <= set(names) and all(map(fingerprint, hosts.values()))
            and len(set(hosts.values())) == len(hosts), 'unregistered or repeated host receipt')
    for key, needed in [('prior', stage != 'official'), ('history', stage == 'self')]:
        require(fingerprint(config[key]) if needed else config[key] is None, 'wrong stage pin: '+key)
    p = ppo.protocol(config['device'], config['batch'], config['workers'])
    joint_plan = joint.registration(**config['heads'])
    salt, seeds, jobs = schedule(p, stage, config['cohort'], config['families'])
    scripts = catalog()
    budget = dict(rounds=1, games={k: len(v) for k, v in jobs.items()}, resources=asdict(Limits(workers=p['workers'])),
                  seconds=p['cases'][0]['game']['limit_s'], probe_seconds=18, stream=1)
    # Do not let an inherited PPO plan advertise the old proxy pool or its opening stream.
    return dict(p, schema=SCHEMA, bot=bot(), **FLAGS,
                stage=stage, config=config, salt=salt, first=min(sum(seeds.values(), [])), seeds=seeds,
                jobs=jobs, opponents=TRAIN[stage], budget=budget, terminal=registration.reward(),
                scripts={k: dict(scripts[k], difficulty='extreme', receipt=hosts.get(k)) for k in names},
                joint=joint_plan, roles=ROLES, domain=CASTLE, promotion=False,
                verification=dict(p['verification'], sealed_replay=True, external_acknowledge=True),
                criteria=dict(strict_percent=THRESHOLDS, min_families=p['limits']['min_families'],
                              unit='opening-family', draws=2000, seed=17, confidence=.95),
                diagnostic=dict(seed=2789999, salt='ab-235-probe', source='diagnostic'),
                missing_hosts=sorted(set(names)-hosts.keys()))
