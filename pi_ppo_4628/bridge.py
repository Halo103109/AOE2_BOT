"""Bind the public registration to the installed #218 cycle and a newly constructed actor."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path

from pi_match import contract
from pi_match.runtime import _safe_path
from pi_parallel.store import TEMP
from training.loop import games, predict, representation
from training.loop.protocol import digest, require
from training.open_data import migration
from training.open_parallel import safeio

from . import registration as reg


def protocol(ppo, device, batch, workers):
    """Keep the installed optimizer and numerical checks. Never inherit old run bindings."""
    origin = ppo.protocol(device, batch, workers)
    config = reg.registration()
    history = config['history']
    require(origin['schema'] == 'ab.pi-ppo.v1' and origin['first'] == reg.LEGACY_FIRST
            and origin.get('verification', {}).get('warm_v') is False
            and all(origin[k] == history[k] for k in ('simulator', 'engine', 'study', 'reference', 'warm',
                                                      'adaptation', 'file', 'acceptance'))
            and all(origin[k] == config[k] for k in ('cases', 'settings', 'opponents', 'profile',
                                                     'limits', 'reward', 'critic', 'exclusions', *reg.FLAGS)),
            'incompatible #218 producer or original protocol')
    config.update({k: origin[k] for k in ('adapter', 'verification', 'learner', 'workers', 'threads')})
    return config


def schedules(ppo, config, count, seeds):
    """Confirm the exact train/dev seeds of the native cycle before opening an output."""
    attempts = list(ppo.schedules(config, count))
    for i, attempt in zip(range(count), attempts, strict=True):
        train, dev = attempt['train'], attempt['dev']
        require(attempt['round'] == i+1 and [j['seed'] for j in train] == seeds['train'][8*i:8*i+8]
                and [j['seed'] for j in dev] == [s for s in seeds['dev'][2*i:2*i+2] for _ in range(4)]
                and all(j['salt'] == reg.SALT for j in train+dev), 'unexpected PPO opening allocation')
    return attempts


def _actor(spec):
    return {k: v for k, v in spec['tensors'].items() if k.startswith('actor.')}


def initialize(source):
    """Transfer the accepted actor only. The inactive heads receive fresh, unused parameters."""
    require(digest(source) == contract.MODELS['warm'] and source['reference'] == contract.REFERENCE
            and source['phases'] == ['clone'] and source['temperature'] == 1 and source['width'] == 64,
            'expected the accepted historical warm clone')
    require(source['features'] == digest(source['layout']) == representation.SCHEMA_ID,
            'incompatible structured input schema')
    actor = _actor(source)
    require(not any(actor['actor.baseline.bias']) and not any(actor['actor.baseline.weight'][0]),
            'expected a zero scalar critic')
    from training.loop.rich import Structured
    original = Structured.restore(source)
    words = dict(actor=source['vocab']['actor'], reference=[], intervention=[])
    fresh = Structured(source['width'], words, seed=reg.INIT_SEED)
    fresh.actor.load_state_dict(original.actor.state_dict(), strict=True)
    warm = fresh.export(reg.REFERENCE, phases=['clone'])
    require(warm['reference'] == reg.REFERENCE != source['reference'] and warm['vocab'] == words
            and digest(_actor(warm)) == digest(actor) and digest(warm) != contract.MODELS['warm'],
            'actor transfer or new behavior identity mismatch')
    return warm


def bind(study, result, config):
    require((study.id, study.engine, study.reference) == (reg.STUDY, reg.ENGINE, reg.REFERENCE),
            'wrong target study for initialization')
    with safeio.reader(result) as stream:
        source = contract.accepted(stream)['warm']
    warm = initialize(source)
    key = digest(warm)
    actors = study.pool(dict(behavior=warm))
    base = actors.entries['base']
    require(actors.entries['behavior']['controller'] == dict(base['controller'], kind='network', sha256=key)
            and actors.entries['behavior']['strategy'] == base['strategy'], 'changed production authority')
    # Score the same public views with the source and new behavior. Neither
    # evaluation samples or advances the session. Only the new digest may collect.
    old = predict.Frozen(source)
    for job in games.schedule(config['cases'], [reg.QA_SEED], ['behavior'], config['opponents'],
                              salt=reg.QA_SALT, split='train', stage='fixture', mirrors=(False,)):
        run, _ = games.setup(actors, job, rules=study.rules, book=study.book,
                             period=config['settings']['period'], source='diagnostic')
        row = run.preview(job['seat'])
        ref = old.infer(row['x'], row['mask'], state=row['state'])
        require(row['suggested'] == predict.policy_choice(row['outputs'], row['mask'])
                and ref['pi'] == row['outputs']['pi'] and ref['critic'] == row['outputs']['critic'] == 0,
                'policy or critic mismatch on the public visible menu')
    return warm, dict(config, warm=key, actor=digest(_actor(warm)), vocabulary=digest(warm['vocab']['actor']))


# Inspect names only. Even a dangling marker or an unfinished publication reserves
# its directory. Keep the offline referee and all historical artifacts out of PPO.
_ROOTS = {
    'pi-ppo.json.gz': {'pi-ppo.json.gz'},
    'g-run.json.gz': {'g-run.json.gz', 'g-frozen.json.gz'},
    'g-schedule.json.gz': {'g-schedule.json.gz', 'g-index.json.gz'},
}
_MARKERS = {
    'protocol.json.gz', 'models.json.gz', 'report.json.gz', '.g-open-v1', 'scope.json.gz',
    'plan.json.gz', 'registry.json', 'frames.jsonl.gz', 'labels.jsonl.gz', 'events.jsonl.gz',
    'store.gz', 'checkpoint.json.gz', 'binding.json.gz', 'comparison.json.gz',
    'pi-match.json.gz', 'pi-ppo-217.json.gz', 'schedule.json.gz',
    migration.MARKER, migration.REGISTRATION,
}.union(*_ROOTS.values())
_SEPARATE = 'choose a separate PPO output outside project, study, archives and inputs'


def _entries(fd, *, resume=None):
    # G, rolling and value adaptation hold an exclusive lock even before their first marker.
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ValueError('busy research directory on PPO output path') from exc
    names = set(os.listdir(fd))
    if resume in names:
        # Only the owning reader may resume at its exact root. It must still
        # check the marker, journal and interrupted hard links under lock.
        names = {n for n in names - _ROOTS[resume] if not TEMP.fullmatch(n)}
    require(names.isdisjoint(_MARKERS) and not any(
        n.startswith(('.pi-owner-', '.partial-', '.pending-')) or
        n.startswith(('epoch-', 'archive-')) and n.endswith('.json.gz') for n in names), _SEPARATE)
    return names


def output(path, *inputs, create=False, resume='pi-ppo.json.gz'):
    require(resume in _ROOTS, 'unknown archive owner')
    root = _safe_path(path)
    protected = (Path(__file__).resolve().parents[1], *inputs)
    require(not {p.casefold() for p in root.parts}.intersection(('.git', 'rl-loop', 'rl-loop-parallel'))
            and all(not root.is_relative_to(p.resolve()) and not p.resolve().is_relative_to(root)
                    for p in protected), _SEPARATE)
    # Keep ancestors locked through mkdir. Never follow a replaced component or
    # adopt a directory that another writer created after the inventory check.
    with ExitStack() as stack:
        fd = stack.enter_context(safeio.directory(root.anchor))
        for name in root.parts[1:]:
            if name not in _entries(fd):
                if not create:
                    return root
                os.mkdir(name, 0o700, dir_fd=fd)
            fd = os.open(name, safeio.FLAGS | os.O_DIRECTORY, dir_fd=fd)
            stack.callback(os.close, fd)
        _entries(fd, resume=resume)
    return root
