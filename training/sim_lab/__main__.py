"""Append-only CPU smoke experiment. All persistent outputs are local and use JSON."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path, PureWindowsPath
import platform
import re
from tempfile import TemporaryDirectory

from .environment import Task
from . import learning

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# A user can select a previously verified source snapshot explicitly as the working directory.
# Never search for or execute archived Python from the active checkout.
SNAPSHOT = (ROOT.name == 'source' and ROOT.parent.parent.name == 'study-inputs'
            and ROOT.parent.parent.parent.name == 'build')
OUTPUT = ROOT.parent.parent if SNAPSHOT else ROOT/'build/study-inputs'
# Explicit allow-list of the import closure plus the default rules JSON. World imports
# systems.py and its optional modules; rules imports civilizations.py for extended rules.
# A study frozen with an older list keeps verifying from its own saved source tree.
SOURCES = tuple('training/sim_lab/'+name for name in (
    '__init__.py', '__main__.py', 'environment.py', 'learning.py', 'notebook.py',
    'plan.json', 'sim_training.ipynb')) + tuple('sim/'+name for name in (
    '__init__.py', 'arena.py', 'scenario.py', 'world.py', 'economy.py', 'combat.py',
    'map.py', 'model.py', 'rules.py', 'reference.json', 'run.py',
    'native/__init__.py', 'native/engine.py', 'passage.py', 'dropoff.py',
    'systems.py', 'relations.py', 'civilizations.py', 'endgame.py', 'exchange.py',
    'construction.py', 'growth.py', 'harvest.py', 'objectives.py', 'battlefield.py'))


def encoded(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))
            +'\n').encode('utf8')


def digest(raw):
    return sha256(raw).hexdigest()


def settings():
    plan = json.loads((HERE/'plan.json').read_bytes())
    roster = plan['families']
    arena = plan['arena']
    if (plan['schema'] != 'sim-training-smoke-v1' or plan['purpose'] != 'pipeline_smoke_only'
            or plan['rounds'] < 1 or plan['evolution']['population'] < 4
            or not all(0 <= v <= 1 for v in (plan['q']['gamma'], plan['q']['alpha'],
                                             plan['q']['epsilon'], plan['evolution']['mutation']))
            or arena['decision_s'] <= 0 or arena['horizon_s'] % arena['decision_s']
            or len({s['seed'] for s in roster}) != len(roster)
            or len({s['id'] for s in roster}) != len(roster)
            or {s['split'] for s in roster} != {'train', 'diagnostic'}):
        raise ValueError('invalid smoke experiment')
    for split, kinds in (('train', {'crossbowman', 'pikeman'}),
                         ('diagnostic', {'crossbowman', 'pikeman', 'idle_villager'})):
        if {s['opponent'] for s in roster if s['split'] == split} != kinds:
            raise ValueError('invalid opponent split')
    return plan


def environment():
    optional = {}
    for package in ('ipykernel', 'nbformat', 'jupyterlab'):
        try:
            optional[package] = version(package)
        except PackageNotFoundError:
            pass
    return dict(python=platform.python_version(), implementation=platform.python_implementation(),
                system=platform.system(), architecture=platform.machine(), training_packages=[],
                optional_notebook=optional)


def local_path(name):
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}', name) or PureWindowsPath(name).is_reserved():
        raise ValueError('use a short local experiment ID')
    if SNAPSHOT and name != ROOT.parent.name:
        raise ValueError('archived source belongs to a different study')
    path = OUTPUT/name
    if path.resolve() != path:
        raise ValueError('unexpected linked directory')
    return path


def read(path):
    if path.resolve() != path or not path.is_file() or path.stat().st_size > 16*1024*1024:
        raise ValueError('missing, linked or oversized '+path.name)
    return path.read_bytes()


def publish(path, raw):
    """Only complete files become visible. Matching exports can survive interrupted finalization."""
    if path.resolve() != path:
        raise ValueError('unexpected linked output')
    if path.exists():
        if read(path) != raw:
            raise ValueError('refusing to replace '+path.name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp)/'pending'
        staged.write_bytes(raw)
        os.link(staged, path)


def sources():
    return {name: (ROOT/name).read_text(encoding='utf8').encode() for name in SOURCES}


def manifest(folder, create):
    files = sources()
    expected = {name: digest(raw) for name, raw in files.items()}
    if create:
        folder.mkdir(parents=True, exist_ok=False)
        for name, raw in files.items():
            publish(folder/'source'/name, raw)
        publish(folder/'environment.json', encoded(environment()))
    else:
        for name, raw in files.items():
            if read(folder/'source'/name) != raw:
                raise ValueError('source or configuration differs from this experiment: '+name)
    runtime = read(folder/'environment.json')
    body = encoded(dict(source=expected, environment_sha256=digest(runtime)))
    if create:
        publish(folder/'manifest.json', body)
    if read(folder/'manifest.json') != body:
        raise ValueError('manifest mismatch')
    return digest(encoded(expected))


def checkpoint(task, source, past):
    stage = len(past)
    if stage:
        state, logs = learning.advance(task, past[-1]['state'], stage)
    else:
        state, logs = learning.warm_start(task)
    data = dict(round=stage, previous=past[-1]['sha256'] if past else None,
                source_sha256=source, state=state, logs=logs)
    return dict(**data, sha256=digest(encoded(data)))


def checkpoint_path(folder, index):
    return folder/f'checkpoint-{index:03}.json'


def history(folder, source, limit):
    result = []
    for path in sorted(folder.glob('checkpoint-*.json')):
        if path != checkpoint_path(folder, len(result)) or len(result) > limit:
            raise ValueError('missing or unexpected checkpoint')
        raw = read(path)
        part = json.loads(raw)
        checksum = part.pop('sha256')
        previous = result[-1]['sha256'] if result else None
        if (part['previous'] != previous or part['source_sha256'] != source or part['round'] != len(result)
                or digest(encoded(part)) != checksum):
            raise ValueError('checkpoint mismatch')
        part['sha256'] = checksum
        if encoded(part) != raw:
            raise ValueError('modified checkpoint encoding')
        result.append(part)
    return result


def finish(task, source, records):
    samples = [t for row in records for t in learning.samples(row['round'], row['logs'])]
    dataset = b''.join(map(encoded, samples))
    metrics, evaluation = learning.evaluate(task, records[-1]['state'])
    traces = encoded(evaluation)
    validation = dict(
        positive_always_withdraw=sum(e['score_bp'] > 0 for e in evaluation['always_withdraw']),
        false_withdrawals={p: x['idle_villager']['visible_withdrawals'] for p, x in metrics.items()},
        positive_score_negative_value={p: sum(e['score_bp'] > 0 and e['value_delta'] < 0 for e in rows)
                                       for p, rows in evaluation.items()})
    receipt = dict(schema='sim-training-receipt-v1', purpose=task.plan['purpose'],
                   source_sha256=source, rules=task.rules.fingerprint,
                   teacher=task.plan['teacher']['id'], rounds=task.plan['rounds'],
                   data_sha256=digest(dataset), transitions=len(samples), evaluation_sha256=digest(traces),
                   checkpoints=[part['sha256'] for part in records], metrics=metrics, controls=validation,
                   native_trials=0, calibrated=False, publishable_policy=False)
    return {'train.jsonl': dataset, 'evaluation.json': traces, 'receipt.json': encoded(receipt)}

def operate(action, name, until=None):
    folder = local_path(name)
    if action == 'status' and not folder.exists():
        return dict(phase='new')
    writing = action in ('start', 'resume')
    if not writing and (action not in ('verify', 'status') or until is not None):
        raise ValueError('choose start, resume, status or verify')
    plan = settings()
    last = plan['rounds']
    if until is None:
        until = 1 if action == 'start' else last
    if not 0 <= until <= last:
        raise ValueError('rounds must be within the smoke plan')
    source = manifest(folder, action == 'start')
    task = Task(plan)
    records = history(folder, source, last)
    if not writing and not records:
        raise ValueError('no complete checkpoint')
    if action == 'verify':
        # Replay from scratch independently of the stored policy and population.
        rebuilt = []
        for part in records:
            next_part = checkpoint(task, source, rebuilt)
            if encoded(part) != encoded(next_part):
                raise ValueError('uninterrupted replay differs at round '+str(len(rebuilt)))
            rebuilt.append(next_part)
    if writing:
        if until < len(records)-1:
            raise ValueError('refusing to rewind an existing experiment')
        if len(records) <= last and (folder/'receipt.json').exists():
            raise ValueError('unexpected receipt without a final checkpoint')
        while len(records) <= until:
            part = checkpoint(task, source, records)
            publish(checkpoint_path(folder, len(records)), encoded(part))
            records.append(part)
    current = len(records)-1
    result = dict(round=current, total=last, phase='checkpoint', sha256=records[-1]['sha256'],
                  replay_equal=True if action == 'verify' else None)
    if current == last:
        if action == 'verify' or (writing and not (folder/'receipt.json').exists()):
            for path, body in finish(task, source, records).items():
                if writing:
                    publish(folder/path, body)
                if read(folder/path) != body:
                    raise ValueError('result differs from replay: '+path)
        if (folder/'receipt.json').exists():
            receipt = json.loads(read(folder/'receipt.json'))
            if (receipt['checkpoints'] != [r['sha256'] for r in records] or receipt['source_sha256'] != source
                    or receipt['data_sha256'] != digest(read(folder/'train.jsonl'))
                    or receipt['evaluation_sha256'] != digest(read(folder/'evaluation.json'))):
                raise ValueError('export checksum mismatch')
            result.update(phase='smoke_complete', transitions=receipt['transitions'],
                          controls=receipt['controls'], data_sha256=receipt['data_sha256'])
    if manifest(folder, False) != source:
        raise ValueError('runner changed during experiment')
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    for name in ('start', 'resume', 'status', 'verify'):
        parser = commands.add_parser(name)
        parser.add_argument('name')
        if name in ('start', 'resume'):
            parser.add_argument('--until', type=int)
    args = cli.parse_args(argv)
    try:
        print(json.dumps(operate(args.action, args.name, getattr(args, 'until', None)), indent=2))
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
