"""Play one reference partition of an already frozen study.

python -m tools.loop_reference STUDY --split train --plan FILE --engine DIR --profile DIR --workers N

The study is rebuilt from the plan and profile and has to match the frozen protocol,
folder and seed reservations exactly. Everything after that is Experiment._reference,
so archives and cache keys are those of the main command. train, dev and calibration
write to separate folders and may run at the same time, one process each.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from training.loop import games
from training.loop.__main__ import emit
from training.loop.archive import read
from training.loop.experiment import Experiment
from training.loop.pool import builtin
from training.loop.protocol import digest, require
from training.loop.splits import partition
from training.loop.study import Study, load_plan

SPLITS = ('train', 'dev', 'calibration')
ROOT = 'rl-loop'


def use_engine(directory):
    """Put the checkout first and prove that sim really comes from it."""
    checkout = Path(directory).resolve()
    expected = checkout/'sim'/'session'/'__init__.py'
    require(expected.is_file(), f'invalid AOE2_sim directory: {checkout}')
    sys.path.insert(0, str(checkout))
    import sim.session
    for name, module in sorted(sys.modules.items()):
        if name.partition('.')[0] == 'sim':
            source = getattr(module, '__file__', None)
            require(source and (checkout/'sim') in Path(source).resolve().parents,
                    f'{name} was imported from {source}, not from {checkout}')
    require(Path(sim.session.__file__).resolve() == expected, 'unexpected sim.session')
    return checkout


def _reservations(study, base):
    """Compare with what freeze() writes. Nothing is reserved here."""
    for seed in (seed for group in study.seeds.values() for seed in group):
        split = partition(games.family(seed), study.config['salt'])
        record = dict(seed=seed, split=split, test_owner=study.id if split == 'test' else None)
        path = base/'openings'/f'{seed}.json.gz'
        require(path.is_file(), f'missing opening reservation: {path}')
        read(path, digest(record))


def build(plan, profile):
    """The study of a plan, given as a file or already read, on the simulator that use_engine selected."""
    profile = Path(profile)
    return Study(plan if isinstance(plan, dict) else load_plan(plan), entries=builtin(), models={}, scripts={}, incumbent=None,
                 rules=json.loads((profile/'match.rules.json').read_bytes()),
                 book=json.loads((profile/'combined.json').read_bytes()))


def prepare(home, split, *, plan, engine, profile, workers=1, progress=None):
    """Return the runnable experiment, or raise before anything is written."""
    require(split in SPLITS, 'only train, dev and calibration are reference partitions')
    require(type(workers) is int and workers > 0, 'invalid worker count')
    home, profile = Path(os.path.abspath(home)), Path(profile)
    require(home.parent.name == ROOT, f'need a study folder directly inside {ROOT}')
    require((home/'protocol.json.gz').is_file(), f'no frozen protocol in {home}')
    frozen = read(home/'protocol.json.gz')
    require(frozen['incumbent'] is None and all(
        e['origin'] in ('sim-proxy', 'visible-rule') and 'bottom' not in e['controller']
        for e in frozen['entries'].values()),
        'the study uses models, scripts or hosts, run it with the main command')
    use_engine(engine)
    study = build(plan, profile)
    if digest(frozen) != study.id:
        changed = sorted(k for k in {*frozen, *study.frozen}
                         if digest(frozen.get(k)) != digest(study.frozen.get(k)))
        raise ValueError(f'not the frozen study, different: {", ".join(changed)}')
    # The same condition as freeze(), without its writes.
    require(digest(study.frozen) == study.id and study.config == study.frozen['plan']
            and study.pool().identity == study.frozen['pool'], 'changed study')
    run = Experiment(study, home.parent, workers=workers, progress=progress)
    require(run.home == home, f'the study belongs in {run.home.name}, not {home.name}')
    _reservations(study, run.base)
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m tools.loop_reference', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('study', type=Path, help='folder that holds the frozen protocol.json.gz')
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--engine', type=Path, required=True, help='AOE2_sim checkout containing sim/')
    parser.add_argument('--profile', type=Path, required=True,
                        help='folder with match.rules.json and combined.json')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args(argv)
    try:
        run = prepare(args.study, args.split, plan=args.plan, engine=args.engine,
                      profile=args.profile, workers=args.workers, progress=emit)
    except (ValueError, OSError, EOFError, KeyError, TypeError, ImportError) as e:
        raise SystemExit(f'reference refused, nothing written: {type(e).__name__}: {e}') from e
    # A failure from here on is a failed game and keeps its traceback and record.
    result = run._reference(args.split)
    emit(dict(study=run.study.id, split=args.split, result=result))


if __name__ == '__main__':
    # Spawned workers re-import the main module by name when it has a spec. AOE2_sim
    # has a regular package named tools which would hide this one. Use the file path.
    __spec__ = None
    main()
