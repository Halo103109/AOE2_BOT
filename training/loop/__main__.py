"""Command line for the offline experiment. With no arguments only a plan is shown."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sys

from .experiment import Experiment
from .pool import builtin, entry, name_ok
from .protocol import require
from .registry import Registry
from .representation import schema
from .study import DEFAULT, Study, load_plan


PROJECT = Path(__file__).resolve().parents[2]


def data_root(override):
    # AOE2_sim has a package named tools which can shadow the BOT namespace.
    return run_path(str(PROJECT/'tools'/'project_data.py'))['data_root'](override)


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True), flush=True)


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', nargs='?', default='plan', choices=(
        'plan', 'schema', 'status', 'freeze', 'reference', 'fit', 'update', 'optimize',
        'sample', 'fit-policy', 'audit', 'preview',
        'qualify', 'assess', 'challenge', 'cycle', 'promote', 'rollback'))
    parser.add_argument('--engine', type=Path, help='local AOE2_sim checkout containing sim/')
    parser.add_argument('--plan', type=Path, default=DEFAULT)
    parser.add_argument('--profile', type=Path, help='input folder with match.rules.json and combined.json')
    parser.add_argument('--data-root', type=Path, help='project data root, not an output filename')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--parallel-heads', type=int, default=3)
    parser.add_argument('--heads', nargs='+', choices=('clone', 'value', 'q'), default=['clone', 'value', 'q'])
    parser.add_argument('--step', type=int)
    parser.add_argument('--incumbent', help='existing champion digest to include as an opponent and control')
    parser.add_argument('--target', help='former champion digest for rollback')
    parser.add_argument('--reason')
    parser.add_argument('--per', action='append', default=[], metavar='LABEL=LOCAL_FILE',
                        help='register local UTF-8 single-file PER as a subset, never an original AI')
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    if args.stage == 'schema':
        emit(schema())
        return
    root = data_root(args.data_root)/'training'/'rl-loop'
    registry = Registry(root/'champions')
    if args.stage == 'rollback':
        require(args.incumbent and args.target and args.reason, 'need current, target and reason')
        emit(registry.rollback(args.target, expected=args.incumbent, reason=args.reason))
        return
    checkout = args.engine or PROJECT.parent/'AOE2_sim'
    if args.engine is not None or checkout.is_dir():
        require((checkout/'sim'/'session'/'__init__.py').is_file(), 'invalid AOE2_sim directory')
        sys.path.insert(0, str(checkout.resolve()))
    entries = builtin()
    scripts, models = {}, {}
    for arg in args.per:
        label, sep, source = arg.partition('=')
        require(sep and name_ok(label) and label not in entries, 'bad script label')
        raw = Path(source).read_bytes()
        key = sha256(raw).hexdigest()
        scripts[key] = raw
        entries[label] = entry('per-'+key[:16], 'per-subset', sha256=key)
    if args.incumbent:
        models[args.incumbent] = registry.model(args.incumbent)
    rules = book = None
    if args.profile:
        rules = json.loads((args.profile/'match.rules.json').read_bytes())
        book = json.loads((args.profile/'combined.json').read_bytes())
    study = Study(load_plan(args.plan), entries=entries, models=models, scripts=scripts,
                  incumbent=args.incumbent, rules=rules, book=book)
    run = Experiment(study, root, workers=args.workers, progress=emit)
    if args.stage == 'plan':
        emit(study.describe())
    elif args.stage == 'status':
        emit(run.status())
    elif args.stage == 'freeze':
        run.freeze()
        emit(run.status())
    elif args.stage == 'fit':
        emit(run.fit_heads(tasks=args.heads, parallel=args.parallel_heads))
    elif args.stage == 'update':
        emit(run.update(args.step))
    elif args.stage in ('sample', 'fit-policy', 'audit'):
        from . import stages
        operation = {'sample': stages.sample, 'fit-policy': stages.fit_policy, 'audit': stages.audit}
        emit(operation[args.stage](run, args.step))
    elif args.stage == 'promote':
        emit(run.promote(args.reason))
    else:
        emit(getattr(run, args.stage)())


if __name__ == '__main__':
    main()
