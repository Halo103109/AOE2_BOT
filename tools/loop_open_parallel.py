"""Collect or prove one frozen study with several workers and one coordinator.

    python -B tools/loop_open_parallel.py collect --part PART --engine DIR --profile DIR --data-root DIR
                          [--producer DIR] [--workers 2] [--branch-parallel] [--upto N] [--split S]
                          [--max-games N] [--max-minutes M]
    python -B tools/loop_open_parallel.py replay  --part PART ... [--branches] [--branch-parallel]
    python -B tools/loop_open_parallel.py status  --part PART --data-root DIR [--producer DIR]
    python -B tools/loop_open_parallel.py compare STUDY STUDY
    python -B tools/loop_open_parallel.py bench   --plan PILOT --engine DIR --profile DIR --output NEW_DIR [--branch-parallel]

PART is a cell of the sheet, or `formal`. --plan FILE takes a pilot plan without a sheet instead. The study
must already be frozen by the original command. --producer names the clean checkout that froze it, by
default this one.

The study folder ends up byte for byte as the original one-process command leaves it. Games are published in
the frozen order and only while the stop rule still asks for them. --workers 1 plays one game after another.
A stopped call resumes with the same command, and only missing jobs are played.

Two of these commands never work on one study at once. The original commands take no lock: do not start one
while this runs. A running one is noticed and refused. Ctrl-C once lets running games finish, twice ends them.

status and compare only read. Games are real and slow, run them on Dot. See docs/rl-open-parallel.md.
"""
from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True      # neither an older checkout nor the engine clone may change


def package():
    """training/open_parallel by its path, so that an older producer keeps its own `training`."""
    if 'open_parallel' not in sys.modules:
        folder = ROOT/'training/open_parallel'
        spec = spec_from_file_location('open_parallel', folder/'__init__.py', submodule_search_locations=[str(folder)])
        module = sys.modules['open_parallel'] = module_from_spec(spec)
        spec.loader.exec_module(module)
    from open_parallel import bench, branching, coordinator, report, source, worker
    return argparse.Namespace(bench=bench, branching=branching, coordinator=coordinator,
                              report=report, source=source, worker=worker)


def emit(value):
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


def progress(row):
    print(json.dumps(row, sort_keys=True), file=sys.stderr, flush=True)


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('collect', 'replay', 'status', 'bench', 'compare'):
        sub = stages.add_parser(name)
        sub.add_argument('--producer', type=Path, default=ROOT, help='checkout that froze the study')
        if name == 'compare':
            sub.add_argument('studies', type=Path, nargs=2)
            continue
        if name == 'bench':
            sub.add_argument('--plan', type=Path, required=True, help='a public pilot plan, never a cell of a sheet')
            sub.add_argument('--output', type=Path, required=True, help='new folder for both arms and the report')
            sub.add_argument('--games', type=int, default=4)
        else:
            which = sub.add_mutually_exclusive_group(required=True)
            which.add_argument('--part')
            which.add_argument('--plan', type=Path)
            sub.add_argument('--sheet', type=Path)
            sub.add_argument('--data-root', type=Path, required=True)
        if name != 'status':
            sub.add_argument('--engine', type=Path, required=True)
            sub.add_argument('--profile', type=Path, required=True)
            sub.add_argument('--workers', type=int, default=2)
            sub.add_argument('--branch-parallel', action='store_true',
                             help='run Q forks in parallel across the shared global worker budget')
        if name in ('collect', 'replay'):
            sub.add_argument('--split', choices=('train', 'dev', 'calibration'))
            sub.add_argument('--upto', type=int, help='only the first N games of the frozen order, or of --split')
            sub.add_argument('--max-games', type=int, help='start at most N jobs in this call')
            sub.add_argument('--max-minutes', type=float, help='start nothing new after this time')
            sub.add_argument('--ahead', type=int, help='jobs that may start beyond the first unsettled one')
            sub.add_argument('--job-minutes', type=float, default=180., help='end a worker after this time')
            sub.add_argument('--worker-gib', type=float, default=2., help='memory to keep free for each worker')
            sub.add_argument('--reserve-gib', type=float, default=1., help='memory that stays free beside the workers')
            sub.add_argument('--disk-gib', type=float, default=5., help='disk that must be free before a start')
        if name == 'collect':
            sub.add_argument('--retry-failed', action='store_true')
        if name == 'replay':
            sub.add_argument('--branches', action='store_true', help='also play every Q fork again')
    return parser.parse_args(argv)


def main(argv=None, *, launch=None):
    argv = sys.argv[1:] if argv is None else argv
    code = package()
    if argv[:1] == ['worker']:
        return code.worker.main(argv[1])
    args = arguments(argv)
    producer = code.source.Source(args.producer)
    if args.stage == 'compare':
        found = code.report.compare(producer.archive, *args.studies)
        emit(found)
        return 0 if found['identical'] else 1
    if args.stage == 'bench':
        found = code.bench.run(producer, args.plan, engine=args.engine, profile=args.profile, output=args.output,
                               games=args.games, workers=args.workers, say=progress,
                               branch_parallel=args.branch_parallel)
        emit(found)
        return 0 if found['status'] == 'PASS' else 1
    select = {k: str(v.resolve()) if isinstance(v, Path) else v
              for k, v in (('sheet', args.sheet), ('part', args.part), ('plan', args.plan)) if v is not None}
    base = producer.base(args.data_root)
    if args.stage == 'status':
        emit(code.report.status(code.source.Part(producer, base, **select)))
        return 0
    limits = code.coordinator.Limits(args.workers, ahead=args.ahead, worker_gib=args.worker_gib,
                                     reserve_gib=args.reserve_gib, disk_gib=args.disk_gib, job_minutes=args.job_minutes)
    part = code.source.Part(producer, base, engine=args.engine, profile=args.profile, **select)
    kind = code.source.GAME if args.stage == 'collect' else code.source.FORKS if args.branches else code.source.PARENT
    done = code.coordinator.Coordinator(
        part, select, kind, engine=args.engine, profile=args.profile, limits=limits, upto=args.upto, split=args.split,
        retry=getattr(args, 'retry_failed', False), max_games=args.max_games, max_minutes=args.max_minutes,
        launch=launch, say=progress, branch_parallel=args.branch_parallel).run()
    emit(done)
    return 1 if done['parallel']['lost'] else 0


if __name__ == '__main__':
    sys.exit(main())
