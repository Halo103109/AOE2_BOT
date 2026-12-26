"""Collect or prove one frozen study with several workers and one coordinator.

    python -B tools/loop_open_parallel.py collect --part PART --engine DIR --profile DIR --data-root DIR
                          [--producer DIR] [--workers 2] [--branch-parallel] [--upto N] [--split S]
                          [--max-games N] [--max-minutes M]
    python -B tools/loop_open_parallel.py replay  --part PART ... [--branches] [--branch-parallel]
    python -B tools/loop_open_parallel.py status  --part PART --data-root DIR [--producer DIR]
    python -B tools/loop_open_parallel.py compare STUDY STUDY
    python -B tools/loop_open_parallel.py bench   --plan PILOT --engine DIR --profile DIR --output NEW_DIR [--branch-parallel]
    python -B tools/loop_open_parallel.py shard-export  --part formal --engine DIR --profile DIR --data-root DIR --output NEW_DIR [--split S] [--upto N] [--count N] [--skip N] [--positions P ...] [--retry-failed] [--fork-replay auto|all|none] [--ttl-hours H]
    python -B tools/loop_open_parallel.py shard-run     --shard TASK_DIR --seal SHA256 --engine DIR --profile DIR --work-dir DIR --output NEW_DIR [--workers 2] [--branch-parallel] [--max-games N] [--max-minutes M]
    python -B tools/loop_open_parallel.py shard-import  --part formal --engine DIR --profile DIR --data-root DIR --result RESULT_DIR --seal SHA256 [--workers N] [--branch-parallel] [--verify-replay]
    python -B tools/loop_open_parallel.py shard-export-batch --engine DIR --profile DIR --data-root DIR --manifest EXPORTS.json
    python -B tools/loop_open_parallel.py shard-import-batch --engine DIR --profile DIR --data-root DIR --manifest RESULTS.json [--workers N] [--branch-parallel]
    python -B tools/loop_open_parallel.py shard-release --part formal --engine DIR --profile DIR --data-root DIR (--shard ID | --expired) [--reason TEXT]
    python -B tools/loop_open_parallel.py shard-status  --part formal --data-root DIR

PART is a cell of the sheet, or `formal`. --plan FILE takes a pilot plan without a sheet instead. The study
must already be frozen by the original command. --producer names the clean checkout that froze it, by
default this one.

The study folder ends up byte for byte as the original one-process command leaves it. Games are published in
the frozen order and only while the stop rule still asks for them. --workers 1 plays one game after another.
A stopped call resumes with the same command, and only missing jobs are played.

Two of these commands never work on one study at once. The original commands take no lock: do not start one
while this runs. A running one is noticed and refused. Ctrl-C once lets running games finish, twice ends them.

shard-import replays every game in processes of its own, within the same limits. Without room for one replay or for
all files it has to write (blocks and inodes, asked again before every write), on a full disk, or
after a timeout, a signal or a lost process it publishes nothing, says "paused" and exits with 75. The shard stays
reserved and the same command goes on where it stopped.

status, shard-status and compare only read. Offline shards (shard-export/shard-run/shard-import/shard-release)
let an authorized remote Linux host collect non-overlapping formal train/dev/calibration tasks in its own
temporary directory while the single authoritative coordinator strictly re-verifies raw recordings and proofs
before publishing. Games are real and slow, run them on Dot. See docs/rl-open-parallel.md.
"""
from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BATCH = ('shard-export-batch', 'shard-import-batch')
PAUSED = 75         # EX_TEMPFAIL: nothing was decided, the same command goes on later
sys.dont_write_bytecode = True      # neither an older checkout nor the engine clone may change


def package():
    """training/open_parallel by its path, so that an older producer keeps its own `training`."""
    if 'open_parallel' not in sys.modules:
        folder = ROOT/'training/open_parallel'
        spec = spec_from_file_location('open_parallel', folder/'__init__.py', submodule_search_locations=[str(folder)])
        module = sys.modules['open_parallel'] = module_from_spec(spec)
        spec.loader.exec_module(module)
    from open_parallel import bench, branching, coordinator, report, shard, source, worker
    return argparse.Namespace(bench=bench, branching=branching, coordinator=coordinator,
                              report=report, shard=shard, source=source, worker=worker)


def emit(value):
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


def progress(row):
    print(json.dumps(row, sort_keys=True), file=sys.stderr, flush=True)


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('collect', 'replay', 'status', 'bench', 'compare',
                 'shard-export', 'shard-run', 'shard-import', 'shard-release', 'shard-status', *BATCH):
        sub = stages.add_parser(name)
        sub.add_argument('--producer', type=Path, default=ROOT, help='checkout that froze the study')
        if name == 'compare':
            sub.add_argument('studies', type=Path, nargs=2)
            continue
        if name == 'bench':
            sub.add_argument('--plan', type=Path, required=True, help='a public pilot plan, never a cell of a sheet')
            sub.add_argument('--output', type=Path, required=True, help='new folder for both arms and the report')
            sub.add_argument('--games', type=int, default=4)
        elif name == 'shard-run':
            sub.add_argument('--shard', type=Path, required=True, help='exported task pack folder')
            sub.add_argument('--seal', required=True, help='SHA-256 seal printed by shard-export')
            sub.add_argument('--sheet', type=Path)
            sub.add_argument('--work-dir', type=Path, required=True, help='isolated local temp/resume directory')
            sub.add_argument('--output', type=Path, required=True, help='new folder for the sealed result pack')
        elif name in ('shard-export', 'shard-import', 'shard-release', 'shard-status', *BATCH):
            sub.add_argument('--part', default='formal', choices=('formal',))
            sub.add_argument('--sheet', type=Path)
            sub.add_argument('--data-root', type=Path, required=True)
        else:
            which = sub.add_mutually_exclusive_group(required=True)
            which.add_argument('--part')
            which.add_argument('--plan', type=Path)
            sub.add_argument('--sheet', type=Path)
            sub.add_argument('--data-root', type=Path, required=True)
        if name not in ('status', 'shard-status'):
            sub.add_argument('--engine', type=Path, required=True)
            sub.add_argument('--profile', type=Path, required=True)
            sub.add_argument('--workers', type=int, default=2 if name in ('collect', 'replay', 'bench', 'shard-run') else 1)
        if name in ('collect', 'replay', 'bench', 'shard-run', 'shard-import', 'shard-import-batch'):
            sub.add_argument('--branch-parallel', action='store_true',
                             help='run Q forks in parallel across the shared global worker budget')
        if name in ('collect', 'replay', 'shard-run', 'shard-export', 'shard-import', 'shard-release', *BATCH):
            sub.add_argument('--ahead', type=int, help='jobs that may start beyond the first unsettled one')
            sub.add_argument('--job-minutes', type=float, default=180., help='end a worker after this time')
            sub.add_argument('--worker-gib', type=float, default=2., help='memory to keep free for each worker')
            sub.add_argument('--reserve-gib', type=float, default=1., help='memory that stays free beside the workers')
            sub.add_argument('--disk-gib', type=float, default=5., help='disk that must be free before a start')
        if name in ('collect', 'replay', 'shard-run'):
            sub.add_argument('--max-games', type=int, help='start at most N jobs in this call')
            sub.add_argument('--max-minutes', type=float, help='start nothing new after this time')
        if name in ('collect', 'replay', 'shard-export'):
            sub.add_argument('--split', choices=('train', 'dev', 'calibration'))
            sub.add_argument('--upto', type=int, help='only the first N games of the frozen order, or of --split')
        if name in ('collect', 'shard-export'):
            sub.add_argument('--retry-failed', action='store_true')
        if name == 'replay':
            sub.add_argument('--branches', action='store_true', help='also play every Q fork again')
        if name in BATCH:
            sub.add_argument('--manifest', type=Path, required=True,
                             help='JSON array of export options or {result, seal} pairs, paths relative to cwd')
        if name == 'shard-export':
            sub.add_argument('--output', type=Path, required=True, help='new folder for the sealed task pack')
            sub.add_argument('--count', type=int, help='maximum number of unclaimed formal jobs to pack')
            sub.add_argument('--skip', type=int, default=0, help='skip the first N unclaimed jobs in scope')
            sub.add_argument('--positions', type=int, nargs='+', help='explicit 1-based frozen ordinals')
            sub.add_argument('--fork-replay', choices=('auto', 'all', 'none'), default='auto',
                             help='whether assigned tasks require full Q-fork replay verification')
            sub.add_argument('--ttl-hours', type=float, default=24., help='lease expiry threshold in hours')
        if name == 'shard-import':
            sub.add_argument('--result', type=Path, required=True, help='sealed result pack folder')
            sub.add_argument('--seal', required=True, help='SHA-256 seal printed by shard-run')
            sub.add_argument('--verify-replay', action='store_true',
                             help='authoritative replay (parent + all recorded Q forks) is now mandatory by default; kept as a compatibility no-op')
        if name == 'shard-release':
            target = sub.add_mutually_exclusive_group(required=True)
            target.add_argument('--shard', dest='shard_id', help='open shard_id to revoke and release')
            target.add_argument('--expired', action='store_true', help='release all overdue open shards')
            sub.add_argument('--reason', help='plain text reason recorded in journal')
    return parser.parse_args(argv)


def main(argv=None, *, launch=None):
    argv = sys.argv[1:] if argv is None else argv
    code = package()
    if argv[:1] == ['worker']:
        return code.worker.main(argv[1])
    args = arguments(argv)
    if args.stage in BATCH:
        from open_parallel import ledger
        packs = ledger.load(args.manifest)
    start = time.monotonic()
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
    if args.stage == 'shard-run':
        limits = code.coordinator.Limits(args.workers, ahead=args.ahead, worker_gib=args.worker_gib,
                                         reserve_gib=args.reserve_gib, disk_gib=args.disk_gib,
                                         job_minutes=args.job_minutes)
        done = code.shard.run_shard(
            args.shard, seal=args.seal, engine=args.engine, profile=args.profile,
            work_dir=args.work_dir, output=args.output, producer_root=args.producer, producer=producer,
            sheet=args.sheet, limits=limits, max_games=args.max_games, max_minutes=args.max_minutes,
            launch=launch, say=progress, branch_parallel=args.branch_parallel)
        emit(done)
        return PAUSED if done['status'] == 'paused' else int(bool(done['lost']))
    select = {k: str(v.absolute()) if isinstance(v, Path) else v
              for k, v in (('sheet', getattr(args, 'sheet', None)), ('part', getattr(args, 'part', None)),
                           ('plan', getattr(args, 'plan', None))) if v is not None}
    base = producer.base(args.data_root)
    if args.stage in ('status', 'shard-status'):
        part = code.source.Part(producer, base, **select)
        view = code.report.status if args.stage == 'status' else code.shard.shard_status
        emit(view(part))
        if part.history is not None:
            progress(dict(stage='history', **part.history.stats))
        return 0
    limits = code.coordinator.Limits(args.workers, ahead=args.ahead, worker_gib=args.worker_gib,
                                     reserve_gib=args.reserve_gib, disk_gib=args.disk_gib, job_minutes=args.job_minutes)
    part = code.source.Part(producer, base, engine=args.engine, profile=args.profile, **select)
    if args.stage in BATCH:
        prepared = time.monotonic()
        progress(dict(stage='shard-init', seconds=round(prepared-start, 6)))
        action = code.shard.export_shards if args.stage == 'shard-export-batch' else code.shard.import_shards
        options = dict(branch_parallel=args.branch_parallel) if args.stage == 'shard-import-batch' else {}
        done = action(part, select, engine=args.engine, profile=args.profile, packs=packs,
                      limits=limits, launch=launch, say=progress, **options)
        emit(dict(done, init_seconds=round(prepared-start, 6), total_seconds=round(time.monotonic()-start, 6)))
        return PAUSED if done['status'] == 'paused' else int(done['status'] == 'refused')
    if args.stage == 'shard-export':
        done = code.shard.export_shard(
            part, select, engine=args.engine, profile=args.profile, output=args.output,
            split=args.split, upto=args.upto, count=args.count, skip=args.skip, positions=args.positions,
            retry_failed=args.retry_failed, fork_replay=args.fork_replay, ttl_hours=args.ttl_hours,
            limits=limits, launch=launch, say=progress)
        emit(done)
        return 0
    if args.stage == 'shard-import':
        done = code.shard.import_shard(
            part, select, engine=args.engine, profile=args.profile, result_dir=args.result,
            seal=args.seal, verify_replay=True, limits=limits, launch=launch, say=progress,
            branch_parallel=args.branch_parallel)
        emit(done)
        return PAUSED if done['status'] == 'paused' else 0
    if args.stage == 'shard-release':
        done = code.shard.release_shard(
            part, select, engine=args.engine, profile=args.profile, shard_id=args.shard_id,
            expired=args.expired, reason=args.reason, limits=limits, launch=launch, say=progress)
        emit(done)
        return 0
    kind = code.source.GAME if args.stage == 'collect' else code.source.FORKS if args.branches else code.source.PARENT
    done = code.coordinator.Coordinator(
        part, select, kind, engine=args.engine, profile=args.profile, limits=limits, upto=args.upto, split=args.split,
        retry=getattr(args, 'retry_failed', False), max_games=args.max_games, max_minutes=args.max_minutes,
        launch=launch, say=progress, branch_parallel=args.branch_parallel).run()
    emit(done)
    return 1 if done['parallel']['lost'] else 0


if __name__ == '__main__':
    sys.exit(main())
