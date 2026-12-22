"""Deterministic indexed, resumable second-order battles."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json

from tools import net_early_run as runner, net_wave as wave, project_data


def worker(index, root, split, part, sim, profile):
    target = runner.part_file(index, root, split, part, sim, profile, pairs=wave)
    return split, part, target.parent.name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'status', 'prepare', 'evaluate'))
    parser.add_argument('--sim-root', type=Path)
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--index', type=Path)
    parser.add_argument('--split', choices=wave.SPLITS, action='append')
    args = parser.parse_args(argv)
    root = project_data.data_root(args.data_dir)
    index = args.index or root/'training/ab-net-073-v1/index'
    if args.action == 'prepare':
        from tools.net_wave_job import prepare
        print(prepare(root, index)['job'])
        return
    if args.action == 'evaluate':
        from tools.net_wave_report import evaluate
        print(evaluate(root, index)['test']['checks'])
        return
    if args.action == 'status':
        print(json.dumps(runner.status(index, root, pairs=wave)))
        return
    if not args.sim_root or not args.profile or args.workers < 1:
        parser.error('need a simulator, profile and positive number of workers')
    selected = set(args.split or wave.SPLITS)
    jobs = [(s, i) for s, n in wave.SPLITS.items() if s in selected for i in range(n)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(worker, index, root, s, i, args.sim_root, args.profile) for s, i in jobs]
        try:
            for i, f in enumerate(as_completed(tasks), 1):
                print(i, len(jobs), *f.result(), flush=True)
        except BaseException:
            for f in tasks:
                f.cancel()
            raise


if __name__ == '__main__':
    main()
