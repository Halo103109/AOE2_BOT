"""Content-keyed, restartable rollout store. No private game files leave this machine."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

from tools import project_data
from . import arena, policy


def encode(obj):
    return (json.dumps(obj, allow_nan=False, ensure_ascii=False, sort_keys=True,
                       separators=(',', ':')) + '\n').encode()


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    body = encode(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f'refusing to replace {path}')
        return
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_bytes(body)
    tmp.replace(path)


def _start(root, profile):
    global _env
    _env = arena.load(root, profile)


def _roll(job):
    return arena.play(job, *_env)


class Pool:
    def __init__(self, root, profile, directory, workers):
        self.base = Path(directory)
        self.context = arena.identify(root, profile)
        sources = [arena, policy, arena.net_opening, arena.net_ramp, arena.net_ramp.clock,
                   arena.net_opening.net_colony, arena.net_opening.net_match]
        self.context['code'] = {m.__name__: sha256(Path(m.__file__).read_text('utf8').encode()).hexdigest()
                                for m in sources}
        self.workers = workers
        self.executor = ProcessPoolExecutor(max_workers=workers, initializer=_start,
                                            initargs=(root, profile))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.executor.shutdown(cancel_futures=True)

    def run(self, label, jobs):
        if not jobs:
            raise ValueError('empty schedule')
        folder = self.base/label
        manifest = dict(context=self.context, jobs=jobs)
        key = digest(manifest)
        save(folder/'plan.json', manifest)
        t0 = monotonic()
        pending, rows = {}, [None]*len(jobs)
        for i, job in enumerate(jobs):
            path = folder/f'{i:05d}.json'
            if path.exists():
                stored = read(path)
                row = stored['row']
                if (stored['plan'] != key or stored['id'] != i or
                        stored['hash'] != digest(row)):
                    raise ValueError(f'incompatible cached rollout {i}')
                rows[i] = row
            else:
                pending[self.executor.submit(_roll, job)] = i
        print(f'{label} resuming {len(rows)-len(pending)}/{len(rows)} ({self.workers} workers)', flush=True)
        for count, fut in enumerate(as_completed(pending), len(rows)-len(pending)+1):
            i = pending[fut]
            row = rows[i] = fut.result()
            save(folder/f'{i:05d}.json', dict(plan=key, id=i, row=row, hash=digest(row)))
            if count % 16 == 0 or count == len(rows):
                print(f'{label} {count}/{len(rows)} {monotonic()-t0:.1f}s', flush=True)
        save(folder/'summary.json', dict(plan=key, records=digest(rows), n=len(rows)))
        return rows


def parser():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--out', type=Path, default=project_data.data_root()/'training/ab-net-080-economy')
    p.add_argument('--workers', type=int, default=4)
    return p


def pilot():
    return [arena.game(seed, seat, arm, seconds=1500, opponent='boom' if seed%2 else 'rush')
            for seed in range(800010, 800022) for seat in (1, 2)
            for arm in ('A', 'B', 'food', 'wood')]


if __name__ == '__main__':
    args = parser().parse_args()
    with Pool(args.engine, args.profile, args.out, args.workers) as pool:
        pool.run('pilot', pilot())
