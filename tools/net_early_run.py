"""Produce, resume and verify the 0.7.0 experiment, one independent part per worker."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from tools import net_early as pairs, project_data

ROOT = Path(__file__).resolve().parents[1]


def lookup(index, root, split, part, *, pairs=pairs):
    if (split not in pairs.SPLITS or type(part) is not int
            or not 0 <= part < pairs.SPLITS[split]):
        raise ValueError('invalid split or index')
    ref = Path(index) / f'{split}-{part}.json'
    info = json.loads(ref.read_bytes())
    target = Path(info['path'])
    if not target.is_absolute():
        target = root / target
    if (target.name != 'result.json' or target.is_symlink()
            or (root / 'simulations').resolve() not in target.resolve(strict=True).parents):
        raise ValueError('simulation index outside data directory')
    project_data.verify(target.parent)
    payload = target.read_bytes()
    if sha256(payload).hexdigest() != info['sha256']:
        raise ValueError('index digest mismatch')
    pairs.verify(json.loads(payload), split, part)
    return target


def part_file(index, root, split, part, sim_root, profile, *, pairs=pairs):
    # Validate indices before forming a path. A bad existing part is never overwritten.
    if (split not in pairs.SPLITS or type(part) is not int
            or not 0 <= part < pairs.SPLITS[split]):
        raise ValueError('invalid split or index')
    index.mkdir(exist_ok=True, parents=True)
    ref = index / f'{split}-{part}.json'
    if not ref.exists():
        record = pairs.run(sim_root, profile, split, part)
        path = pairs.seal(record, root)
        meta = dict(path=path.resolve().relative_to(root.resolve()).as_posix(),
                    sha256=sha256(path.read_bytes()).hexdigest())
        with ref.open('x', encoding='utf8', newline='\n') as f:
            f.write(json.dumps(meta) + '\n')
    return lookup(index, root, split, part, pairs=pairs)


def status(index, root, *, pairs=pairs, per_case=None):
    summary = {}
    for split, n in pairs.SPLITS.items():
        todo = []
        for i in range(n):
            if not (index / f'{split}-{i}.json').exists():
                todo.append(i)
                continue
            lookup(index, root, split, i, pairs=pairs)
        summary[split] = dict(completed=n-len(todo), parts=n, remaining=todo,
                              encounters=(n-len(todo))*pairs.BATCH*(per_case or pairs.REPEATS*4))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('part', 'status', 'prepare', 'evaluate'))
    p.add_argument('--index', type=Path, default=ROOT/'build/research/net-070')
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--sim-root', type=Path)
    p.add_argument('--profile', type=Path)
    p.add_argument('--split', choices=pairs.SPLITS)
    p.add_argument('--part', type=int)
    args = p.parse_args(argv)
    root = project_data.data_root(args.data_dir)
    folder = root / 'training/ab-net-070-v1'

    def read(split):
        return [lookup(args.index, root, split, i) for i in range(pairs.SPLITS[split])]

    if args.action == 'part':
        if not args.sim_root or not args.profile or args.part is None or not args.split:
            p.error('need --sim-root --profile --split --part')
        print(part_file(args.index, root, args.split, args.part, args.sim_root, args.profile))
    elif args.action == 'status':
        print(json.dumps(status(args.index, root), allow_nan=False))
    elif args.action == 'prepare':
        from tools import net_early_data
        meta = net_early_data.prepare({s: read(s) for s in ('train', 'valid')}, folder)
        print(meta['job'], folder/'net_070.ipynb')
    else:
        from tools import net_early_report
        from tools.net_retreat_data import snapshot
        # Confirm the frozen choice before opening test outcomes.
        net_early_report.recheck(folder)
        result = net_early_report.evaluate(folder, read('test'))
        target = folder / 'assessment.json'
        snapshot(target, (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode())
        print(result['test']['checks'], target)


if __name__ == '__main__':
    main()
