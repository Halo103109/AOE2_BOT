"""Generate, resume, prepare and evaluate 0.7.1. Final test stays local."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from tools import net_arc as arc, net_early_run as parts, project_data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('part', 'status', 'prepare', 'evaluate'))
    p.add_argument('--index', type=Path, default=parts.ROOT/'build/research/net-071')
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--sim-root', type=Path)
    p.add_argument('--profile', type=Path)
    p.add_argument('--split', choices=arc.SPLITS)
    p.add_argument('--part', type=int)
    args = p.parse_args(argv)
    root = project_data.data_root(args.data_dir)
    folder = root/'training/ab-net-071-v1'

    def read(split):
        return [parts.lookup(args.index, root, split, i, pairs=arc) for i in range(arc.SPLITS[split])]

    if args.action == 'part':
        if not args.sim_root or not args.profile or args.part is None or not args.split:
            p.error('need --sim-root --profile --split --part')
        print(parts.part_file(args.index, root, args.split, args.part, args.sim_root, args.profile, pairs=arc))
    elif args.action == 'status':
        print(json.dumps(parts.status(args.index, root, pairs=arc, per_case=18), allow_nan=False))
    elif args.action == 'prepare':
        from tools import net_raid_data
        meta = net_raid_data.prepare({s: read(s) for s in ('train', 'valid')}, folder, arc=True)
        print(meta['job'], folder/'net_071.ipynb')
    else:
        from tools import net_arc_data, net_link, net_raid_per
        from tools.net_retreat_data import snapshot
        net_arc_data.recheck(folder)
        old = root/'training/ab-net-069-v1/model.json'
        baseline = net_raid_per.read(old, net_link.RAID_TRAIN)
        result = net_arc_data.evaluate(folder, read('test'), baseline)
        result['baseline_sha256'] = sha256(old.read_bytes()).hexdigest()
        target = folder/'assessment.json'
        snapshot(target, (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode())
        print(result['test']['checks'], target)


if __name__ == '__main__':
    main()
