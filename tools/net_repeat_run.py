"""Collect paired repeats of two training partitions without changing the training set."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from tools import net_drill as drill, net_repeat as repeat, project_data


PROTOCOL = 'ab.range.repeats.v1'


def cases(part, trial):
    if type(part) is not int or part not in repeat.PARTS or type(trial) is not int or not 1 <= trial <= repeat.EXTRA_SEEDS:
        raise ValueError('requires training part 0 or 1 and repeat 1 to 4')
    return [dict(x['case'], seed=x['seeds'][trial]) for x in repeat.design() if x['part'] == part]


def verify(record, part, trial):
    if trial == 0:
        if part not in repeat.PARTS:
            raise ValueError('unexpected partition')
        drill.verify(record, repeat.SPLIT, part)
        return
    expected = cases(part, trial)
    if (record['schema'] != PROTOCOL or record['trial'] != trial or record['part'] != part
            or record['split'] != repeat.SPLIT or record['engine'] != drill.report.ENGINE
            or record['fingerprint'] != drill.arena.PROFILE
            or record['systems_sha256'] != drill.report.SYSTEMS or record['limit_s'] != drill.HORIZON
            or [r['case'] for r in record['rows']] != expected
            or any(row['paired'] != drill.arena.paired(row) for row in record['rows'])):
        raise ValueError('unexpected repeat data')


def run(sim_root, profile, part, trial, directory=None):
    entries = cases(part, trial)
    record = drill.play_entries(sim_root, profile, repeat.SPLIT, part, entries)
    record.update(schema=PROTOCOL, trial=trial)
    verify(record, part, trial)

    def write(path):
        path.write_text(json.dumps(record, sort_keys=True, separators=(',', ':'),
                                   allow_nan=False) + '\n', encoding='utf8', newline='\n')

    path = project_data.publish('simulations', 'ab-range-repeat', write, directory=directory)
    project_data.verify(path.parent)
    return path


def report(paths):
    """Consume original partition, then repeats 1..4, in ascending partition order."""
    if len(paths) != len(repeat.PARTS) * repeat.RUNS:
        raise ValueError('need 2 original partitions and 8 repeats')
    table, sources = [], []
    for part in repeat.PARTS:
        columns = []
        for trial in range(repeat.RUNS):
            path = paths[len(sources)]
            project_data.verify(path.parent)
            raw = path.read_bytes()
            record = json.loads(raw)
            verify(record, part, trial)
            columns.append([row['paired'] for row in record['rows']])
            sources.append(dict(part=part, trial=trial, sha256=sha256(raw).hexdigest()))
        table.extend([list(row) for row in zip(*columns, strict=True)])
    return dict(schema=PROTOCOL, engine=drill.report.ENGINE, profile=drill.arena.PROFILE,
                seconds=drill.HORIZON, split=repeat.SPLIT, sources=sources,
                groups=repeat.summarize(table), margins=table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sim = sub.add_parser('collect')
    sim.add_argument('profile', type=Path)
    sim.add_argument('--sim-root', type=Path, required=True)
    sim.add_argument('--part', type=int, required=True, choices=repeat.PARTS)
    sim.add_argument('--trial', type=int, required=True, choices=range(1, repeat.RUNS))
    sub.add_parser('report').add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    if args.command == 'collect':
        print(run(args.sim_root, args.profile, args.part, args.trial))
    else:
        print(json.dumps(report(args.paths), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
