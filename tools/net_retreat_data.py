"""Read and pin maneuver outcomes in group order, without copying logs to Colab."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from tools import net_lure as lure, project_data


def read_part(path, split, part):
    project_data.verify(path.parent)
    raw = path.read_bytes()
    record = json.loads(raw)
    lure.verify(record, split, part)
    return record['rows'], sha256(raw).hexdigest()


def snapshot(path, raw):
    if not path.exists():
        with path.open('xb') as output:
            output.write(raw)
    if path.read_bytes() != raw:
        raise ValueError(f'{path.name} already has different content')


def prepare(paths, dest):
    """Only the training and validation partitions are packed into the notebook."""
    from tools.net_retreat_job import save
    from training.net_retreat import decode_fire, digest, serialize
    dest.mkdir(parents=True, exist_ok=True)
    if set(paths) != {'train', 'valid'}:
        raise ValueError('hold the test partition back')
    splits, sources, seen = {}, [], set()
    for split in ('train', 'valid'):
        if len(paths[split]) != lure.SPLITS[split]:
            raise ValueError('wrong number of parts')
        rows = []
        for part, path in enumerate(paths[split]):
            cases, fingerprint = read_part(path, split, part)
            sources.append(dict(split=split, part=part, sha256=fingerprint))
            rows.extend(cases)
        raw = serialize(rows)
        panel = decode_fire(raw, split)
        inputs = set(map(tuple, panel['x']))
        if not inputs.isdisjoint(seen):
            raise ValueError('train and validation overlap')
        seen.update(inputs)
        snapshot(dest / (split + '.bin'), raw)
        splits[split] = panel
    job = save(dest)
    meta = dict(schema='ab.net.fire.inputs.v1', job=job, sources=sources, digest=digest(splits))
    snapshot(dest / 'sources.json', (json.dumps(meta, indent=2) + '\n').encode())
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    for name in ('train', 'valid'):
        parser.add_argument('--' + name, type=Path, nargs=lure.SPLITS[name], required=True)
    args = parser.parse_args()
    print(prepare({'train': args.train, 'valid': args.valid}, args.dest)['job'])


if __name__ == '__main__':
    main()
