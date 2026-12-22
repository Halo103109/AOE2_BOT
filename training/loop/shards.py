"""Store and stream one opening family at a time. Keep all mirrors and sibling labels together."""
from __future__ import annotations

from collections import defaultdict
from itertools import islice
from pathlib import Path

from . import archive, games
from .protocol import digest, require
from .splits import check

SCHEMA = 'ab.loop.shards.v1'


def build(root, task, summaries, *, reference, engine, split, salt, behavior=None):
    """Assemble per-opening artifacts, including an explicit no-trigger list."""
    from .data import validate
    root = Path(root)
    directory = root/'datasets'/task
    groups = defaultdict(list)
    for item in summaries:
        groups[item['job']['family']].append(item)
    chunks = []
    empty = []
    for family, batch in sorted(groups.items()):
        if task == 'q' and not any(any(v['status'] == 'branched' for v in s['probes']) for s in batch):
            empty.append(dict(family=family, matches=[s['match'] for s in batch]))
            continue
        shard = games.assemble(task, archive.records(root, batch), reference=reference, salt=salt,
                               engine=engine, split=split, behavior=behavior)
        stats = validate(shard)
        require(stats['families'] == 1, 'unexpected family boundary')
        key = digest(shard)
        archive.write(directory/f'{key}.json.gz', shard)
        chunks.append(dict(family=family, key=key, stats=stats, audits=shard['audits']))
    index = dict(schema=SCHEMA, task=task, reference=reference, engine=engine, split=split,
                 salt=salt, behavior=behavior, chunks=chunks, untriggered=empty, results=digest(summaries))
    archive.write(directory/'index.json.gz', index)
    return open_index(directory)


class Rows:
    """Weights from single-opening datasets are rescaled for global SGD."""
    def __init__(self, source):
        self.source = source
        self.size = sum(c['stats']['samples'] for c in source.index['chunks'])
        self.effective = sum(c['stats']['samples'] > 0 for c in source.index['chunks'])

    def __len__(self):
        return self.size

    def __iter__(self):
        for c in self.source.index['chunks']:
            data = self.source.shard(c)
            n = len(data['rows'])
            if n:
                scale = self.size/(self.effective*n)
                for row in data['rows']:
                    yield dict(row, weight=row['weight']*scale)


class DiskData(dict):
    def __init__(self, root, manifest):
        self.root = Path(root)
        self.index = manifest
        require(manifest['schema'] == SCHEMA, 'unknown sharded data')
        super().__init__({k: manifest[k] for k in ('task', 'reference', 'engine', 'split', 'salt', 'behavior')})
        self['audits'] = [a for c in self.index['chunks'] for a in c['audits']]
        self['rows'] = Rows(self)

    def shard(self, desc):
        from .protocol import fingerprint
        require(fingerprint(desc['key']), 'invalid part key')
        return archive.read(self.root/(desc['key']+'.json.gz'), desc['key'])

    def validate(self, *, for_fit):
        from .data import validate
        stats = []
        groups = set()
        for chunk in self.index['chunks']:
            ds = self.shard(chunk)
            require(all(ds[k] == self[k] for k in ('reference', 'engine', 'task', 'salt', 'split', 'behavior'))
                    and ds['audits'] == chunk['audits'] and chunk['family'] not in groups and
                    all(a['family'] == chunk['family'] for a in ds['audits']), 'shard metadata drift')
            result = validate(ds, for_fit=for_fit and bool(ds['rows']))
            require(chunk['stats'] == result, 'shard counts changed')
            stats.append(result)
            groups.add(chunk['family'])
        require(stats and len({s['source'] for s in stats}) == 1, 'no consistent records, inspect triggers')
        check(self['audits'], salt=self['salt'])
        if for_fit:
            require(self['split'] == 'train' and len(self['rows']) and stats[0]['source'] != 'synthetic',
                    'require training data')
        if self['task'] == 'ppo':
            require(len({(a['gamma'], a['lam']) for a in self['audits']}) == 1,
                    'mixed discount settings')
        return dict(families=self['rows'].effective, attempted_families=len(groups),
                    untriggered=len(self.index['untriggered']), episodes=len(self['audits']),
                    samples=len(self['rows']), source=stats[0]['source'],
                    censored=sum(c['censored'] for c in stats))


def open_index(folder):
    return DiskData(folder, archive.read(Path(folder)/'index.json.gz'))


def dataset_id(ds):
    return digest(ds.index if isinstance(ds, DiskData) else ds)


def batches(rows, size, rng=None):
    """Shuffle bounded buffers. Include the last partial batch exactly once."""
    require(type(size) is int and size > 0, 'invalid batch size')
    source = iter(rows)
    while True:
        items = list(islice(source, (4 if rng else 1)*size))
        if not items:
            break
        if rng:
            rng.shuffle(items)
        for i in range(0, len(items), size):
            yield items[i:i+size]
