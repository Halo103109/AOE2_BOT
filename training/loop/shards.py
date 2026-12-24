"""Stream one game at a time while weighting openings, groups and sibling actions equally."""
from __future__ import annotations

from collections import Counter
from itertools import islice
from pathlib import Path

from . import archive, comparison, games
from .protocol import digest, require
from .splits import check

SCHEMA = 'ab.loop.shards.v3'


def _groups(shard):
    key = 'start' if shard['task'] == 'q' else 'match'
    return len({(r[key], r['seat']) for r in shard['rows']})


def build(root, task, summaries, *, reference, engine, split, salt, behavior=None):
    """Keep one trajectory or set of sibling groups in memory, irrespective of league size."""
    from .data import validate
    root = Path(root)
    directory = root/'datasets'/task
    require(summaries and len({s['match'] for s in summaries}) == len(summaries), 'duplicate games')
    chunks, empty = [], []
    for s in summaries:
        j = s['job']
        require(s['engine'] == engine and j['split'] == split and j['salt'] == salt,
                'conflicting source game')
        source = dict(family=j['family'], match=s['match'], seed=j['seed'], split=split, source=s['source'])
        if task == 'q' and not any(v['status'] == 'branched' for v in s['probes']):
            empty.append(source)
            continue
        shard = games.assemble(task, archive.records(root, [s]), reference=reference, salt=salt,
                               engine=engine, split=split, behavior=behavior)
        stats = validate(shard)
        require(stats['attempted_families'] == 1 and all(a['family'] == j['family'] and a['match'] == s['match']
                and a['seat'] == j['seat'] for a in shard['audits']),
                'unexpected family boundary')
        key = digest(shard)
        archive.write(directory/f'{key}.json.gz', shard)
        chunks.append(dict(**source, key=key, groups=_groups(shard), stats=stats, audits=shard['audits']))
        del shard
    index = dict(schema=SCHEMA, task=task, reference=reference, engine=engine, split=split,
                 salt=salt, behavior=behavior, chunks=chunks, untriggered=empty, results=digest(summaries))
    archive.write(directory/'index.json.gz', index)
    return open_index(directory)


class Rows:
    """Weights from single-opening datasets are rescaled for global SGD."""
    def __init__(self, source):
        self.source = source
        self.size = sum(c['stats']['samples'] for c in source.index['chunks'])
        self.groups = Counter()
        for c in source.index['chunks']:
            if c['groups']:
                self.groups[c['family']] += c['groups']
        self.effective = len(self.groups)

    def __len__(self):
        return self.size

    def __iter__(self):
        return self.stream()

    def stream(self, rng=None):
        parts = list(self.source.index['chunks'])
        if rng is not None:
            rng.shuffle(parts)
        for c in parts:
            data = self.source.shard(c)
            n = len(data['rows'])
            if n:
                # A game with two labeled Q starts gets twice the mass of a
                # game with one, irrespective of alternatives per start.
                scale = self.size*c['groups']/(self.effective*self.groups[c['family']]*n)
                for row in data['rows']:
                    yield dict(row, weight=row['weight']*scale)
            del data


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
        sources = self.index['chunks']+self.index['untriggered']
        require(len({s['match'] for s in sources}) == len(sources)
                and all(s['split'] == self['split'] for s in sources), 'duplicate games or mixed partitions')
        groups = {s['family'] for s in sources}
        keys = set()
        for chunk in self.index['chunks']:
            ds = self.shard(chunk)
            require(all(ds[k] == self[k] for k in ('reference', 'engine', 'task', 'salt', 'split', 'behavior'))
                    and ds['audits'] == chunk['audits'] and chunk['groups'] == _groups(ds)
                    and all(a['family'] == chunk['family'] and a['seed'] == chunk['seed']
                            and a['match'] == chunk['match']
                            for a in ds['audits']), 'shard metadata drift')
            for a in ds['audits']:
                key = (a['start'] if self['task'] == 'q' else a['match'], a['seat'])
                require(key not in keys, 'duplicated trajectory or intervention')
                keys.add(key)
            result = validate(ds, for_fit=for_fit and bool(ds['rows']))
            # Old v3 indexes stored attempted families under "families".
            # Recompute both shapes from the actual shard; no stored value
            # grants training support, and legacy indexes stay read-only.
            known = [result]
            if self['task'] == 'q' and not any('comparison' in a for a in ds['audits']):
                known.append({k: v for k, v in result.items() if k not in comparison.COUNTS})
            for current in tuple(known):
                old = dict(current, families=current['attempted_families'])
                del old['attempted_families']
                known.append(old)
            require(chunk['stats'] in known, 'shard counts changed')
            stats.append(result)
            del ds
        require(stats and len({s['source'] for s in stats}) == 1, 'no consistent records, inspect triggers')
        check(self['audits']+sources, salt=self['salt'])
        if for_fit:
            require(self['split'] == 'train' and len(self['rows']) and stats[0]['source'] != 'synthetic',
                    'require training data')
        if self['task'] == 'ppo':
            require(len({(a['gamma'], a['lam']) for a in self['audits']}) == 1,
                    'mixed discount settings')
        return dict(families=self['rows'].effective, attempted_families=len(groups),
                    untriggered=len(self.index['untriggered']), episodes=len(self['audits']),
                    samples=len(self['rows']), source=stats[0]['source'],
                    censored=sum(c['censored'] for c in stats),
                    **(comparison.counts(self['audits']) if self['task'] == 'q' else {}))


def open_index(folder):
    return DiskData(folder, archive.read(Path(folder)/'index.json.gz'))


def dataset_id(ds):
    return digest(ds.index if isinstance(ds, DiskData) else ds)


def batches(rows, size, rng=None):
    """Shuffle bounded buffers. Include the last partial batch exactly once."""
    require(type(size) is int and size > 0, 'invalid batch size')
    source = rows.stream(rng) if hasattr(rows, 'stream') else iter(rows)
    while True:
        items = list(islice(source, (2 if rng else 1)*size))
        if not items:
            break
        if rng:
            rng.shuffle(items)
        for i in range(0, len(items), size):
            yield items[i:i+size]
