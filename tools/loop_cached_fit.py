"""Optional RAM cache for repeated reads during a frozen reference fit.

Keep the original experiment, split checks, shard validation, row weighting,
batching, optimizer and checkpoints. Only memoize a *successful* sealed JSON
read. Rehash the compressed file on every access, even on a hit. Never execute
or deserialize a cache from disk. Uncached shards still use the ordinary reader.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from threading import Lock

from training.loop import archive, shards
from training.loop.experiment import Experiment
from training.loop.protocol import fingerprint, require


def _readonly(*args, **kwargs):
    raise TypeError('read-only cached shard')


class _List(list):
    __slots__ = ()
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _readonly
    append = clear = extend = insert = pop = remove = reverse = sort = _readonly


class _Dict(dict):
    __slots__ = ()
    __setitem__ = __delitem__ = __ior__ = _readonly
    clear = pop = popitem = setdefault = update = _readonly


def _freeze(value):
    """Preserve JSON types, order and float values, including negative zero."""
    size = 0

    def visit(v):
        nonlocal size
        if type(v) is list:
            v = _List(visit(i) for i in v)
        elif type(v) is dict:
            v = _Dict((visit(k), visit(x)) for k, x in v.items())
        # Count repeated references too. A budget for resident JSON, not for
        # model weights, temporary validation and the currently streaming game.
        size += sys.getsizeof(v)
        return v

    result = visit(value)
    return result, size


class Cache:
    def __init__(self, limit, progress=None):
        require(type(limit) is int and limit >= 0, 'invalid cache budget')
        self.limit = limit
        self.used = self.hits = self.loads = 0
        self._records = {}
        self._stream = set()
        self._progress = progress
        self._lock = Lock()

    def read(self, path, key):
        require(fingerprint(key), 'invalid part key')
        raw = path.read_bytes()
        stamp = sha256(raw).digest()
        with self._lock:
            found = self._records.get((path, key))
            if found is not None:
                require(stamp == found[0], 'cached shard changed')
                self.hits += 1
                return found[1]
            self.loads += 1
            room = 0 if (path, key) in self._stream else self.limit-self.used
            report = self.loads == 1 or self.loads % 8 == 0
        if report and self._progress:
            self._progress(dict(stage='reading', task=path.parent.name, cache=self.stats()))
        result = archive.read(BytesIO(raw), key)
        if room < len(raw):
            return result
        frozen, size = _freeze(result)
        with self._lock:
            if size <= self.limit-self.used and (path, key) not in self._records:
                self._records[path, key] = stamp, frozen
                self.used += size
                return frozen
            # The budget only shrinks. Avoid paying for another frozen copy
            # next epoch when this shard could not fit the first time.
            self._stream.add((path, key))
        return result

    def stats(self):
        with self._lock:
            return dict(reads=self.loads, hits=self.hits, cached=len(self._records),
                        bytes=self.used, budget=self.limit)


class CachedData(shards.DiskData):
    def __init__(self, source, cache):
        super().__init__(source.root, source.index)
        self.cache = cache

    def shard(self, desc):
        key = desc['key']
        require(fingerprint(key), 'invalid part key')
        return self.cache.read(self.root/(key+'.json.gz'), key)


class CachedFit(Experiment):
    def __init__(self, *args, cache, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache = cache

    def _dataset(self, split, task):
        source = super()._dataset(split, task)
        return CachedData(source, self.cache)


def main(argv=None):
    from training.loop.__main__ import emit
    from tools.loop_reference import prepare
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--heads', choices=('clone', 'value', 'q'), nargs='+', required=True)
    parser.add_argument('--parallel-heads', type=int, default=3)
    parser.add_argument('--cache-mib', type=int, required=True, help='Shared host memory budget for JSON only')
    args = parser.parse_args(argv)
    original = prepare(args.study, 'train', plan=args.plan, engine=args.engine, profile=args.profile)
    cache = Cache(args.cache_mib*2**20, progress=emit)
    ex = CachedFit(original.study, original.base, progress=emit, cache=cache)
    emit(dict(study=ex.study.id, tasks=args.heads, cache=cache.stats()))
    result = ex.fit_heads(tasks=args.heads, parallel=args.parallel_heads)
    emit(dict(study=ex.study.id, result=result, cache=cache.stats()))


if __name__ == '__main__':
    main()
