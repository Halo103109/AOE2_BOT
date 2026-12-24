"""Replay many open games a few at a time, keep each one, and merge them into the ordinary package.

One finished game is one immutable file, named after everything that decides its rows: recording,
family, salt, pinned engine and rules, feature schema, and the source of the exporter and the loop.
A stopped export therefore continues where it was, and a change to any of these replays the game.

Merging holds the rows of one game at a time. package.write produces the files, so the result has
the same bytes as an export in one piece. Sealed games never enter a cache.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import shutil
import sys
import zlib

from training.loop import archive, pool
from training.loop.protocol import digest, require
from training.loop.sim_evidence import Refused, need
from training.loop.splits import partition

from . import package, replay, schema

MEASURED = 'aoe2.referee.measured.v1'
BATCH = 8
DAMAGE = (OSError, EOFError, ValueError, KeyError, TypeError, zlib.error)


def sources(version='v1'):
    """Code and contracts that decide the rows of a game, the same for every game of one run."""
    profile = schema.PROFILES[version]
    return dict(package=profile.package, engine=profile.engine, rule=profile.rule, features=profile.feature_schema,
                inputs=schema.INPUT_SCHEMA, exporter=package.producer()['files'],
                loop=pool._tree(Path(pool.__file__).resolve().parent))


class Cache:
    """Finished games and refusals under one folder. Files are only ever added."""
    def __init__(self, root, version='v1'):
        self.root, self.version = Path(root).absolute(), version
        self.sources = sources(version)

    def identity(self, item, *, salt, fixture):
        require(partition(item['family'], salt) != schema.SEALED, 'sealed games are never cached')
        return dict(schema=MEASURED, recording=item['sha256'], family=item['family'], salt=salt, fixture=fixture,
                    sources=self.sources)

    def path(self, identity):
        return self.root/'games'/f'{digest(identity)}.json.gz'

    def rows(self, identity):
        """The stored rows of one game, or a refusal that names the damaged file."""
        path = self.path(identity)
        try:
            found = archive.read(path)
            require(found['identity'] == identity, 'rows of another game')
            result = found['result']
            match = result['match']
            require((match['recording'], match['family'], match['split'], match['source'])
                    == (identity['recording'], identity['family'], partition(identity['family'], identity['salt']),
                        'synthetic' if identity['fixture'] else 'sim'), 'rows of another game')
        except DAMAGE as exc:
            raise Refused(f'cache_damaged/{path.name}', 'MISMATCH') from exc
        return result

    def head(self, identity):
        """Everything but the frames, which are only counted. None if the game was not replayed yet."""
        if not self.path(identity).exists():
            return None
        result = self.rows(identity)
        return dict(match=result['match'], labels=result['labels'], events=result['events'],
                    frames=len(result['frames']), contexts=[f['context'] for f in result['frames'][:1]])

    def refuse(self, identity, reason, status):
        body = dict(identity=identity, reason=reason, status=status)
        archive.write(self.root/'refused'/digest(identity)/f'{digest(body)}.json.gz', body)

    def refusal(self, identity):
        """Why a strict replay last refused this game, or None."""
        found = sorted((self.root/'refused'/digest(identity)).glob('*.json.gz'))
        return archive.read(found[0])['reason'] if found else None

    def bytes(self):
        return sum(p.stat().st_size for p in (self.root/'games').glob('*.json.gz'))


class Frames:
    """The frames of one cached game, read again for each pass instead of being kept."""
    def __init__(self, cache, identity, count):
        self.cache, self.identity, self.count = cache, identity, count

    def __len__(self):
        return self.count

    def __iter__(self):
        return iter(self.cache.rows(self.identity)['frames'])


# --- worker, inside the isolated process ---

def _peak():
    """Largest memory of this process so far in bytes, where the system reports it."""
    if not sys.platform.startswith('linux'):
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024


def replay_batch(job):
    """Replay and store each game on its own. A refused game does not stop the others."""
    build, refused = replay.identities(job['version']), []
    for index, (item, identity) in enumerate(zip(job['items'], job['identities'], strict=True)):
        try:
            snapshot = replay.load(item['recording'], item['sha256'])
            result = replay.extract(snapshot, family=item['family'], salt=identity['salt'], engine=build,
                                    fixture=identity['fixture'])
        except Refused as exc:
            refused.append([index, exc.reason, exc.status])
            continue
        archive.write(Path(job['folder'])/f'{digest(identity)}.json.gz', dict(identity=identity, result=result))
        del snapshot, result
    return dict(build=build, refused=refused, peak=_peak())


# --- parent ---

def measure(engine, items, cache, *, salt, fixture, batch=BATCH, timeout=7200, max_cache_bytes=None, progress=None):
    """Replay every game without cached rows. Returns the refusals by position and the work done.

    A stop at any moment, by a kill, a timeout or the size limit, keeps all games finished before it.
    """
    need(type(batch) is int and batch > 0 and (max_cache_bytes is None or max_cache_bytes > 0), 'invalid_batch')
    engine = Path(engine).absolute()
    need(not replay.bridge._under(cache.root, engine), 'cache_inside_engine')
    identities = [cache.identity(i, salt=salt, fixture=fixture) for i in items]
    todo = [i for i, identity in enumerate(identities) if not cache.path(identity).exists()]
    refused, peak = [], None
    for first in range(0, len(todo), batch):
        need(max_cache_bytes is None or cache.bytes() < max_cache_bytes, 'cache_limit_reached', 'BLOCKED')
        part = todo[first:first+batch]
        done = replay.isolated(engine, dict(
            task='measure', folder=str(cache.root/'games'), items=[items[i] for i in part],
            identities=[identities[i] for i in part]), timeout=timeout, version=cache.version)
        for index, reason, status in done['refused']:
            cache.refuse(identities[part[index]], reason, status)
            refused.append((part[index], reason, status))
        peak = max(filter(None, (peak, done['peak'])), default=None)
        if progress is not None:
            progress(dict(stage='replay', done=first+len(part), of=len(todo), reused=len(items)-len(todo),
                          refused=len(refused)))
    if not todo:
        replay.checkout(engine, cache.version)  # nothing was replayed, the checkout must still be the pinned one
    return refused, dict(games=len(items), replayed=len(todo)-len(refused), reused=len(items)-len(todo),
                         batch=batch, worker_peak_bytes=peak)


def merge(items, cache, folder, *, salt, fixture):
    """Write the ordinary package from cached games. Same result as replay._export."""
    results, contexts = [], []
    for item in items:
        identity = cache.identity(item, salt=salt, fixture=fixture)
        head = cache.head(identity)
        need(head is not None, 'game_not_replayed', 'BLOCKED')
        contexts += head.pop('contexts')
        results.append(dict(head, frames=Frames(cache, identity, head['frames'])))
    builds = {r['match']['engine'] for r in results}
    need(len(builds) == 1, 'games_from_different_builds', 'MISMATCH')
    summary = package.write(folder, results, purpose='fixture' if fixture else 'data', salt=salt,
                            **replay.described(contexts, builds.pop(), cache.version))
    return dict(summary=summary, events=dict(Counter(e['event'] for r in results for e in r['events'])))


def budget(work, cache, folder):
    """What the run used, so that a larger one can be planned."""
    sizes = [p.stat().st_size for p in (cache.root/'games').glob('*.json.gz')]
    return dict(work, cache_bytes=sum(sizes), largest_game_bytes=max(sizes, default=0),
                package_bytes=sum(p.stat().st_size for p in Path(folder).iterdir()),
                free_bytes=shutil.disk_usage(cache.root).free)


def export(engine, body, folder, cache, *, timeout, **options):
    """The cached counterpart of the one-piece worker, called by replay.export with a checked request."""
    common = dict(salt=body['salt'], fixture=body['fixture'])
    refused, work = measure(engine, body['items'], cache, timeout=timeout, **common, **options)
    if refused:
        index, reason, status = min(refused)
        raise Refused(f'item_{index}/{reason}', status)
    result = merge(body['items'], cache, folder, **common)
    return dict(result, budget=budget(work, cache, folder))
