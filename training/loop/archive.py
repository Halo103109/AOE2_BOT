"""Content-checked experiment archive. All simulator files stay under the project data root."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .games import play
from .protocol import digest, encode, require, sealed, unseal


def read(path, expected=None):
    with gzip.open(path, 'rb') as f:
        return unseal(json.load(f), expected)


def write(path, value):
    """Publish an immutable artifact. Idempotent restart accepts only identical content.

    The final name appears only once the file is complete. An existing file is
    never replaced or removed, so a damaged one keeps failing until inspected.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = sealed(value)
    if path.exists():
        read(path, record['sha256'])
        return record['sha256']
    with NamedTemporaryFile(dir=path.parent, prefix='.partial-', delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            with gzip.GzipFile(filename='', fileobj=tmp, mode='wb', mtime=0, compresslevel=3) as f:
                f.write(encode(record))
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        # A hard link installs a complete file with create-if-absent semantics.
        # Never fall back to copying into the final name (an interruption leaves
        # half a file) or to a rename (POSIX replaces a frozen artifact).
        try:
            os.link(pending, path)
        except FileExistsError:
            # Lost a race. Reuse equal content, raise on a conflict or damage.
            read(path, record['sha256'])
        except OSError as e:
            raise OSError(e.errno, 'artifact not published, the archive needs a file system with '
                          f'hard links ({e.strerror or e})', str(path)) from e
        return record['sha256']
    finally:
        pending.unlink(missing_ok=True)


def _execute(pool, directory, job, settings):
    key = digest(dict(pool=pool.identity, job=job, options=settings))
    folder = Path(directory)/'games'/key
    receipt = folder/'summary.json.gz'
    if receipt.exists():
        s = read(receipt)
        require(s['job'] == job and s['pool'] == pool.identity and s['engine'] == pool.engine,
                'cached job mismatch')
        # Both data and evidence must still exist on a resumed worker.
        read(folder/'recording.json.gz', s['recording'])
        read(folder/'evidence.json.gz', s['evidence'])
        return s, True
    try:
        result = play(pool, job, **settings)
        s = result['summary']
        require(write(folder/'evidence.json.gz', result['evidence']) == s['evidence'], 'evidence changed')
        s.update(recording=write(folder/'recording.json.gz', result['inputs']), artifact=key)
        write(receipt, s)
        return s, False
    except Exception as e:
        # Failure does not count as a timeout or a loss. Preserve the failing job.
        error = dict(job=job, pool=pool.identity, error=type(e).__name__, reason=str(e)[:512])
        write(folder/f'failed-{digest(error)}.json.gz', error)
        raise


def _init_worker():
    # Keep one simulator worker from monopolizing all laptop or Colab CPUs.
    import sys
    if 'torch' in sys.modules:
        sys.modules['torch'].set_num_threads(1)


def _dispatch(args):
    return _execute(*args)


def collect(directory, pool, jobs, *, workers=1, progress=None, preview=False, select=None, **settings):
    """Each successful game is independently resumable. Stage order is explicit.

    select names some scheduled jobs by digest. They are played into the same archive, but
    results are published only by a call for the whole schedule.
    """
    jobs = list(jobs)
    require(type(workers) is int and workers > 0 and jobs and
            len({digest(j) for j in jobs}) == len(jobs), 'invalid worker or job count')
    require(workers == 1 or not pool.hosts, 'external in-memory host needs its original process')
    root = Path(directory)
    write(root/'schedule.json.gz', dict(jobs=jobs, pool=pool.identity, entries=pool.entries,
                                        engine=pool.engine, settings=settings))
    if preview:
        require(all(j['stage'] == 'reference' and j['split'] == 'train' for j in jobs),
                'only training demonstrations may be previewed')
        jobs = [j for j in jobs if j['family'] == jobs[0]['family']]
    if select is not None:
        wanted = set(select)
        require(not preview and wanted and wanted <= {digest(j) for j in jobs}, 'selection outside the schedule')
        jobs = [j for j in jobs if digest(j) in wanted]
    results = []
    # Finish common opponents before mutual matches and challenges.
    from itertools import groupby
    for stage, group in groupby(jobs, key=lambda j: j['stage']):
        args = [(pool, root, job, settings) for job in group]

        def gather(stream):
            for summary, cached in stream:
                results.append(summary)
                if progress is not None:
                    progress(dict(stage=stage, done=len(results), scheduled=len(jobs),
                                  cached=cached, outcome=summary['subject']['target'],
                                  match=summary['match']))
        if workers == 1:
            gather(map(_dispatch, args))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
                gather(ex.map(_dispatch, args))
    if not preview and select is None:
        write(root/'results.json.gz', results)
    return results


def records(directory, summaries):
    for summary in summaries:
        folder = Path(directory)/'games'/summary['artifact']
        yield dict(summary=summary, inputs=read(folder/'recording.json.gz', summary['recording']))


def restore_at(directory, pool, summary, *, branch=None):
    """Recover a parent at a sampled intervention or the full game from its tape."""
    from .games import setup
    from .runner import Runner
    d = Path(directory)
    spec = read(d/'schedule.json.gz')
    require(spec['pool'] == pool.identity and summary['job'] in spec['jobs'], 'pool or game mismatch')
    p = spec['settings']
    run, bindings = setup(pool, summary['job'], sample='ppo' in p.get('tasks', ()),
                          period=p.get('period', 15), stream=p.get('stream', 0),
                          rules=p.get('rules'), book=p.get('book'), source=p.get('source', 'sim'))
    document = read(d/'games'/summary['artifact']/'evidence.json.gz', summary['evidence'])
    snapshot = document['snapshot']
    body = unseal(snapshot)
    require(digest([document['execution'], document['jobs']]) == body['execution']
            and body['session'] == summary['hash'] and run.match == summary['match'], 'evidence mismatch')
    if branch is None:
        result = Runner.restore(snapshot, bindings, engine=pool.engine)
        require(digest(result.decisions) == digest(document['decisions']), 'decision mismatch')
        return result
    probe = next((row for row in document['probes'] if row.get('start') == branch), None)
    require(probe is not None, 'no such branch')
    for frame in body['tape'][:probe['tape_frames']]:
        require(not frame['forced'], 'non-natural source')
        run.step(ticks=frame['ticks'])
        require(run.tape[-1] == frame, 'divergent replay')
    require(run.snapshot()['sha256'] == branch, 'branch snapshot mismatch')
    return run
