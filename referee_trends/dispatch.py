"""Linux host for the bounded G measurement command. All writes stay in a private cache."""
from __future__ import annotations

from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import time

from training.loop import archive
from training.loop.protocol import digest, encode, fingerprint, require, unseal
from training.referee_data import batches, package, replay, schema

from .measure import ERRORS, SCHEMA, capacity, request

PROJECT = Path(__file__).resolve().parents[1]
EXPORT = PROJECT/'tools/referee_export.py'
# A worker may not start until its process group has a durable record. On EOF it exits.
START = ('import os,sys; '
         'sys.stdin.buffer.read(1)==b"1" and os.execv(sys.executable, [sys.executable,*sys.argv[1:]])')


def _present(path):
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        return False


def _folder(path):
    path.mkdir(mode=0o700, exist_ok=True)
    st = path.lstat()
    require(stat.S_ISDIR(st.st_mode) and path.resolve() == path, 'unsafe measurement directory')
    require(st.st_uid == os.geteuid() and not st.st_mode & 0o022, 'use a private cache directory')
    return path


def _load(path):
    from training.open_parallel import safeio
    st = safeio.info(path)
    require(st.st_nlink == 1 and stat.S_ISREG(st.st_mode), 'linked measurement artifact')
    with safeio.reader(path, safeio.stamp(st)) as stream, gzip.GzipFile(fileobj=stream) as gz:
        return unseal(json.load(gz))


def _save(path, body):
    """Native immutable archive plus parent directory durability before releasing a worker."""
    from training.open_parallel import safeio
    require(not _present(path), 'refusing to replace measurement artifact')
    require(archive.write(path, body) == digest(body), 'measurement publication failed')
    with safeio.directory(path.parent) as fd:
        os.fsync(fd)


def _running(pid):
    require(type(pid) is int and pid > 1, 'bad worker process group')
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _verify(output, result, parent, raw):
    """Compare all rows of a verified single-match export with the staged cache, including events."""
    head = package.manifest(output, purposes=('data',), profiles=(schema.V4,))
    require(head['seal'] is None and head['split_salt'] == parent.identity['salt']
            and head['producer'] == package.producer() and len(head['matches']) == 1,
            'unexpected native package')
    summary = package.verify(output)
    require(summary == raw['summary'] and summary['splits'] == [parent.split], 'different native report')
    match, = head['matches']
    require(result['match'] == {k: v for k, v in match.items() if k not in ('frames', 'frame_weight')},
            'different native match')
    for name in package.FILES:
        content = sha256()
        for row in result[name]:
            content.update(encode(row)+b'\n')
        require(content.hexdigest() == head['files'][name]['content_sha256'], 'different native '+name)


class Host:
    def __init__(self, args, writing):
        self.args, self.writing = args, writing
        self.root = args.cache.absolute()
        self.base = self.root/'.g-open-v1'
        self.stack = ExitStack()
        self.minimum = {}

    def __enter__(self):
        require(sys.platform == 'linux', 'measure needs Linux and the continuity reader')
        import fcntl
        from training.open_parallel import safeio
        home = self.args.study.absolute()
        data = home.parent
        if data.parts[-2:] == ('training', 'rl-loop'):
            data = data.parent.parent
        roots = [PROJECT, data]
        if self.writing:
            roots.append(self.args.engine.absolute())
        require(all('..' not in p.parts and p.resolve() == p for p in [self.root, home, *roots]),
                'use direct paths without links')
        require(not any(self.root.is_relative_to(p) or p.is_relative_to(self.root) for p in roots),
                'cache overlaps data, engine or checkout')
        if not self.writing and not _present(self.root):
            return self
        with ExitStack() as opened:
            if self.writing:
                _folder(self.root)
            self.lock = opened.enter_context(safeio.directory(self.root))
            mode = fcntl.LOCK_EX if self.writing else fcntl.LOCK_SH
            fcntl.flock(self.lock, mode | fcntl.LOCK_NB)
            self.stack = opened.pop_all()
        return self

    def __exit__(self, *_):
        self.stack.close()

    def slots(self, active):
        from training.open_parallel import guard
        statv = os.statvfs(self.root)
        cpu, available = guard.cpu_slots(), guard.memory()
        free, inodes = statv.f_frsize*statv.f_bavail, statv.f_favail if statv.f_files else None
        for key, value in dict(cpu_slots=cpu, memory_bytes=available, disk_bytes=free, inodes=inodes).items():
            if value is not None:
                self.minimum[key] = min(value, self.minimum.get(key, value))
        # Admission budgets are for a *new* process. Do not charge a running one its RSS twice.
        if active:
            require(available >= guard.GIB and cpu >= 1 and free >= 5*guard.GIB
                    and (inodes is None or inodes >= 1024), 'live resource reserve breached')
            if available < 3*guard.GIB or free < 5.5*guard.GIB or (inodes is not None and inodes < 1056):
                return len(active)
        return capacity(self.args.workers, cpu, available, free, inodes)

    def bind(self, view):
        """A retry cannot move the benchmark target or forget a previously successful publication."""
        self.view = view
        if view.missing:
            self.slots([])
        _folder(self.root/'games')
        _folder(self.base)
        path = self.base/'scope.json.gz'
        if not _present(path):
            require(all(p.name.startswith('.partial-') for p in self.base.iterdir()), 'missing measurement scope')
            _save(path, dict(schema=SCHEMA, binding=view.binding, initial=view.hits, missing=list(view.missing)))
        first = _load(path)
        initial = first['initial']
        missing = [k for k in view.all if k not in initial]
        require(first == dict(schema=SCHEMA, binding=view.binding, initial=initial, missing=missing)
                and set(initial) <= set(view.all), 'another measurement scope')
        self.proven = dict(initial)
        self.benchmark = missing[0] if missing else None
        for key in missing:
            node = self.base/key
            if _present(node):
                _folder(node)
                self.recover(node, key)
                receipt = node/'published.json.gz'
                if _present(receipt):
                    row = _load(receipt)
                    require(row['key'] == key and row['scope'] == view.binding and fingerprint(row['content']),
                            'different measurement receipt')
                    self.proven[key] = row['content']
        self.confirm(view)
        # A completed cache can survive a crash between publishing it and writing the receipt.
        for key, content in view.hits.items():
            if key not in self.proven:
                self.record(_folder(self.base/key), key, content)
        if self.args.benchmark:
            return [view.missing[self.benchmark]] if self.benchmark in view.missing else []
        return list(view.missing.values())

    def recover(self, node, key):
        for attempt in node.glob('attempt-*'):
            _folder(attempt)
            start, end = attempt/'start.json.gz', attempt/'end.json.gz'
            if _present(start) and (not _present(end) or _load(end)['status'] == 'BLOCKED'):
                row = _load(start)
                require(row['key'] == key and row['scope'] == self.view.binding, 'different worker receipt')
                require(not _running(row['pid']), 'measurement worker still active')
                if not _present(end):
                    _save(end, dict(row, status='INTERRUPTED', seconds=None, error='coordinator lost before receipt'))

    def record(self, node, key, content):
        _save(node/'published.json.gz', dict(key=key, scope=self.view.binding, content=content))
        self.proven[key] = content

    def confirm(self, view):
        require(all(view.hits.get(k) == v for k, v in self.proven.items()), 'verified cache disappeared or changed')

    def start(self, parent):
        from training.open_parallel import guard
        require(parent is self.view.missing.get(parent.key) and parent.key not in self.proven,
                'parent outside reviewed missing set')
        require(not _present(self.view.cache.path(parent.identity)), 'cache appeared since review')
        require(self.view.cache.sources == batches.sources('v4'), 'exporter changed')
        node = _folder(self.base/parent.key)
        staging = _folder(node/'staging')
        _folder(staging/'games')
        _folder(_folder(staging/'refused')/parent.key)
        candidate = staging/'games'/(parent.key+'.json.gz')
        # A native cache can be complete even when the outer package/receipt was interrupted.
        prior = None
        if _present(candidate):
            body = _load(candidate)
            parent.validate(body)
            prior = digest(body)
        attempt = Path(tempfile.mkdtemp(dir=node, prefix='attempt-'))
        with ExitStack() as pending:
            scratch = Path(pending.enter_context(tempfile.TemporaryDirectory(dir=attempt, prefix='work-')))
            raw = request(self.view.salt, [parent.item('snapshot.json.gz')])
            snapshot = parent.snapshot()
            require(archive.write(scratch/'snapshot.json.gz', snapshot) == parent.record['snapshot'],
                    'snapshot transport changed')
            del snapshot
            with (scratch/'request.json').open('xb') as stream:
                stream.write(encode(raw)+b'\n')
            cmd = [sys.executable, '-I', '-S', '-B', '-c', START, '-I', '-S', '-B', str(EXPORT), 'export',
                   '--request', str(scratch/'request.json'), '--engine', str(self.args.engine.absolute()),
                   '--output', str(scratch/'package'), '--cache', str(staging), '--batch', '1',
                   '--timeout', str(self.args.timeout)]
            parent.part.inputs.check()
            env = dict(os.environ, **{k: '1' for k in guard.THREADS}, CUDA_VISIBLE_DEVICES='')
            start = time.monotonic()
            with (attempt/'native.json').open('xb') as out, (attempt/'stderr.log').open('xb') as err:
                process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out, stderr=err, cwd=scratch,
                                           env=env, pass_fds=(self.lock,), start_new_session=True)
            info = dict(parent.describe(), scope=self.view.binding, pid=process.pid, request=digest(raw),
                        started=time.time(), staged_cache=prior is not None)
            try:
                _save(attempt/'start.json.gz', info)
                with process.stdin:
                    process.stdin.write(b'1')
            except BaseException:
                try:
                    process.stdin.close()
                finally:
                    _kill(process)
                raise
            return Task(self, parent, process, attempt, scratch, candidate, prior, info, start, pending.pop_all())


def _kill(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


class Task:
    def __init__(self, host, parent, process, attempt, scratch, candidate, prior, info, start, cleanup):
        self.host, self.parent, self.process = host, parent, process
        self.attempt, self.scratch, self.candidate = attempt, scratch, candidate
        self.prior, self.info, self.start, self.cleanup = prior, info, start, cleanup
        self.error = None

    def finished(self):
        if self.process.poll() is not None:
            return True
        if time.monotonic()-self.start > self.host.args.timeout:
            self.error = 'parent measurement timed out'
            _kill(self.process)
            return True
        return False

    def stop(self):
        self.error = 'coordinator stopped'
        _kill(self.process)
        return self.finish()

    def verify(self, row):
        from training.open_parallel import safeio
        if self.error:
            raise ValueError(self.error)
        data = safeio.read(self.attempt/'native.json')
        require(data, 'no native report, see stderr.log')
        raw = json.loads(data)
        require(isinstance(raw, dict), 'invalid native report')
        require(not self.process.returncode and raw['status'] == 'EXPORTED' and raw['schema'] == replay.REPORT,
                str(raw.get('reason', 'native export failed'))[:300])
        budget = raw['budget']
        require((budget['games'], budget['replayed'], budget['reused']) ==
                (1, int(self.prior is None), int(self.prior is not None)), 'unexpected replay count')
        row.update(replayed=budget['replayed'], budget=budget)
        body = _load(self.candidate)
        content = digest(body)
        require(self.prior is None or self.prior == content, 'staged cache changed')
        _verify(self.scratch/'package', body['result'], self.parent, raw)
        view = self.host.view
        self.parent.part.inputs.check()
        view.accept(self.parent, body)
        # No foreign or half-verified cache ever enters the cache seen by prepare/fit.
        target = view.cache.path(self.parent.identity)
        _folder(target.parent)
        _save(target, body)
        require(digest(_load(target)) == content, 'cache readback mismatch')
        self.host.record(self.attempt.parent, self.parent.key, content)
        self.candidate.unlink()
        return dict(status='VERIFIED', content=content, frames=raw['summary']['frames'],
                    verified_ticks=self.parent.game.end, verified_steps=len(self.parent.game.starts))

    def finish(self):
        row = dict(self.info, exit_code=self.process.returncode, status='BLOCKED')
        with self.cleanup:
            try:
                row.update(self.verify(row))
            except ERRORS as exc:
                row['error'] = str(exc)[:300]
            row['seconds'] = round(time.monotonic()-self.start, 6)
            _save(self.attempt/'end.json.gz', row)
        print(json.dumps(row, sort_keys=True), file=sys.stderr, flush=True)
        return row
