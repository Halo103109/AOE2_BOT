"""One private Linux store. Immutable inputs and reports, one replaceable unfinished fit per head."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import gzip
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import time

from training.loop.protocol import digest, encode, require, sealed, unseal
from training.open_parallel import guard, safeio
from training.open_parallel.coordinator import INODE_RESERVE, Limits

FORMAT = dict(schema='ab.rolling.store.v1', formal_admission=False)
PROJECT = Path(__file__).resolve().parents[1]


class Store:
    def __init__(self, root, *, limits=None):
        self.root = Path(root).absolute()
        self.limits = limits or Limits(workers=1)
        self.deadline = time.monotonic()+60*self.limits.job_minutes
        self.locked = False
        self.next_check = 0.

    def poll(self):
        """Check during long recording streams without reading /proc for every file."""
        if time.monotonic() >= self.next_check:
            self.room()

    def room(self, size=0, *, start=False):
        require(self.locked, 'store lock required')
        st = os.statvfs(self.root)
        if guard.cpu_slots() < 1:
            raise guard.Paused('low-cpu')
        if guard.memory() < self.limits.reserve + (self.limits.worker if start else 0):
            raise guard.Paused('low-memory')
        if st.f_bavail*st.f_frsize < self.limits.disk+size+4*st.f_frsize:
            raise guard.Paused('low-disk')
        if st.f_files and st.f_favail < INODE_RESERVE+2:
            raise guard.Paused('low-inodes')
        if time.monotonic() >= self.deadline:
            raise guard.Paused('timeout')
        self.next_check = time.monotonic()+1.

    @contextmanager
    def open(self, *, source=None):
        """Only snapshot may initialize an empty, dedicated directory. Never lock the collector."""
        require('..' not in self.root.parts and not self.root.is_relative_to(PROJECT),
                'use a private store outside the checkout')
        require(not {'rl-loop', 'rl-loop-parallel'}.intersection(self.root.parts), 'store in study tree')
        if source is not None:
            home = Path(source).absolute()
            base = home.parent
            if base.parts[-2:] == ('training', 'rl-loop'):
                base = base.parent.parent
            require('..' not in home.parts and not self.root.is_relative_to(base)
                    and not base.is_relative_to(self.root), 'store overlaps data root')
        with safeio.directory(self.root) as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise guard.Paused('store-busy') from exc
            self.locked = True
            try:
                self.room(start=True)
                if source is not None and all(n.startswith('.pending-') for n in os.listdir(fd)):
                    self.save(self.root/'store.gz', FORMAT)
                require(self.load(self.root/'store.gz') == FORMAT, 'not a rolling store')
                yield self
            finally:
                self.locked = False

    def folder(self, *parts):
        require(self.locked, 'store lock required')
        path = self.root
        for name in parts:
            require(name not in ('', '.', '..') and '/' not in name, 'invalid store component')
            with safeio.directory(path) as fd:
                try:
                    self.poll()
                    os.mkdir(name, 0o700, dir_fd=fd)
                    os.fsync(fd)
                except FileExistsError:
                    pass
            path /= name
        with safeio.directory(path):
            return path

    @staticmethod
    def stamp(path):
        try:
            st = safeio.info(path)
        except FileNotFoundError:
            return None
        stamp = safeio.stamp(st)
        require(not stamp[0] and st.st_nlink == 1, 'linked or non-regular artifact')
        return stamp

    def load(self, path, expected=None):
        self.room()
        stamp = self.stamp(path)
        require(stamp is not None, 'missing '+path.name)
        with safeio.reader(path, stamp) as stream, gzip.GzipFile(fileobj=stream) as gz:
            return unseal(json.load(gz), expected)

    def _publish(self, path, stream, size, previous=None):
        """Publish under the directory lock, after fsync. A crash may leave an ignored temporary."""
        require(path.is_relative_to(self.root) and '..' not in path.parts, 'write outside store')
        self.room(size)
        name = '.pending-'+secrets.token_hex(16)
        with safeio.directory(path.parent) as fd:
            tmp = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd)
            try:
                with os.fdopen(tmp, 'wb') as dest:
                    shutil.copyfileobj(stream, dest, length=1 << 20)
                    require(dest.tell() == size, 'incomplete artifact')
                    dest.flush()
                    os.fsync(dest.fileno())
                require(self.stamp(path) == previous, 'artifact appeared or changed')
                os.replace(name, path.name, src_dir_fd=fd, dst_dir_fd=fd)
                os.fsync(fd)
            except BaseException:
                try:
                    os.unlink(name, dir_fd=fd)
                except FileNotFoundError:
                    pass
                raise

    def save(self, path, body, *, previous=None):
        self.room()
        if previous is None and self.stamp(path) is not None:
            self.load(path, digest(body))
            return
        payload = gzip.compress(encode(sealed(body)), compresslevel=3, mtime=0)
        self._publish(path, io.BytesIO(payload), len(payload), previous)

    def copy(self, source, stamp, relative, desc):
        path = self.folder('inputs', *relative.parent.parts)/relative.name
        if self.stamp(path) is None:
            with safeio.reader(source, stamp) as stream:
                self._publish(path, stream, desc['bytes'])
        require(safeio.describe(path) == desc, 'different bytes under an existing input name')
