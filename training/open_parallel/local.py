"""Authentication for the authority's own audit and replay notes. Never part of a pack.

The coordinator account, its private home and the installed code are trusted. Neither
the archive nor the desk (including its journal) is a key store. A missing key means
no hits. Workers and reports never create a key or write a note.
"""
from __future__ import annotations

from hashlib import sha256
import hmac
import os
from pathlib import Path
import stat
import tempfile

from . import guard


def read(path, limit, *, private=False):
    """Bound the read before decoding anything. Do not follow links or wait on FIFOs."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as f:
        st = os.fstat(f.fileno())
        if (not stat.S_ISREG(st.st_mode) or st.st_size > limit
                or private and (st.st_uid != os.geteuid() or st.st_mode & 0o077 or st.st_nlink != 1)):
            raise ValueError('unsafe local note')
        raw = f.read(limit+1)
        if len(raw) != st.st_size:
            raise ValueError('local note changed')
        return raw


def _space(coord, path, size):
    # These optional writes precede the import bill. Neither may spend its reserve.
    from .coordinator import INODE_RESERVE
    cost = size + 4*guard.block(path)
    st = os.statvfs(path)
    if (coord.signals or coord.space is not None or not coord.desk.held or coord.desk.held.closed
            or coord._shortage(extra_disk=cost, extra_inodes=2)
            or st.f_bavail*st.f_frsize < coord.limits.disk+cost
            or st.f_files and st.f_favail < INODE_RESERVE+2):
        raise OSError('no room for optional audit')


def publish(coord, path, raw, *, create=False):
    """A killed writer can leave only an ignored, private temporary sibling."""
    _space(coord, path.parent, len(raw))
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.audit-', delete=False) as f:
        try:
            _space(coord, path.parent, len(raw))
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            if create:
                os.link(f.name, path)  # never replace another coordinator's key
            else:
                os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def key(coord=None):
    home = Path.home()
    path = home/'.aoe2-open-parallel-v1.key'
    try:
        st = home.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o022:
            return None
        if coord is not None and not os.path.lexists(path):
            try:
                publish(coord, path, os.urandom(32), create=True)
            except FileExistsError:
                pass
        raw = read(path, 32, private=True)
        return raw if len(raw) == 32 else None
    except (OSError, ValueError):
        return None


def tag(secret, purpose, raw):
    return hmac.digest(secret, purpose+b'\0'+raw, 'sha256').hex()


def prefix(path, length=None):
    """Bind a journal through a complete byte offset, allowing later appends."""
    digest = sha256()
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as f:
        st = os.fstat(f.fileno())
        if length is None:
            length = st.st_size
        if not stat.S_ISREG(st.st_mode) or not 0 <= length <= st.st_size:
            raise ValueError('short or invalid journal')
        left = length
        while left:
            chunk = f.read(min(1 << 20, left))
            if not chunk:
                raise ValueError('short journal')
            digest.update(chunk)
            left -= len(chunk)
        if not os.path.samestat(st, path.lstat()):
            raise ValueError('replaced journal')
    return dict(device=st.st_dev, inode=st.st_ino, bytes=length, sha256=digest.hexdigest())
