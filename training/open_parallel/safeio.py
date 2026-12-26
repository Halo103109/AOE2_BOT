"""Descriptor-relative reads for Linux. Validate names before opening, identity before consuming bytes."""
from contextlib import contextmanager
from hashlib import file_digest
import os
from pathlib import Path
import stat


FLAGS = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC


def stamp(st):
    return (stat.S_ISDIR(st.st_mode), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@contextmanager
def directory(path):
    path = Path(path).absolute()
    if '..' in path.parts:
        raise ValueError(f'unsafe history directory {path}')
    fd = os.open('/', FLAGS | os.O_DIRECTORY)
    try:
        for name in path.parts[1:]:
            child = os.open(name, FLAGS | os.O_DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def info(path):
    path = Path(path)
    with directory(path.parent) as fd:
        st = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
    if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
        raise ValueError(f'unsafe history path {path}')
    return st


def children(path, expected=None):
    with directory(path) as fd:
        if expected is not None and stamp(os.fstat(fd)) != expected:
            raise ValueError(f'history directory changed: {path}')
        return sorted(os.listdir(fd))


@contextmanager
def reader(path, expected=None):
    path = Path(path)
    with directory(path.parent) as parent:
        before = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f'unsafe history path {path}')
        if expected is None:
            expected = stamp(before)
        if stamp(before) != expected:
            raise ValueError(f'history file changed: {path}')
        fd = os.open(path.name, FLAGS, dir_fd=parent)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or stamp(opened) != expected or stamp(info(path)) != expected:
                raise ValueError(f'history file changed before read: {path}')
            with os.fdopen(fd, 'rb', closefd=False) as stream:
                yield stream
            if stamp(os.fstat(fd)) != expected or stamp(info(path)) != expected:
                raise ValueError(f'history file changed during read: {path}')
        finally:
            os.close(fd)


def describe(path, expected=None):
    with reader(path, expected) as stream:
        return dict(bytes=os.fstat(stream.fileno()).st_size, sha256=file_digest(stream, 'sha256').hexdigest())


def read(path, expected=None):
    with reader(path, expected) as stream:
        return stream.read()
