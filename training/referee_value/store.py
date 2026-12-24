"""Immutable local artifacts. An existing file is never replaced."""
from __future__ import annotations

import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from training.loop.protocol import encode, sealed, unseal


def read(path, expected=None):
    with gzip.open(path, 'rb') as f:
        return unseal(json.load(f), expected)


def write(path, value):
    """Publish once. The same content may be written again, other content is refused."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = sealed(value)
    if not path.exists():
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
            os.link(pending, path)
        except FileExistsError:
            pass
        finally:
            pending.unlink(missing_ok=True)
    read(path, record['sha256'])
    return record['sha256']


def file_sha256(path):
    h = sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def code_id():
    """Identity of this module's own sources, bound into every plan and artifact."""
    h = sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        h.update(path.name.encode()+b'\0'+path.read_bytes()+b'\0')
    return h.hexdigest()
