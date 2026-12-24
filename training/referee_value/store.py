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


def code_id():
    """Identity of the reader, model and data contract sources, bound into every plan and artifact."""
    h, training = sha256(), Path(__file__).resolve().parents[1]
    for folder in ('referee_data', 'referee_value'):
        for path in sorted((training/folder).glob('*.py')):
            h.update(f'{folder}/{path.name}'.encode()+b'\0'+path.read_bytes().replace(b'\r\n', b'\n')+b'\0')
    return h.hexdigest()
