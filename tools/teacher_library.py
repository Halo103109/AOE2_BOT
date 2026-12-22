"""Authenticate the private project teacher library. No execution, installation or network."""
from __future__ import annotations
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

from tools.project_data import PROJECT, _plain

LIBRARY = PROJECT / 'data' / 'teachers'
CATALOG = PROJECT / 'experiments' / 'teachers' / 'local-library.json'
EMPTY = sha256(b'').hexdigest()
LIMIT = 8 * 1024 * 1024


def _file(root, name, digest):
    p = root / name
    if not name or name in ('.', '..') or Path(name).name != name or ':' in name:
        raise ValueError('invalid teacher filename')
    _plain(p)
    if p.stat().st_size > LIMIT:
        raise ValueError('unexpected teacher file size')
    blob = p.read_bytes()
    if sha256(blob).hexdigest() != digest:
        raise ValueError(f'teacher file changed: {name}')
    return blob


def read_entry(base, entry):
    root = base
    _plain(root, True)
    for item in entry['folder']:
        if not item or Path(item).name != item or item in ('.', '..') or ':' in item:
            raise ValueError('invalid teacher folder')
        root = root / item
        _plain(root, True)
    name = entry['stem']
    pair = {name + '.ai': _file(root, name + '.ai', EMPTY),
            name + '.per': _file(root, name + '.per', entry['per_sha256'])}
    if 'zip_sha256' in entry:
        raw = _file(root, name + '.zip', entry['zip_sha256'])
        with zipfile.ZipFile(BytesIO(raw)) as z:
            if sorted(z.namelist()) != sorted(pair):
                raise ValueError('unexpected teacher archive members')
            for key, data in pair.items():
                if z.getinfo(key).file_size != len(data) or z.read(key) != data:
                    raise ValueError('archive does not match the local pair')
    return pair[name + '.per']


def read():
    catalog = json.loads(CATALOG.read_bytes())
    if catalog['schema'] != 'ab.local.teachers.v1':
        raise ValueError('unknown teacher library')
    return {name: read_entry(LIBRARY, item) for name, item in catalog['entries'].items()}


if __name__ == '__main__':
    from tools.native_per_scan import inspect_per
    for label, raw in read().items():
        print(label, len(raw), sha256(raw).hexdigest(), inspect_per(raw)['rules'], 'rules')
