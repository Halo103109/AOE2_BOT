"""Canonical identities shared by runner, model, datasets and league."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path


def encode(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode('utf8')


def digest(value) -> str:
    return sha256(encode(value)).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sealed(body):
    return {'body': body, 'sha256': digest(body)}


def unseal(record, expected=None):
    require(isinstance(record, dict) and set(record) == {'body', 'sha256'}
            and digest(record['body']) == record['sha256']
            and (expected is None or record['sha256'] == expected), 'artifact digest mismatch')
    return record['body']


def save(path, body):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    record = sealed(body)
    with path.open('xb') as f:
        f.write(encode(record) + b'\n')
    return record['sha256']


def load(path, expected=None):
    return unseal(json.loads(Path(path).read_bytes()), expected)


def fingerprint(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def outcome(status, winners, seat):
    if status == 'win' and winners:
        return 'win' if seat in winners else 'loss'
    if status in ('draw', 'timeout') and not winners:
        return 'draw' if status == 'draw' else 'unresolved'
    raise ValueError('not a valid match outcome')


OUTCOMES = ('win', 'draw', 'loss', 'unresolved')
