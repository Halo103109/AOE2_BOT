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


# Why the engine stopped a game. sim.endgame names the cause, also when it does not print it.
# Only these causes are real results. A game that ran out of time was decided by the clock,
# even if the match rules then let points name a winner or call it a draw.
NATURAL = frozenset(('conquest', 'last_standing', 'resign', 'wonder', 'objective', 'wonder+objective'))


def outcome(status, winners, seat):
    """The result as the engine displays it. A training label also needs its cause, see label."""
    if status == 'win' and winners:
        return 'win' if seat in winners else 'loss'
    if status in ('draw', 'timeout') and not winners:
        return 'draw' if status == 'draw' else 'unresolved'
    raise ValueError('not a valid match outcome')


def label(status, winners, seat, ending):
    """The only source of training and qualification results.

    A win, draw or loss needs a recorded natural cause. The clock leaves a game unresolved,
    whatever the engine displays, and so does a cause this code does not know. A record
    without a cause cannot prove its result and is refused. Its original code can replay it.
    """
    shown = outcome(status, winners, seat)
    require(ending is None or isinstance(ending, str) and ending, 'invalid terminal cause')
    if status == 'timeout':
        require(ending in (None, 'timeout'), 'terminal cause contradicts the result')
        return shown
    require(ending is not None, 'no terminal cause recorded, the result is not proven natural')
    # The engine gives 'time' only to a draw and 'timeout' only to an undecided game.
    require(ending != 'timeout' and (ending != 'time' or status == 'draw'),
            'terminal cause contradicts the result')
    return shown if ending in NATURAL else 'unresolved'


def recorded(summary, seat):
    """The label that a game summary can prove for one seat."""
    return label(summary['status'], summary['winners'], seat, summary.get('ending'))


OUTCOMES = ('win', 'draw', 'loss', 'unresolved')
