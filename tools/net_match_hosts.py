"""Identity and host-isolation checks for static game packages vs simulator proxies.

Checks only internal identity-declaration consistency; local source and archive
verification is performed separately by the host controller.
"""

from __future__ import annotations

from copy import deepcopy

HOSTS = frozenset({'game', 'simulation'})
GAME_KINDS = frozenset({'official', 'immortal', 'builder', 'bot'})
SIM_KINDS = frozenset({'proxy'})
ALL_KINDS = GAME_KINDS | SIM_KINDS
REQUIRED_KEYS = ('id', 'kind', 'sha256', 'verified', 'version')
OFFICIAL_ID = 'official-extreme'
IMMORTAL_ID = 'immortal'
RESERVED_GAME_IDS = frozenset({OFFICIAL_ID, IMMORTAL_ID})
SIM_PREFIX = 'sim-'
SIM_FORBIDDEN_TOKENS = ('immortal', 'official', 'extreme')
HEX_LOWER = frozenset('0123456789abcdef')


def _non_empty_str(value: object, field: str) -> str:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f'{field} must be a non-empty string without outer whitespace')
    return value


def _check_sha256(value: object) -> str:
    if type(value) is not str or len(value) != 64 or not HEX_LOWER.issuperset(value):
        raise ValueError('sha256 must be 64 lowercase hex characters')
    return value


def _check_identity(eid: str, kind: str, host: str) -> None:
    low = eid.lower()
    if host == 'game':
        if kind not in GAME_KINDS:
            raise ValueError(f'kind {kind!r} is not allowed on game host')
        if kind == 'official':
            if eid != OFFICIAL_ID:
                raise ValueError(f'official entry must use id {OFFICIAL_ID!r}')
        elif kind == 'immortal':
            if eid != IMMORTAL_ID:
                raise ValueError(f'immortal entry must use id {IMMORTAL_ID!r}')
        else:
            if low in RESERVED_GAME_IDS:
                raise ValueError(f'{kind} cannot impersonate reserved id {eid!r}')
            if low.startswith(SIM_PREFIX):
                raise ValueError(f'{kind} on game host cannot use {SIM_PREFIX!r} prefix')
    else:
        if kind not in SIM_KINDS:
            raise ValueError(f'kind {kind!r} is not allowed on simulation host')
        if not eid.startswith(SIM_PREFIX):
            raise ValueError(f'proxy id must start with {SIM_PREFIX!r}')
        suffix = eid[len(SIM_PREFIX):]
        if not suffix or suffix != suffix.strip():
            raise ValueError('proxy id must have a non-empty suffix after sim-')
        low_suffix = suffix.lower()
        if any(token in low_suffix for token in SIM_FORBIDDEN_TOKENS):
            raise ValueError(f'proxy id cannot disguise native identity: {eid!r}')


def validate(entries: list[dict], *, host: str) -> dict[str, dict]:
    """Validate participant registry entries for a single host and return copies."""
    if type(host) is not str or host not in HOSTS:
        raise ValueError(f'host must be one of {sorted(HOSTS)!r}')
    if not isinstance(entries, list):
        raise ValueError('entries must be a list of dicts')

    result: dict[str, dict] = {}
    seen: set[str] = set()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f'entries[{idx}] must be a dict')
        for key in REQUIRED_KEYS:
            if key not in entry:
                raise ValueError(f'entries[{idx}] missing required key {key!r}')

        eid = _non_empty_str(entry['id'], 'id')
        kind = entry['kind']
        if type(kind) is not str or kind not in ALL_KINDS:
            raise ValueError(f'invalid kind: {kind!r}')
        _check_sha256(entry['sha256'])
        verified = entry['verified']
        if type(verified) is not bool:
            raise ValueError('verified must be a bool')
        if not verified:
            raise ValueError(f'entry {eid!r} is not verified')
        _non_empty_str(entry['version'], 'version')

        _check_identity(eid, kind, host)

        key_low = eid.lower()
        if key_low in seen:
            raise ValueError(f'duplicate entry id: {eid!r}')
        seen.add(key_low)
        result[eid] = deepcopy(dict(entry))

    return result
