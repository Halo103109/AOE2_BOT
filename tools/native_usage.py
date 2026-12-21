"""Pure parser for TMB Alpha Strategy Builder compiler capacity usage logs."""
import re

_LIMITS: dict[str, int] = {
    'rules': 10000,
    'timers': 50,
    'sn': 302,
    'STANDARD_MEMORY': 15849,
    'FUNCTION_A_MEMORY': 38,
    'FUNCTION_B_MEMORY': 47,
    'FUNCTION_C_MEMORY': 45,
    'FUNCTION_D_MEMORY': 20,
}
_SIMPLE: dict[str, str] = {'Rule': 'rules', 'Timer': 'timers', 'SN': 'sn'}
_GOAL_BANKS: frozenset[str] = frozenset(k for k in _LIMITS if k not in _SIMPLE.values())

_LINES = re.compile(r'\r\r\n|\r\n|\r|\n')
_USAGE = re.compile(
    r'^(?:(?P<kind>Rule|Timer|SN) Usage|Goal Usage \((?P<bank>[A-Za-z0-9_]+)\)):'
    r'[ \t]+(?P<used>-?[0-9]+)/(?P<cap>-?[0-9]+)[ \t]+\((?P<pct>-?[0-9]+(?:\.[0-9]+)?)%\)$'
)
_KNOWN_USAGE = re.compile(r'\b(?:rule|timer|sn|goal)\s+usage\b', re.IGNORECASE)
_ANY_CAPACITY = re.compile(r'\busage\b.*-?[0-9]+\s*/\s*-?[0-9]+', re.IGNORECASE)
_ZERO_ERROR = re.compile(
    r'(?<![A-Za-z0-9_])(?:'
    r'(?:0|no|without)\s+errors?(?:\(s\))?(?![A-Za-z0-9_])'
    r'|0\s+failed(?![A-Za-z0-9_])'
    r'|(?:errors|error\(s\))\s*[:=]\s*0(?![A-Za-z0-9_])'
    r'|failed\s*[:=]\s*0(?=$|[,;.!)\]|])'
    r'|error-free(?![A-Za-z0-9_])'
    r')',
    re.IGNORECASE,
)
_ERROR = re.compile(r'(?<![A-Za-z0-9_])(?:errors?(?:\(s\))?|failed)(?![A-Za-z0-9_])', re.IGNORECASE)


def usage(log: str) -> dict[str, list[int]]:
    """Parse and validate the 8 fixed Alpha compiler usage entries from log text."""
    if not isinstance(log, str):
        raise TypeError('log must be a str')

    found: dict[str, list[int]] = {}
    for raw in _LINES.split(log.removeprefix('\ufeff')):
        line = raw.strip(' \t')
        if not line:
            continue
        if _ERROR.search(_ZERO_ERROR.sub(' ', line)):
            raise ValueError(f'compiler log contains error/failed marker: {line!r}')
        match = _USAGE.match(line)
        if match is None:
            if _KNOWN_USAGE.search(line) or _ANY_CAPACITY.search(line):
                raise ValueError(f'malformed or unknown usage line: {line!r}')
            continue

        if match['kind'] is not None:
            key = _SIMPLE[match['kind']]
        else:
            key = match['bank']
            if key not in _GOAL_BANKS:
                raise ValueError(f'unknown capacity bank: {key!r}')

        if (
            match['used'].startswith('-')
            or match['cap'].startswith('-')
            or match['pct'].startswith('-')
        ):
            raise ValueError(f'negative usage value in line: {line!r}')

        used, cap = int(match['used']), int(match['cap'])
        expected = _LIMITS[key]
        if cap != expected:
            raise ValueError(f'unknown capacity for {key}: {cap} (expected {expected})')
        if used > cap:
            raise ValueError(f'usage exceeds capacity for {key}: {used}/{cap}')
        if key in found:
            raise ValueError(f'duplicate usage entry: {key}')
        found[key] = [used, cap]

    missing = [key for key in _LIMITS if key not in found]
    if missing:
        raise ValueError(f'missing usage entries: {", ".join(missing)}')
    return {key: found[key] for key in _LIMITS}
