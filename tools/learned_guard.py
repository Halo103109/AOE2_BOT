"""Project a frozen MLP vote onto the existing AB-Core lure-prevention flag.

Never target an object, change the DUC search, move a unit, or set a timer.
Only request the native state transition. All original vetoes still run.
"""
from hashlib import sha256

from tools import learned_projection
from tools.learned_priority import put, rule

SIGNAL, DISTANCE = 12030, 12031
RESET, OBSERVE, APPLY = 1885, 2426, 2465
HASHES = {
    RESET: '44b188f82a6f5a53525f43a8d14fbd6a626f0cfecac94d1c8e0f273ea49511fe',
    OBSERVE: '4155ca517740f0ea0f4207798136d8de512c76f2f4337a216cf247d4e647af23',
    APPLY: 'c166a6d5e52ca70b517a2e6b67b36dea87ca60c0cef864e090e0746103092a0a',
}
# Cached by the original military group and enemy defense scans. Use only
# goals already populated before #2426; the two vectors use hundredths.
SYMBOLS = {
    'var104': 344, 'var106': 345, 'var107': 346, 'var121': 374,
    'vec223': 363, 'vec223_x': 363, 'vec223_y': 364,
    'vec2Tmp446': 15950, 'vec2Tmp446_x': 15950, 'vec2Tmp446_y': 15951,
    'var5345': 15901, 'varTmp3359': 15938, 'varTmp3363': 15942, 'boolvar807': 15889,
    'town-center': 109, 'class-tower': 952, 'watch-tower': 79, 'knight': 38,
}


def source_actions():
    report = learned_projection.load()
    if learned_projection.batch_data.digest(report) != (
            '23c13c0d513ba455d0b47c03cf10ffea7099c3b610e05a3517f0b81b6caa43d8'):
        raise ValueError('unreviewed MLP projection')
    return report['actions']


def _jump(address):
    return f'(up-jump-direct c: {address})'


def observe(actions):
    """One friendly knight in this native melee group; one defense at a time."""
    threats = {
        'knight_tc': ['(goal var5345 town-center)'],
        'knight_tower': ['(goal var5345 class-tower)', '(goal varTmp3363 watch-tower)'],
    }
    common = ['(goal var121 0)', '(goal var104 1)', '(goal var106 knight)', '(goal var107 knight)',
              '(not (town-under-attack))', '(up-compare-goal varTmp3359 c:> 0)']
    common += [f'(up-compare-goal {p}_{axis} c:>= 0)'
               for p in ('vec223', 'vec2Tmp446') for axis in ('x', 'y')]
    parts = []
    enabled = [test for key, test in threats.items() if actions.get(key) == 'withdraw']
    if enabled:
        if len(enabled) == 2:
            tc, (tower, watch) = enabled
            conditions = [f'(or {tc[0]} (and {tower} {watch}))']
        else:
            conditions = enabled[0]
        parts.append(rule([*common, *conditions],
                          [f'(up-get-point-distance vec223 vec2Tmp446 {DISTANCE})']))
        # Reset distance every invocation; do not carry the last defense's
        # distance into a second defense with a different range or type.
        parts.insert(0, rule(['(true)'], [put(DISTANCE, -1)]))
        parts.append(rule([f'(up-compare-goal {DISTANCE} c:>= 0)',
                           f'(up-compare-goal {DISTANCE} g:<= varTmp3359)'],
                          [put(SIGNAL, 1)]))
    return ''.join(parts) + rule(['(true)'], [_jump(OBSERVE + 1)])


def subroutines(start):
    read = observe(source_actions())
    # Set only after the native reset. The native home guards at #2471-72
    # can still cancel the request before the original transition at #2475.
    request = rule([f'(goal {SIGNAL} 1)'], ['(up-modify-flag boolvar807 c:+ 4)'])
    request += rule(['(true)'], [_jump(APPLY + 1)])
    hooks = {RESET: put(SIGNAL, 0), OBSERVE: _jump(start), APPLY: _jump(start + read.count('(defrule'))}
    return read + request, hooks


def patch(raw, hooks, *, reverse=False):
    """Append one action in each pinned rule. No new address inside the original."""
    if set(hooks) != set(HASHES):
        raise ValueError('incomplete micro hooks')
    end = b')\r\n\t'
    for number, digest in HASHES.items():
        mark = f'; Rule #{number}\r\n'.encode('ascii')
        after = f'; Rule #{number + 1}\r\n'.encode('ascii')
        if raw.count(mark) != 1 or raw.count(after) != 1:
            raise ValueError('missing or ambiguous micro hook')
        begin = raw.index(mark)
        stop = raw.index(after, begin)
        block = raw[begin:stop]
        action = b'\r\n\t\t' + hooks[number].encode('ascii')
        suffix = action + end if reverse else end
        if not block.endswith(suffix):
            raise ValueError('unexpected micro action')
        base = block[:-len(suffix)] + end
        if sha256(base).hexdigest() != digest:
            raise ValueError('micro hook changed')
        changed = base if reverse else base[:-len(end)] + action + end
        raw = raw[:begin] + changed + raw[stop:]
    return raw
