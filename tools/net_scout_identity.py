"""Scout retreat cooldown keyed by unit id. An unpackaged candidate beside the frozen K1.

Only K1's scout section changes. Its group, tower and unit rules are reused verbatim at
the same addresses. Nothing here builds a ZIP, edits K0/K1 or decides who scouts.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import re
import struct

from tools import native_inventory, net_contact_per as c, net_contact_wire as wire, net_fork_wire
from tools import net_per as p
from tools.learned_priority import copy
from tools.net_per import eq, inc, put, same

NAME, SCHEMA = 'K1-scout-identity', 'ab.scout.identity.v1'
COOLDOWN = 2000  # Same window as K1, in timeMilli units.
CAPACITY = 12    # K1 admits roster positions 0..11.
# Private block. 13000..13080 belongs to another candidate.
GOALS = range(13100, 13131)
OWNERS = GOALS[0]             # unit id per record, 0 or -1 when free
UNTILS = OWNERS + CAPACITY    # the matching deadline
HEALTH, ROSTER, ROW, AT, OWNER, LEFT, FREE = range(UNTILS + CAPACITY, UNTILS + CAPACITY + 7)

HEAD = 75031801
RECORDER = 'abScoutIdentityRecord'
FIELDS = ('seat', 'seconds', 'unit', 'roster', 'until', 'gx', 'gy', 'goalx', 'goaly')
TRACE = (p.SELF, c.NOW, c.SCOUT_ID, ROSTER, c.UNTIL, 84, 85, c.DEST, c.DEST+1)
FRAME = struct.Struct(f'<{len(FIELDS)+2}i')
KNOWN = {**net_fork_wire.LENGTH, **{head: fmt.size for head, (_, fmt, _) in wire.EXTRA.items()}}

BLOCKED = (
    'private K package absent: candidate not linked, not packaged',
    'native roster behaviour on death, retirement or reordering not observed',
    'in-game movement, path and losses not tested',
)


def scout_inputs():
    """Replaces K1's inputs at #7393, while the scout itself is still selected."""
    return (*c.scout_inputs(), c.get('hitpoints', HEALTH))


def scout(q):
    add = q.rule
    q.mark('scout')
    add([c.either(same(c.SCOUT_ID, 'var72', '!='), eq('var72', 0, '<='), eq(HEALTH, 0, '<='),
                  eq('varTmp2888', 'my-player-number', '!='), eq('var5152', 0, '<'),
                  eq('var5152', CAPACITY, '>='))], c.jump(7394))
    add([c.either(*(eq('varTmp2882', name) for name in
                    ('class-cavalry', 'class-scout', 'class-archery', 'class-infantry',
                     'class-cavalry-archer')))], c.jump('scout_unit'))
    add([], c.jump(7394))
    q.mark('scout_unit')
    add([], copy(ROSTER, 'var5152'), put(FREE, -1), put(ROW, 0))
    q.mark('scout_row')
    add([eq(ROW, CAPACITY, '>=')], c.jump('scout_decide'))
    add([], copy(AT, ROW), c.op(AT, '+', OWNERS), f'(up-get-indirect-goal g: {AT} {OWNER})',
        c.op(AT, '+', CAPACITY), f'(up-get-indirect-goal g: {AT} {LEFT})',
        c.op(LEFT, '-', c.CLOCK, 'g'), c.op(AT, '-', CAPACITY), inc(ROW))
    # A live deadline lies in (now, now+2000]. Cold goals, expired records and
    # leftovers from an earlier clock all fail that test and become free.
    add([c.either(eq(OWNER, 0, '<='), eq(LEFT, 0, '<='), eq(LEFT, COOLDOWN, '>'))],
        f'(up-set-indirect-goal g: {AT} c: 0)', copy(FREE, AT), c.jump('scout_row'))
    add([same(OWNER, c.SCOUT_ID)], c.jump(7630))
    add([], c.jump('scout_row'))
    q.mark('scout_decide')
    add([eq(c.HIT, 0, '>')], c.jump('scout_break'))
    # Let a scout already in melee with a villager finish the attack.
    add([eq(c.BASE, 'actionid-attack'), eq(c.ID, 'class-villager')], c.jump(7630))
    add([], c.jump(7394))
    q.mark('scout_break')
    add([c.either(eq('vec22_x', 0, '<'), eq('vec22_y', 0, '<'),
                  eq('vec2Tmp317_x', 0, '<'), eq('vec2Tmp317_y', 0, '<'))], c.jump(7630))
    add([], c.point(c.DEST, 'vec2Tmp317'), c.point(c.HOME, 'vec22'),
        c.op(c.HOME, '*', 100), c.op(c.HOME+1, '*', 100),
        c.distance(c.DEST, c.HOME, c.TEMP), c.op(c.TEMP, 'min', 650))
    add([eq(c.TEMP, 100, '<')], c.jump(7630))
    # An order we cannot remember would repeat on every scan. Leave the scout to
    # the native script instead of evicting somebody else's live record.
    add([eq(FREE, 0, '<')], c.jump(7394))
    add([], f'(up-lerp-tiles {c.DEST} {c.HOME} g: {c.TEMP})',
        f'(up-bound-precise-point {c.DEST} _true c: 100)',
        '(up-reset-search _true _true _false _false)', '(up-add-object-by-id search-local g: var72)',
        f'(up-get-search-state {c.STATE})')
    add([eq(c.STATE, 1, '!=')], c.jump(7630))
    add([], c.op(c.SAVED, '=', 'sn-target-point-adjustment', 's'),
        '(up-modify-sn sn-target-point-adjustment c:= 6)',
        f'(up-target-point {c.DEST} action-move formation-ignore stance-no-attack)',
        f'(up-modify-sn sn-target-point-adjustment g:= {c.SAVED})',
        copy(c.UNTIL, c.CLOCK), c.op(c.UNTIL, '+', COOLDOWN),
        f'(up-set-indirect-goal g: {FREE} g: {c.SCOUT_ID})',
        copy(AT, FREE), c.op(AT, '+', CAPACITY),
        f'(up-set-indirect-goal g: {AT} g: {c.UNTIL})',
        put(c.REASON, 8), '(xs-script-call "abScoutRecord")',
        f'(xs-script-call "{RECORDER}")', c.jump(7630))


def program():
    q = c.Program()
    for section in (c.scan_towers, c.scan_units, c.engage, c.escape, scout):
        section(q)
    return q


def occupied(source):
    """Literal uses of the private block in a base script. Must be empty before linking."""
    return sorted({int(n) for n in re.findall(r'(?<![\w.-])\d{5}(?![\w.])', source)} & set(GOALS))


def logger():
    """XS for the extra record. K1's three loggers stay as they are."""
    return p.logger(head=HEAD, foot=HEAD+1, trace=TRACE, name=RECORDER)


def split(blob):
    """Take out identity records. The remainder goes to the frozen reader unchanged."""
    view = memoryview(blob).cast('B')
    rest, events, pos = bytearray(), [], 0
    while pos < len(view):
        if pos + 4 > len(view):
            raise ValueError('short record header')
        head, = struct.unpack_from('<i', view, pos)
        size = FRAME.size if head == HEAD else KNOWN.get(head)
        if not size or pos + size > len(view):
            raise ValueError(f'unknown or incomplete frame at {pos}')
        if head == HEAD:
            nums = FRAME.unpack_from(view, pos)
            e = dict(zip(FIELDS, nums[1:-1], strict=True))
            if (nums[-1] != HEAD+1 or not 1 <= e['seat'] <= 8 or e['seconds'] < 0 or e['unit'] <= 0
                    or not 0 <= e['roster'] < CAPACITY or e['until'] < COOLDOWN
                    or min(e[k] for k in ('gx', 'gy', 'goalx', 'goaly')) < 0):
                raise ValueError(f'bad scout identity frame at {pos}')
            events.append({**e, 'offset': len(rest)})
        else:
            rest.extend(view[pos:pos+size])
        pos += size
    return bytes(rest), events


def evidence():
    def sha(text):
        return sha256(text.encode()).hexdigest()
    old, new = c.program(), program()
    return dict(schema=SCHEMA, name=NAME, packaged=False, tested_in_game=False,
                k1_fragment_sha256=sha(old.render()), k1_rules=len(old.rows),
                fragment_sha256=sha(new.render()), rules=len(new.rows),
                inputs_sha256=sha('\n'.join(scout_inputs())), logger_sha256=sha(logger()),
                shared_rules=new.labels['scout'] - c.START,
                linked_rules=c.START + len(new.rows) + 1,
                max_elements=native_inventory.checked(new.render().encode())['max_elements'],
                goals=[GOALS[0], GOALS[-1]], capacity=CAPACITY, cooldown_ms=COOLDOWN,
                blocked=list(BLOCKED))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--per', action='store_true', help='print the candidate fragment, not the evidence')
    print(program().render() if cli.parse_args().per
          else json.dumps(evidence(), ensure_ascii=False, indent=2))
