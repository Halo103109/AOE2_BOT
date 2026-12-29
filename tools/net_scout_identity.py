"""Scout retreat cooldown keyed by unit id. An unpackaged candidate beside the frozen K1.

Only K1's scout section changes. Its group, tower and unit rules are reused verbatim at
the same addresses. Nothing here builds a ZIP, edits K0/K1 or decides who scouts.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import struct

from tools import native_inventory, net_contact_per as c, net_contact_wire as wire, net_fork_wire
from tools import net_per as p
from tools.learned_priority import copy
from tools.net_per import eq, inc, put, same

NAME, SCHEMA = 'K1-scout-identity', 'ab.scout.identity.v1'
COOLDOWN = 2000  # Same window as K1, in timeMilli units.
CAPACITY = 12    # K1 admits roster positions 0..11.
# Private block. 13000..13096, 13140..13175 and 13200..13308 belong to other candidates.
GOALS = range(13100, 13131)
OWNERS = GOALS[0]             # unit id per record, 0 or -1 when free
UNTILS = OWNERS + CAPACITY    # the matching deadline
LAST_TIME, ROSTER, ROW, AT, OWNER, LEFT, FREE = range(UNTILS + CAPACITY, UNTILS + CAPACITY + 7)
HEALTH = c.TEMP  # No longer needed by scout_inputs() after calculating HIT.
REWOUND = -2    # Old table invalid until a newly verified retreat is issued.

HEAD = 75031801
RECORDER = 'abScoutIdentityRecord'
FIELDS = ('seat', 'seconds', 'unit', 'roster', 'until', 'gx', 'gy', 'goalx', 'goaly')
TRACE = (p.SELF, c.NOW, c.SCOUT_ID, ROSTER, c.UNTIL, 84, 85, c.DEST, c.DEST+1)
FRAME = struct.Struct(f'<{len(FIELDS)+2}i')
KNOWN = {**net_fork_wire.LENGTH, **{head: fmt.size for head, (_, fmt, _) in wire.EXTRA.items()}}

BLOCKED = (
    'private K package absent: candidate not linked, not packaged',
    'native roster behaviour on death, retirement or reordering not observed',
    'fresh-match goal initialization and consistent save/restore not tested in game',
    'in-game movement, path and losses not tested',
    'goal conflicts through indirect addressing cannot be excluded by occupied()',
    'a clock rewind nobody observed can keep an old cooldown for up to 2 seconds',
    'element budget of the real #7393 not checked: two reads more than K1 there',
)


def scout_inputs():
    """Replaces K1's inputs at #7393, while the scout itself is still selected."""
    return (*c.scout_inputs(), c.get('hitpoints', HEALTH), c.get('player', OWNER))


class Program(c.Program):
    """K1's program, except that #7393 must also read the scout's life and owner."""

    def scout_inputs(self):
        return scout_inputs()


def invalid_owner():
    # The roster is a hint, not proof of ownership of the currently selected
    # object. The record's seat must agree as well (the K bootstrap's goal).
    return (eq(OWNER, 1, '<'), eq(OWNER, 8, '>'), eq(OWNER, 'my-player-number', '!='),
            eq('varTmp2888', 'my-player-number', '!='), eq(p.SELF, 'my-player-number', '!='))


def scout(q):
    add = q.rule
    q.mark('scout')
    add([c.either(same(c.SCOUT_ID, 'var72', '!='), eq('var72', 0, '<='), eq(HEALTH, 0, '<='),
                  *invalid_owner(), eq('var5152', 0, '<'), eq('var5152', CAPACITY, '>='),
                  eq(c.CLOCK, 0, '<'))], c.jump(7394))
    add([c.either(*(eq('varTmp2882', name) for name in
                    ('class-cavalry', 'class-scout', 'class-archery', 'class-infantry',
                     'class-cavalry-archer')))], c.jump('scout_unit'))
    add([], c.jump(7394))
    q.mark('scout_unit')
    add([], copy(ROSTER, 'var5152'), put(FREE, -1), put(ROW, 0))
    # Only a proven own scout can observe the clock. A backward clock with the
    # previous goals still present makes the old deadlines untrustworthy even
    # if one happens to lie within now+2000. Invalidate the table logically;
    # don't write its rows until an actual own-unit order is ready. A consistent
    # restore includes LAST_TIME, and need not invalidate anything.
    add([c.either(eq(LAST_TIME, 0, '<'), same(LAST_TIME, c.CLOCK, '>'))], put(LAST_TIME, REWOUND))
    add([eq(LAST_TIME, REWOUND)], put(FREE, OWNERS), c.jump('scout_decide'))
    add([], copy(LAST_TIME, c.CLOCK))
    q.mark('scout_row')
    add([eq(ROW, CAPACITY, '>=')], c.jump('scout_decide'))
    add([], copy(AT, ROW), c.op(AT, '+', OWNERS), f'(up-get-indirect-goal g: {AT} {OWNER})',
        c.op(AT, '+', CAPACITY), f'(up-get-indirect-goal g: {AT} {LEFT})',
        c.op(LEFT, '-', c.CLOCK, 'g'), c.op(AT, '-', CAPACITY), inc(ROW))
    # A live deadline lies in (now, now+2000]. For a monotonic clock, an
    # expired/empty row is available but stays untouched until an order is sent.
    add([c.either(eq(OWNER, 0, '<='), eq(LEFT, 0, '<='), eq(LEFT, COOLDOWN, '>'))],
        copy(FREE, AT), c.jump('scout_row'))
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
    # Re-resolve from the list that will receive the command. A stale lookup,
    # changed roster/owner or invalid life state must not write an order, a
    # cooldown row or a record, even when the list contains exactly one object.
    add([], '(up-set-target-object search-local c: 0)', c.get('unique-id', c.ID),
        c.get('hitpoints', HEALTH), c.get('player', OWNER))
    add([c.either(same(c.ID, c.SCOUT_ID, '!='), same(c.ID, 'var72', '!='), eq(c.ID, 0, '<='),
                  eq(HEALTH, 0, '<='), *invalid_owner())], c.jump(7630))
    # The old table may contain short, apparently live deadlines from a
    # different clock. Only after the send target is verified clear that table.
    add([eq(LAST_TIME, REWOUND)], *[put(g, 0) for g in range(OWNERS, UNTILS+CAPACITY)],
        copy(LAST_TIME, c.CLOCK))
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
    q = Program()
    for section in (c.scan_towers, c.scan_units, c.engage, c.escape, scout):
        section(q)
    return q


def occupied(source):
    """Goals of the private block that literal operands of a base script may touch.

    Counts multi-goal commands starting at 13097..13099. Not empty: a person must review
    those rules before linking. Empty is no proof, see BLOCKED for indirect addressing.
    """
    return c.occupied(source, GOALS)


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
