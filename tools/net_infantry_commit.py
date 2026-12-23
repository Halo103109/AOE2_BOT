"""Let infantry with a proven local edge keep fighting. An unpackaged candidate beside frozen K1.

K1 sends infantry home whenever it is hit and no foe stands within 1.75 tiles. Here the
native script keeps control if one visible archer is close and every check below passes.
Any missing evidence continues at K1's own retreat rule. No new order is ever issued.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import re

from tools import native_inventory, net_contact_per as c, net_per as p
from tools.learned_priority import copy
from tools.net_per import eq, inc, put, same

NAME, SCHEMA = 'K1-infantry-commit', 'ab.infantry.commit.v1'
CLOSE = 300    # About one 1.5 s rescan of walking (0.9 tiles/s) beyond the 1.75 melee reach.
WATCH = 1000   # Bound the estimated local approach; not a proven native scan radius.
CLEAR = 300    # Retained native threat margin (var154). Not proof of tower clearance.
SUPPORT = 500  # A soldier farther than this from the foe is not local support.
DETOUR = 3     # Extra path tiles allowed over the straight line.
PATH_PAD = 200 # Allow two tiles for tile-endpoint / distance rounding in the envelope.
EDGE = 4       # Supporting soldiers required per enemy.
# Private block. 13000..13080 and 13100..13130 belong to other candidates.
CAPACITY = 24  # A bounded complete local roster, never a count of approximate slots.
GOALS = range(13200, 13228+CAPACITY)
SPOT, TILE = GOALS[0], GOALS[2]  # points
FOES, UNSEEN, SEEN, ROOM, KIND, SELF, WHO, SAVED, READY, NEED, NEAR, AT, STEP, PTR = GOALS[4:18]
SEEN_POS = 13218  # pair: the raw pass's exact archer position
SEEN_OWNER, ARMED, COVER_DONE, FRESH, SCAN_GROUP, SCAN_CLOCK, COUNT, CENTER_DIST = GOALS[20:28]
# COUNT first counts corroborating filtered observations, then is reset and
# counts the exact roster membership during commit. The two uses never overlap.
FILTERED = COUNT
UIDS = tuple(GOALS[28:])  # scratch set of all positive IDs in this roster, not persistent state
LAST = GOALS[-1]

BLOCKED = (
    'private K package absent: goal space unchecked, candidate not linked, not packaged',
    'native threat fields var132 and var154 and the reach of both native scans not confirmed',
    'only a lone visible archer and no live/unknown scanned building or extra unit are supported',
    'path-distance estimates do not prove actual route or clearance around a building',
    'native behaviour after the hand-back, movement, path, losses and timing not observed',
)
HIDDEN = f'(not (up-point-explored {TILE} c:== explored-visible))'
RETREAT = ([eq(c.HIT, 0, '>')], put(c.REASON, 7), c.jump('home'))


class Program(c.Program):
    """K1's program with one gate placed directly before its unconditional retreat."""

    def rule(self, facts, *actions):
        if (facts, *actions) == RETREAT:
            super().rule(gate(), c.jump('commit'))
            self.mark('retreat')  # A second match would raise here as a duplicate label.
        super().rule(facts, *actions)

    def mark(self, name):
        super().mark(name)
        # The cover hook follows the building scan, even if that list is empty.
        # Consume the scan permit on EVERY guard entry, including native returns.
        if name == 'cover':
            super().rule(scan_current(), put(COVER_DONE, 1))
        elif name == 'guard':
            super().rule([], put(FRESH, 0))
            super().rule([*scan_current(), eq(COVER_DONE, 1)], put(FRESH, 1))
            super().rule([], put(ARMED, 0))


def scan_current():
    return [eq(ARMED, 1), same(SCAN_GROUP, c.GROUP), same(SCAN_CLOCK, c.CLOCK)]


def reset():
    """Replaces K1's reset at #1885."""
    return (*c.reset(), put(FOES, 0), put(UNSEEN, 0), put(SEEN, -1), put(ROOM, c.FAR), put(NEAR, 0), put(FILTERED, 0),
            put(ARMED, 1), put(COVER_DONE, 0), copy(SCAN_GROUP, c.GROUP), copy(SCAN_CLOCK, c.CLOCK))


def gate():
    return [eq(c.HIT, 0, '>'), eq(c.MODE, 0), eq(c.RIDER, 0), eq(c.BOW, 0),
            eq(c.CLASS, 'class-infantry'), eq(FRESH, 1), eq(ROOM, c.FAR),
            eq(FOES, 1), eq(FILTERED, 1), eq(UNSEEN, 0), eq(c.FOE, 0, '>'), same(c.FOE, SEEN),
            eq(c.FDIST, CLOSE, '<='), eq('var132', 0, '>'), eq('var132', CAPACITY//EDGE, '<='),
            eq('var154', CLEAR, '>'), same(c.STATE, c.SIZE), eq(c.STATE, CAPACITY, '<=')]


def watch_buildings(q):
    """Any live/unknown scanned building makes this narrow open-field proof insufficient."""
    add = q.rule
    q.mark('tower')
    add([c.either(eq(c.MODE, 0, '!='), c.obj('hitpoints', '==', 0))], c.jump('k1_tower'))
    # A scalar path distance cannot prove each soldier's route stays outside
    # any tower/building's actual firing area. Nor is a reported zero/negative
    # reach proof of a harmless building. Don't override K1 in this situation.
    add([], put(ROOM, 0))
    q.mark('k1_tower')


def watch_units(q):
    """Check both the raw (#2293) and later filtered (#2306) observations."""
    add = q.rule
    q.mark('unit')
    add([c.either(eq(c.MODE, 0, '!='), eq(c.CLASS, 'class-infantry', '!='),
                  c.obj('hitpoints', '==', 0))], c.jump('k1_unit'))
    add([eq('___ra3___', 2293, '!='), eq('___ra3___', 2306, '!=')], c.jump('k1_unit'))
    add([eq(COVER_DONE, 1, '!=')], inc(UNSEEN), c.jump('k1_unit'))
    add([], c.get('class-id', KIND), c.get('unique-id', SELF), c.get('player', WHO), *c.xy(SPOT),
        f'(up-get-point position-curr-object {TILE})')
    add([c.either(c.negative(SPOT), c.negative(TILE), eq(SELF, 0, '<='), c.obj('hitpoints', '<', 0),
                  eq(WHO, 1, '<'), eq(WHO, 8, '>'), eq(WHO, 'my-player-number'), HIDDEN)],
        inc(UNSEEN), c.jump('k1_unit'))
    # A later filtered observation can introduce an extra/freshly changed
    # object even when it won't replace K1's nearest already-selected foe.
    add([eq('___ra3___', 2306), c.either(same(SELF, SEEN, '!='), same(WHO, SEEN_OWNER, '!='),
                  same(SPOT, SEEN_POS, '!='), same(SPOT+1, SEEN_POS+1, '!='),
                  eq(KIND, 'class-archery', '!='))], inc(UNSEEN), c.jump('k1_unit'))
    add([eq('___ra3___', 2306)], inc(FILTERED), c.jump('k1_unit'))
    # No claim that workers or another armed unit just outside WATCH are
    # harmless. Any additional live observation, even a repeated UID, vetoes.
    add([], inc(FOES), copy(SEEN, SELF), copy(SEEN_OWNER, WHO), c.point(SEEN_POS, SPOT))
    add([eq(KIND, 'class-archery', '!=')], inc(UNSEEN))
    q.mark('k1_unit')


def check_foe(q):
    """The raw, filtered, and current selected archer must be the same evidence."""
    add, no = q.rule, c.jump('retreat')
    add([], put(READY, 0), f'(up-set-target-by-id g: {c.FOE})', c.get('unique-id', SELF),
        c.get('player', WHO), c.get('class-id', KIND), *c.xy(SPOT),
        f'(up-get-point position-curr-object {TILE})')
    add([c.either(same(SELF, c.FOE, '!='), same(SELF, SEEN, '!='), eq(SELF, 0, '<='),
                  eq(KIND, 'class-archery', '!='), c.obj('hitpoints', '<=', 0),
                  same(WHO, SEEN_OWNER, '!='), eq(WHO, 1, '<'), eq(WHO, 8, '>'),
                  eq(WHO, 'my-player-number'), c.negative(TILE), c.negative(SPOT), HIDDEN)], no)
    add([c.either(same(SPOT, SEEN_POS, '!='), same(SPOT+1, SEEN_POS+1, '!='),
                  same(SPOT, c.FOE_POS, '!='), same(SPOT+1, c.FOE_POS+1, '!='))], no)
    add([], c.distance(c.CENTER, SPOT, STEP))
    add([c.either(same(STEP, c.FDIST, '!='), eq(STEP, CLOSE, '>'))], no)
    add([], c.op(SAVED, '=', 'sn-focus-player', 's'), f'(up-modify-sn sn-focus-player g:= {WHO})')
    add(['(player-valid focus)', '(stance-toward focus diplomacy_stance-enemy)'], put(READY, 1))
    add([], f'(up-modify-sn sn-focus-player g:= {SAVED})')
    add([eq(READY, 0)], no)


def commit(q):
    add, no = q.rule, c.jump('retreat')
    q.mark('commit')
    check_foe(q)
    add([], copy(NEED, 'var132'), c.op(NEED, '*', EDGE), put(NEAR, 0), put(COUNT, 0), copy(AT, c.STATE))
    add([], *[put(g, 0) for g in UIDS])
    # Inspect the entire bounded local roster, even after enough apparent
    # support. A later conflicting/stale selection must not get past the gate.
    q.mark('support')
    add([eq(AT, 0, '<=')], c.jump('support_done'))
    add([], c.op(AT, '-', 1), f'(up-set-target-object search-local g: {AT})',
        c.get('unique-id', SELF), c.get('class-id', KIND), c.get('player', WHO), *c.xy(SPOT))
    add([c.either(eq(SELF, 0, '<='), same(SELF, c.FOE), eq(WHO, 1, '<'), eq(WHO, 8, '>'),
                  eq(WHO, 'my-player-number', '!='), c.obj('hitpoints', '<', 0))], no)
    # Exact membership, not last-ID comparison or a count of roster slots.
    # Reject duplicates, even nonconsecutive ones: the selection may be stale.
    for i in range(0, len(UIDS), 6):
        add([c.either(*(same(SELF, g) for g in UIDS[i:i+6]))], no)
    add([eq(COUNT, CAPACITY, '>=')], no)
    add([], copy(PTR, COUNT), c.op(PTR, '+', UIDS[0]),
        f'(up-set-indirect-goal g: {PTR} g: {SELF})', inc(COUNT))
    add([c.either(eq(KIND, 'class-infantry', '!='), c.obj('hitpoints', '==', 0))], c.jump('support'))
    add([c.negative(SPOT)], no)
    add([], c.distance(SPOT, SEEN_POS, STEP), c.distance(SPOT, c.CENTER, CENTER_DIST))
    add([eq(STEP, SUPPORT, '>')], c.jump('support'))
    add([], c.op(STEP, '/', 100), c.op(STEP, '+', DETOUR), put(WHO, c.FAR),
        f'(up-get-path-distance {TILE} _true {WHO})')
    add([c.either(eq(WHO, 0, '<='), eq(WHO, c.FAR, '>='), same(WHO, STEP, '>'))], c.jump('support'))
    # Reject implausibly short path results and estimates whose rounding-
    # padded length could leave the local area from even this soldier's origin.
    add([], c.op(STEP, '-', DETOUR+2))
    add([same(WHO, STEP, '<')], c.jump('support'))
    add([], c.op(WHO, '*', 100), c.op(WHO, '+', CENTER_DIST, 'g'), c.op(WHO, '+', PATH_PAD))
    add([eq(WHO, WATCH, '>')], c.jump('support'))
    # A distance receipt belongs to the same selected living own infantryman,
    # not a replacement object or a different location after the query.
    add([], f'(up-set-target-object search-local g: {AT})', c.get('unique-id', PTR),
        c.get('player', READY), c.get('class-id', KIND))
    add([c.either(same(PTR, SELF, '!='), eq(READY, 'my-player-number', '!='),
                  eq(KIND, 'class-infantry', '!='), c.obj('hitpoints', '<=', 0))], no)
    add([], c.get('precise-x', PTR))
    add([same(PTR, SPOT, '!=')], no)
    add([], c.get('precise-y', PTR))
    add([same(PTR, SPOT+1, '!=')], no)
    add([], inc(NEAR), c.jump('support'))
    q.mark('support_done')
    add([c.either(same(NEAR, NEED, '<'), same(COUNT, c.STATE, '!='), same(c.STATE, c.SIZE, '!='),
                  same(SCAN_GROUP, c.GROUP, '!='), same(SCAN_CLOCK, c.CLOCK, '!='),
                  eq('var132', 0, '<='), eq('var132', CAPACITY//EDGE, '>'), eq('var154', CLEAR, '<='))], no)
    add([], copy(STEP, 'var132'), c.op(STEP, '*', EDGE))
    add([same(STEP, NEED, '!=')], no)
    # Leave the same verified object selected rather than handing the private
    # native routine a stale support selection from the last path query.
    check_foe(q)
    add([], c.NATIVE)


def program():
    q = Program()
    for watch, section, label in ((watch_buildings, c.scan_towers, 'tower'),
                                  (watch_units, c.scan_units, 'unit')):
        watch(q)
        borrowed(q, section, label)
    c.engage(q)
    if 'retreat' not in q.labels:
        raise ValueError('K1 retreat rule changed')
    c.escape(q)
    c.scout(q)
    commit(q)
    return q


def borrowed(q, section, entry):
    """Append a K1 section whose entry label now belongs to the watcher above it."""
    mark = q.mark
    q.mark = lambda name: None if name == entry else mark(name)
    try:
        section(q)
    finally:
        del q.mark


def occupied(source):
    """Literal uses of the private block in a base script. Must be empty before linking."""
    return sorted({int(n) for n in re.findall(r'(?<![\w.-])\d{5}(?![\w.])', source)} & set(GOALS))


def evidence():
    def sha(text):
        return sha256(text.encode()).hexdigest()
    old, new = c.program(), program()
    info = native_inventory.checked(new.render().encode())
    return dict(schema=SCHEMA, name=NAME, packaged=False, tested_in_game=False,
                k1_fragment_sha256=sha(old.render()), k1_rules=len(old.rows),
                fragment_sha256=sha(new.render()), rules=len(new.rows),
                reset_sha256=sha('\n'.join(reset())), linked_rules=c.START + len(new.rows) + 1,
                direct_orders=info['footprints']['direct_orders'], max_elements=info['max_elements'],
                goals=[GOALS[0], GOALS[-1]], blocked=list(BLOCKED),
                limits=dict(close=CLOSE, watch=WATCH, clear=CLEAR, support=SUPPORT,
                            detour_tiles=DETOUR, path_pad=PATH_PAD, edge=EDGE, capacity=CAPACITY))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--per', action='store_true', help='print the candidate fragment, not the evidence')
    print(program().render() if cli.parse_args().per
          else json.dumps(evidence(), ensure_ascii=False, indent=2))
