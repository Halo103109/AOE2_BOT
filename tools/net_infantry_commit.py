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
WATCH = 1000   # Everything the raw scan reports this near the group must be accounted for.
CLEAR = 300    # Left between the foe and the range of any scanned building.
SUPPORT = 500  # A soldier farther than this from the foe is not local support.
DETOUR = 3     # Extra path tiles allowed over the straight line.
EDGE = 4       # Supporting soldiers required per enemy.
# Private block. 13000..13080 and 13100..13130 belong to other candidates.
GOALS = range(13200, 13218)
SPOT, TILE = GOALS[0], GOALS[2]  # points
FOES, UNSEEN, SEEN, ROOM, KIND, SELF, WHO, SAVED, READY, NEED, NEAR, AT, STEP, LAST = GOALS[4:]

BLOCKED = (
    'private K package absent: goal space unchecked, candidate not linked, not packaged',
    'native threat fields var132 and var154 and the reach of both native scans not confirmed',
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


def reset():
    """Replaces K1's reset at #1885."""
    return (*c.reset(), put(FOES, 0), put(UNSEEN, 0), put(SEEN, -1), put(ROOM, c.FAR))


def gate():
    return [eq(c.HIT, 0, '>'), eq(c.MODE, 0), eq(c.RIDER, 0), eq(c.BOW, 0),
            eq(c.CLASS, 'class-infantry'), eq(FOES, 1), eq(UNSEEN, 0), eq(c.FOE, 0, '>'),
            same(c.FOE, SEEN), eq(c.FDIST, CLOSE, '<='), eq('var132', 0, '>'), eq('var154', 300, '>')]


def watch_buildings(q):
    """Before K1 drops everything but towers, keep the least room to any building's range."""
    add = q.rule
    q.mark('tower')
    add([c.either(eq(c.MODE, 0, '!='), eq('varTmp3265', 0, '<='), c.obj('hitpoints', '<=', 0))],
        c.jump('k1_tower'))
    add([], *c.xy(SPOT))
    add([c.negative(SPOT)], put(ROOM, 0), c.jump('k1_tower'))
    add([], c.distance(c.CENTER, SPOT, STEP), copy(NEED, 'varTmp3265'), c.op(NEED, '*', 100),
        c.op(STEP, '-', NEED, 'g'), c.op(ROOM, 'min', STEP, 'g'))
    q.mark('k1_tower')


def watch_units(q):
    """Count the raw pass (#2293), which still holds what the native filter removes later."""
    add = q.rule
    q.mark('unit')
    add([c.either(eq(c.MODE, 0, '!='), eq(c.CLASS, 'class-infantry', '!='),
                  eq('___ra3___', 2293, '!='), c.obj('hitpoints', '<=', 0))], c.jump('k1_unit'))
    add([], c.get('class-id', KIND), c.get('unique-id', SELF), *c.xy(SPOT),
        f'(up-get-point position-curr-object {TILE})')
    add([c.either(c.negative(SPOT), c.negative(TILE), eq(SELF, 0, '<='))],
        inc(UNSEEN), c.jump('k1_unit'))
    add([], c.distance(SPOT, c.CENTER, STEP))
    add([eq(STEP, WATCH, '>')], c.jump('k1_unit'))
    add([HIDDEN], inc(UNSEEN), c.jump('k1_unit'))
    # Only workers are harmless. An unrecognised class counts as another enemy.
    add([eq(KIND, 'class-villager', '!=')], inc(FOES), copy(SEEN, SELF))
    q.mark('k1_unit')


def commit(q):
    add, no = q.rule, c.jump('retreat')
    q.mark('commit')
    add([], copy(STEP, ROOM), c.op(STEP, '-', c.FDIST, 'g'), copy(NEED, 'var132'), c.op(NEED, '*', EDGE),
        put(NEAR, 0), put(READY, 0), copy(LAST, c.FOE),
        f'(up-set-target-by-id g: {c.FOE})', c.get('unique-id', SELF), c.get('player', WHO),
        c.get('class-id', KIND), f'(up-get-point position-curr-object {TILE})')
    # ROOM is measured from the group. Less the foe's distance, it bounds the room at
    # the foe and along the straight line for every scanned building, not only two.
    add([c.either(eq(STEP, CLEAR, '<='), same(SELF, c.FOE, '!='), eq(KIND, 'class-archery', '!='),
                  c.obj('hitpoints', '<=', 0), eq(WHO, 1, '<'), eq(WHO, 8, '>'),
                  c.negative(TILE), HIDDEN)], no)
    add([], c.op(SAVED, '=', 'sn-focus-player', 's'), f'(up-modify-sn sn-focus-player g:= {WHO})')
    add(['(player-valid focus)', '(stance-toward focus diplomacy_stance-enemy)'], put(READY, 1))
    add([], f'(up-modify-sn sn-focus-player g:= {SAVED})')
    add([eq(READY, 0)], no)
    # The group size includes stragglers. Count soldiers who can reach the foe directly
    # and stop as soon as there are enough, which also bounds the path queries.
    add([], copy(AT, c.STATE))
    q.mark('support')
    add([eq(AT, 0, '<=')], no)
    add([], c.op(AT, '-', 1), f'(up-set-target-object search-local g: {AT})',
        c.get('unique-id', SELF), c.get('class-id', KIND), *c.xy(SPOT),
        c.distance(SPOT, c.FOE_POS, STEP))
    add([c.either(same(SELF, LAST), eq(KIND, 'class-infantry', '!='), c.obj('hitpoints', '<=', 0),
                  c.negative(SPOT), eq(STEP, SUPPORT, '>'))], c.jump('support'))
    add([], c.op(STEP, '/', 100), c.op(STEP, '+', DETOUR), put(WHO, c.FAR),
        f'(up-get-path-distance {TILE} _true {WHO})')
    add([c.either(eq(WHO, 0, '<'), same(WHO, STEP, '>'))], c.jump('support'))
    add([], inc(NEAR), copy(LAST, SELF))
    add([same(NEAR, NEED, '<')], c.jump('support'))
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
                            detour_tiles=DETOUR, edge=EDGE))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--per', action='store_true', help='print the candidate fragment, not the evidence')
    print(program().render() if cli.parse_args().per
          else json.dumps(evidence(), ensure_ascii=False, indent=2))
