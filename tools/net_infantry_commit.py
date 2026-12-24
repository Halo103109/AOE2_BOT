"""Let infantry with a proven local edge keep fighting. An unpackaged candidate beside frozen K1.

K1 sends infantry home whenever it is hit and no foe stands within 1.75 tiles. Here the
native script keeps control if one visible archer is close and every check below passes.
Any missing evidence continues at K1's own retreat rule. No new order is ever issued.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from tools import (native_inventory, net_contact_link as link, net_contact_per as c, net_per as p,
                   teacher_flow)
from tools.learned_link import _require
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
GOALS = range(13200, 13237+3*CAPACITY)
SPOT, TILE = GOALS[0], GOALS[2]  # points
FOES, UNSEEN, SEEN, ROOM, KIND, SELF, WHO, SAVED, READY, NEED, NEAR, AT, STEP, PTR = GOALS[4:18]
SEEN_POS = 13218  # pair: the raw pass's exact archer position
SEEN_OWNER, ARMED, COVER_DONE, FRESH, SCAN_GROUP, SCAN_CLOCK, COUNT, CENTER_DIST = GOALS[20:28]
# COUNT first counts corroborating filtered observations, then is reset and
# counts the exact roster membership during commit. The two uses never overlap.
FILTERED = COUNT
UIDS = tuple(GOALS[28:28+CAPACITY])
SCAN_MODE, SCAN_CLASS = GOALS[28+CAPACITY:30+CAPACITY]
OBS_STATE = GOALS[30+CAPACITY]  # separate four-goal up-get-search-state result
# Per-slot position of a path-checked supporter; negative x means not counted.
# All fields are scratch receipts, not persistent cooldown/group state.
XS = tuple(GOALS[34+CAPACITY:34+2*CAPACITY])
YS = tuple(GOALS[34+2*CAPACITY:34+3*CAPACITY])
# Attackers summed over the living roster, one soldier's raw count, last verdict.
ATTACKERS, STRUCK, VERDICT = GOALS[34+3*CAPACITY:]
LAST = GOALS[-1]
# Diagnosis only, valid right after a guard call. Nothing reads it to decide or to order.
VERDICTS = {0: 'not_considered', 1: 'handed_back', 2: 'foe_beyond_close', 3: 'several_attackers',
            4: 'attacker_count_unknown', 5: 'other_evidence_failed'}
KEPT, BEYOND, SEVERAL, UNCOUNTED, FAILED = range(1, 6)
ANCHOR_SIZES = (12, 14)  # Public #1885 shape, and with the earlier observer's two actions.

BLOCKED = (
    'private K package absent: goal space unchecked, candidate not linked, not packaged',
    'native threat fields var132 and var154 and the reach of both native scans not confirmed',
    'only a lone visible archer and no live/unknown scanned building or extra unit are supported',
    'path-distance estimates do not prove actual route or clearance around a building',
    'bounded roster reread is not an atomic native transaction; changes after observation remain unobservable',
    'native behaviour after the hand-back, movement, path, losses and timing not observed',
    'attacker-count counts ranged attackers only while a projectile flies: 0 or 1 does not exclude hidden foes',
    'no hysteresis at the 3-tile limit: a foe crossing it on every rescan still causes repeated retreats',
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
            super().rule([*scan_current(), eq(COVER_DONE, 0)],
                         put(COVER_DONE, 1), c.jump('k1_cover'))
            super().rule([], put(ARMED, 0), put(COVER_DONE, 0))
            super().mark('k1_cover')
        elif name == 'guard':
            super().rule([], put(FRESH, 0), put(VERDICT, 0))
            super().rule([*scan_current(), eq(COVER_DONE, 1)], put(FRESH, 1))
            super().rule([], put(ARMED, 0))


def scan_identity():
    return [same(SCAN_GROUP, c.GROUP), same(SCAN_CLOCK, c.CLOCK),
            same(SCAN_MODE, c.MODE), same(SCAN_CLASS, c.CLASS),
            eq(c.MODE, 0), eq(c.CLASS, 'class-infantry')]


def scan_current():
    return [eq(ARMED, 1), *scan_identity()]


def reject_unless(facts):
    return c.either(*(f'(not {fact})' for fact in facts))


def receipts():
    """The candidate's own part of the per-group reset."""
    return (put(FOES, 0), put(UNSEEN, 0), put(SEEN, -1), put(ROOM, c.FAR), put(NEAR, 0), put(FILTERED, 0),
            put(ARMED, 1), put(COVER_DONE, 0), put(FRESH, 0),
            copy(SCAN_GROUP, c.GROUP), copy(SCAN_CLOCK, c.CLOCK),
            copy(SCAN_MODE, c.MODE), copy(SCAN_CLASS, c.CLASS))


def reset(q):
    """#1885 jumps here as its last action. All resets do not fit in that rule (32 elements)."""
    q.mark('reset')
    q.rule([], *c.reset())
    q.rule([], *receipts(), c.jump(1886))  # Exactly the next native rule.


def gate():
    return [eq(c.HIT, 0, '>'), eq(c.MODE, 0), eq(c.RIDER, 0), eq(c.BOW, 0),
            eq(c.CLASS, 'class-infantry'), eq('___ra2___', c.MELEE),
            eq(FRESH, 1), eq(ROOM, c.FAR),
            eq(FOES, 1), eq(FILTERED, 1), eq(UNSEEN, 0), eq(c.FOE, 0, '>'), same(c.FOE, SEEN),
            eq('var132', 0, '>'), eq('var132', CAPACITY//EDGE, '<='),
            eq('var154', CLEAR, '>'), same(c.STATE, c.SIZE), eq(c.STATE, CAPACITY, '<=')]


def watch_buildings(q):
    """Any live/unknown scanned building makes this narrow open-field proof insufficient."""
    add = q.rule
    q.mark('tower')
    add([reject_unless([*scan_current(), eq(COVER_DONE, 0)])],
        put(ARMED, 0), c.jump('k1_tower'))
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
    add([reject_unless([*scan_current(), eq(COVER_DONE, 1)])],
        put(ARMED, 0), c.jump('k1_unit'))
    add([c.either(eq(c.MODE, 0, '!='), eq(c.CLASS, 'class-infantry', '!='),
                  c.obj('hitpoints', '==', 0))], c.jump('k1_unit'))
    add([eq('___ra3___', 2293, '!='), eq('___ra3___', 2306, '!=')],
        put(ARMED, 0), c.jump('k1_unit'))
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


def live_roster(q, *, complete=False):
    """A fresh local-list size, NOT the earlier guard's cached search count."""
    add, no = q.rule, c.jump('retreat')
    add([reject_unless([*scan_identity(), eq(FRESH, 1), eq(ARMED, 0),
                        eq(COVER_DONE, 1), eq('___ra2___', c.MELEE)])], no)
    add([c.either(eq('var93', 5), eq('var122', 4), eq('var122', 5),
                  same('vec223_x', c.ORIGIN, '!='), same('vec223_y', c.ORIGIN+1, '!='))], no)
    add([c.either(eq(ROOM, c.FAR, '!='), eq(FOES, 1, '!='), eq(UNSEEN, 0, '!='),
                  eq(c.HIT, 0, '<='), eq(c.RIDER, 0, '!='), eq(c.BOW, 0, '!='))], no)
    # The first of the four returned values is the actual local list count.
    # Reserve all fields since native writes more than the field we consume.
    add([], put(OBS_STATE, -1), f'(up-get-search-state {OBS_STATE})')
    add([c.either(same(OBS_STATE, c.STATE, '!='), same(OBS_STATE, c.SIZE, '!='),
                  eq(OBS_STATE, 1, '<'), eq(OBS_STATE, CAPACITY, '>'))], no)
    if complete:
        add([same(OBS_STATE, COUNT, '!=')], no)


def count_attackers(q):
    """Add the selected living soldier's attackers. Veto a second one, or an unknown count.

    K1's HIT keeps only the largest single value. That hides -1, and two soldiers with one
    attacker each. Zero is no proof that nobody else is shooting.
    """
    add, no = q.rule, c.jump('retreat')
    alive = c.obj('hitpoints', '!=', 0)
    add([alive, eq(STRUCK, 0, '<')], put(VERDICT, UNCOUNTED), no)
    add([alive], c.op(ATTACKERS, '+', STRUCK, 'g'))
    add([eq(ATTACKERS, 1, '>')], put(VERDICT, SEVERAL), no)


def recheck_roster(q):
    """Read every slot again; only unchanged path receipts authorize hand-back."""
    add, no = q.rule, c.jump('retreat')
    live_roster(q, complete=True)
    add([], copy(AT, COUNT), put(ATTACKERS, 0))
    q.mark('recheck')
    add([eq(AT, 0, '<=')], c.jump('recheck_done'))
    live_roster(q, complete=True)
    add([], c.op(AT, '-', 1), copy(PTR, COUNT), c.op(PTR, '-', 1), c.op(PTR, '-', AT, 'g'),
        c.op(PTR, '+', UIDS[0]), f'(up-get-indirect-goal g: {PTR} {READY})',
        put(SELF, -1), put(WHO, -1), put(STRUCK, -1), f'(up-set-target-object search-local g: {AT})',
        c.get('unique-id', SELF), c.get('player', WHO), c.get('attacker-count', STRUCK))
    # The first pass proved the set was unique; exact slot equality proves the
    # reread has that same complete set. No reordering/replacement is assumed.
    add([c.either(eq(SELF, 0, '<='), same(SELF, READY, '!='), eq(WHO, 'my-player-number', '!='),
                  c.obj('hitpoints', '<', 0))], no)
    count_attackers(q)
    add([], c.op(PTR, '+', XS[0]-UIDS[0]), f'(up-get-indirect-goal g: {PTR} {STEP})')
    add([eq(STEP, 0, '<')], c.jump('recheck'))
    add([], c.op(PTR, '+', CAPACITY), f'(up-get-indirect-goal g: {PTR} {CENTER_DIST})',
        put(KIND, -1), put(SPOT, -1), put(SPOT+1, -1), c.get('class-id', KIND), *c.xy(SPOT))
    add([c.either(eq(KIND, 'class-infantry', '!='), c.obj('hitpoints', '<=', 0),
                  same(SPOT, STEP, '!='), same(SPOT+1, CENTER_DIST, '!='))], no)
    add([], c.jump('recheck'))
    q.mark('recheck_done')


def commit(q):
    add, no = q.rule, c.jump('retreat')
    q.mark('commit')
    add([], put(VERDICT, FAILED))
    add([eq(c.FDIST, CLOSE, '>')], put(VERDICT, BEYOND), no)
    # under-attack is only 0 or 1, so a larger HIT is a real count of attackers.
    add([eq(c.HIT, 1, '>')], put(VERDICT, SEVERAL), no)
    check_foe(q)
    add([], copy(NEED, 'var132'), c.op(NEED, '*', EDGE), put(NEAR, 0), put(COUNT, 0), copy(AT, c.STATE))
    add([], *[put(g, 0) for g in UIDS])
    # Inspect the entire bounded local roster, even after enough apparent
    # support. A later conflicting/stale selection must not get past the gate.
    q.mark('support')
    add([eq(AT, 0, '<=')], c.jump('support_done'))
    live_roster(q)
    add([], c.op(AT, '-', 1), put(SELF, -1), put(WHO, -1), put(KIND, -1),
        put(SPOT, -1), put(SPOT+1, -1), f'(up-set-target-object search-local g: {AT})',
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
    # Every slot gets an explicit non-support receipt before any early skip.
    add([], copy(PTR, COUNT), c.op(PTR, '+', XS[0]-1), put(READY, -1),
        f'(up-set-indirect-goal g: {PTR} g: {READY})')
    add([c.either(eq(KIND, 'class-infantry', '!='), c.obj('hitpoints', '==', 0))], c.jump('support'))
    add([c.negative(SPOT)], no)
    add([], c.distance(SPOT, SEEN_POS, STEP), c.distance(SPOT, c.CENTER, CENTER_DIST))
    add([eq(STEP, SUPPORT, '>')], c.jump('support'))
    add([], c.op(STEP, '/', 100), c.op(STEP, '+', DETOUR), put(WHO, c.FAR),
        f'(up-get-path-distance {TILE} _true {WHO})')
    live_roster(q)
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
    add([], copy(PTR, COUNT), c.op(PTR, '+', XS[0]-1),
        f'(up-set-indirect-goal g: {PTR} g: {SPOT})',
        c.op(PTR, '+', CAPACITY), f'(up-set-indirect-goal g: {PTR} g: {SPOT+1})')
    add([], inc(NEAR), c.jump('support'))
    q.mark('support_done')
    add([c.either(same(NEAR, NEED, '<'), same(COUNT, c.STATE, '!='), same(c.STATE, c.SIZE, '!='),
                  same(SCAN_GROUP, c.GROUP, '!='), same(SCAN_CLOCK, c.CLOCK, '!='),
                  eq('var132', 0, '<='), eq('var132', CAPACITY//EDGE, '>'), eq('var154', CLEAR, '<='))], no)
    add([], copy(STEP, 'var132'), c.op(STEP, '*', EDGE))
    add([same(STEP, NEED, '!=')], no)
    recheck_roster(q)
    # Leave the same verified object selected rather than handing the private
    # native routine a stale support selection from the last roster query.
    check_foe(q)
    live_roster(q, complete=True)
    add([c.either(eq('var132', 0, '<='), eq('var132', CAPACITY//EDGE, '>'),
                  eq('var154', CLEAR, '<='))], no)
    add([], copy(STEP, 'var132'), c.op(STEP, '*', EDGE))
    add([same(STEP, NEED, '!=')], no)
    add([], put(VERDICT, KEPT), c.NATIVE)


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
    reset(q)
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


def wire(raw, *, synthetic=False):
    """Link into a whole K script in memory and check every rule. Never writes a package.

    Only the frozen K script counts as a host. `synthetic` is for public same-shape tests
    and stays marked as such in the receipt.
    """
    proven = link.sha(raw) == json.loads(link.LOCK.read_bytes())['package']['per_sha256']
    _require(proven or synthetic, 'host is not the frozen K script, refusing to link')
    _require(not occupied(raw.decode()), 'candidate goals in use')
    q = program()
    dst = link.patch(raw, program=q)
    info = native_inventory.checked(dst)  # Raises if ANY rule exceeds 32 elements.
    before, after = (link.blocks(text.decode())[1] for text in (raw, dst))
    start, first = q.labels['reset'], c.START
    anchor, added = (teacher_flow.parse(text)[0] for text in (after[1885], ''.join(after[first:])))
    _require(anchor[0][1][-1] == ('up-jump-direct', 'c:', str(start)) and
             added[start+1-first][1][-1] == ('up-jump-direct', 'c:', '1886') and
             before[1886] == after[1886], 'reset does not return to the next native rule')
    _require(all(int(act[-1]) < len(after) for _, actions in added for act in actions
                 if act[:2] == ('up-jump-direct', 'c:')), 'jump outside the script')
    return dst, dict(host='frozen K' if proven else 'synthetic', packaged=False, tested_in_game=False,
                     rules=info['rules'], max_elements=info['max_elements'],
                     anchor_elements=native_inventory.measure(after[1885])['max_elements'])


def evidence():
    def sha(text):
        return sha256(text.encode()).hexdigest()
    old, new = c.program(), program()
    info = native_inventory.checked(new.render().encode())
    return dict(schema=SCHEMA, name=NAME, packaged=False, tested_in_game=False,
                k1_fragment_sha256=sha(old.render()), k1_rules=len(old.rows),
                fragment_sha256=sha(new.render()), rules=len(new.rows),
                reset_sha256=sha('\n'.join((*c.reset(), *receipts()))),
                anchor_elements={size: dict(k1=size+len(c.reset()), in_place=size+len(c.reset())+len(receipts()),
                                            linked=size+1) for size in ANCHOR_SIZES},
                linked_rules=c.START + len(new.rows) + 1,
                direct_orders=info['footprints']['direct_orders'], fragment_max_elements=info['max_elements'],
                goals=[GOALS[0], GOALS[-1]], blocked=list(BLOCKED),
                limits=dict(close=CLOSE, watch=WATCH, clear=CLEAR, support=SUPPORT,
                            detour_tiles=DETOUR, path_pad=PATH_PAD, edge=EDGE, capacity=CAPACITY))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--per', action='store_true', help='print the candidate fragment, not the evidence')
    cli.add_argument('--host', type=Path, metavar='ZIP',
                     help='check the wiring against the private frozen K archive. Writes nothing')
    args = cli.parse_args()
    if args.host:
        files = link.xs_archive.read_zip(args.host.read_bytes(), link.k.NAME)
        result = wire(files[link.k.NAME+'.per'])[1]
    else:
        result = evidence()
    print(program().render() if args.per else json.dumps(result, ensure_ascii=False, indent=2))
