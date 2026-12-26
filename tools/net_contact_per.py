"""Static contact priority for the pinned AB-NetK script. All positions here are 1/100 tile."""

import re

from tools import net_per as p
from tools.audit_ai import TOKENS
from tools.learned_priority import copy
from tools.net_per import eq, same, put, inc

START = 9253  # K's final no-op, relocated after these subroutines.
# Slots 12900..12902 belong to the notice logger. Reserve pairs for every point.
HIT, RAM, TOWER, REACH, DIST, GAP, CLOSE = range(12903, 12910)
FORT, OTHER, POS, VILL_POS, FOE_POS, SPEAR_POS, SKIRM_POS = range(12910, 12924, 2)
SECOND, RADIUS2, VILL, VDIST, FOE, FDIST, SPEARS, SKIRMS = range(12924, 12932)
SDIST, KDIST, SPEAR_GUARD, RIDER, BOW, RANGE, REASON, TARGET = range(12932, 12940)
DEST, SOURCE, ORIGIN, TILE, HOME, TEST = range(12940, 12952, 2)
STATE = 12952  # private up-get-search-state block
COUNT, ID, BASE, TEMP, D, R, SAVED, INDEX, UNTIL, DELTA, LIMIT, READY = range(12960, 12972)
# 12 distinct per-group deadlines (melee 1-6, ranged 1-6), 12 scout slots.
SLOT = 12972
SCOUT, SCOUT_ID = 12984, 12996
STAGE, PATH, SPAN = 12997, 12998, 12999
FAR = 65535
# Opt-in recheck candidate only. Six fields for each of the 12 groups: the ordered
# destination (x, y) and up to four tower IDs in the current recheck chain. No frozen
# package uses this block, and no base has been checked for collisions with it.
ROUTE = 13000
OLD, KNOWN = 13072, tuple(range(13074, 13078))
PTR, EARLY, OTHER_ID = range(13078, 13081)
INCOMPLETE = -2  # OTHER_ID / MEM_SCAN: the scan cannot be represented by two positions/radii.
# The two nearest REMEMBERED (fogged) towers of this scan. A memory is not live activity:
# it never triggers a tactic or an early order, it only rules out destinations.
MEM_ID, MEM_GAP, MEM_REACH, MEM_POS = (13081, 13082), (13083, 13084), (13085, 13086), (13087, 13089)
MEM_SCAN, SINCE, MS, MEM_OLD, TRIED = 13091, 13092, 13093, (13094, 13095), 13096
# Three more fields per group: remembered IDs at issue time, then the chain's first order.
ROUTE_MORE = 13140
ROUTE_GOALS = (*range(ROUTE, TRIED+1), *range(ROUTE_MORE, ROUTE_MORE+3*12))
CHAIN = 2800  # Early orders never hold back normal decisions longer than this after the first one.
SAFE = 50  # Same clearance K1 already requires halfway along a route.
REROUTE = 10  # Not in REASONS: the frozen K1 reader must refuse candidate logs.
RECORDERS = 'abContactRecord', 'abScoutRecord'
ROUTE_RECORDERS = 'abRouteRecord', 'abRouteScoutRecord'  # Candidate records are never K1's.
NATIVE = '(up-jump-direct g: ___ra2___)'
MELEE, RANGED = 1560, 2902
MODE, GROUP, SIZE, CENTER = 'var121', 'var103', 'var104', 'vec223'
UNIT, UPGRADE, CLASS = 'var106', 'var107', 'var108'
NOW, CLOCK = p.NOW, 'timeMilli'
REASONS = {
    1: 'ranged_tower', 2: 'wait_for_siege', 3: 'spear_screen',
    4: 'skirmisher_pressure', 5: 'return_fire', 6: 'exposed_worker',
    7: 'break_contact', 8: 'scout_under_fire', 9: 'hold_edge',
}
# Keep these in the same order as CONTACT_FIELDS in the wire reader.
TRACE = (p.SELF, NOW, 12218, 343, 345, 346, 344, REASON, TOWER, REACH, DIST,
         RAM, SPEARS, SKIRMS, HIT, TARGET, 363, 364, DEST, DEST+1)
# A dedicated scout is outside the native group state machine.
SCOUT_TRACE = (p.SELF, NOW, '0', 16, '-1', '-1', '1', REASON, '-1', '0', '-1',
               '0', '0', '0', HIT, '-1', 84, 85, DEST, DEST+1)
# Candidate records append this evidence (ROUTE_FIELDS in the link module).
ROUTE_TRACE = (*TRACE, OTHER_ID, MEM_SCAN, *MEM_ID, SINCE, MS, UNTIL)
ROUTE_SCOUT_TRACE = (*SCOUT_TRACE, '-1', '0', '-1', '-1', '-1', '-1', UNTIL)
# Goals touched from each literal operand, per the pinned community command reference
# (docs/net-scout-identity.md). Unlisted commands count as SPREAD, its largest value.
SPREAD = 4
WIDTH = {'up-get-point-distance': (2, 2, 1), 'up-get-path-distance': (2, 1, 1),  # by operand
         **dict.fromkeys(('goal', 'set-goal', 'up-modify-goal', 'up-compare-goal', 'up-get-object-data',
                          'up-get-indirect-goal', 'up-set-indirect-goal'), (1,)*4),
         **dict.fromkeys(('up-get-point', 'up-copy-point', 'up-add-point', 'up-bound-point',
                          'up-bound-precise-point', 'up-cross-tiles', 'up-lerp-tiles', 'up-lerp-percent',
                          'up-point-explored', 'up-target-point', 'up-set-target-point'), (2,)*4)}


def op(g, sign, value, kind='c'):
    return f'(up-modify-goal {g} {kind}:{sign} {value})'


def point(dst, src):
    return f'(up-copy-point {dst} {src})'


def xy(dst):
    return (get('precise-x', dst), get('precise-y', dst + 1))


def distance(a, b, g):
    return f'(up-get-point-distance {a} {b} {g})'


def get(field, dest):
    return f'(up-get-object-data object_data-{field} {dest})'


def obj(field, relation, value):
    return f'(up-object-data object_data-{field} c:{relation} {value})'


def either(*facts):
    result, *tail = facts
    for fact in tail:
        gap = '\n        ' if len(result) + len(fact) > 175 else ' '
        result = f'(or {result}{gap}{fact})'
    return result


def jump(name):
    return f'(up-jump-direct c: @{name})'


def valid(pt):
    return [eq(pt, 0, '>='), eq(pt + 1, 0, '>=')]


def negative(pt):
    return either(eq(pt, 0, '<'), eq(pt + 1, 0, '<'))


class Program:
    """Resolve labels only after all branches and absolute native return sites exist."""

    def __init__(self):
        self.labels = {}
        self.rows = []

    def mark(self, name):
        if name in self.labels:
            raise ValueError('duplicate contact label')
        self.labels[name] = START + len(self.rows)

    def rule(self, facts, *actions):
        self.rows.append(p.rule(facts or (p.TRUE,), *actions))

    def scout_inputs(self):
        """What the host's #7393 must read for this program's scout section."""
        return scout_inputs()

    def render(self):
        def address(match):
            key = match[1]
            return str(self.labels[key] if not key.isdecimal() else int(key))
        return re.sub(r'@(\w+)', address, ''.join(self.rows))


def occupied(source, goals):
    """Goals of a private block that a base script may touch through LITERAL operands.

    Includes multi-goal commands that start below the block. Indirect addressing cannot be
    seen here, so an empty result is necessary for linking but no proof of a free block.
    """
    used = {int(n) for n in re.findall(r'(?<![\w.-])\d{5}(?![\w.])', source)}
    forms = []
    for token in TOKENS.findall(source.lower()):
        if token == '(':
            forms.append([])
        elif token == ')':
            forms = forms[:-1]
        else:
            head, *before = (*forms[-1], token) if forms else ('', token)
            if forms:
                forms[-1].append(token)
            if before and token.isascii() and token.isdecimal():
                widths = WIDTH.get(head, ())
                at = len(before) - 1
                used.update(range(int(token), int(token) + (widths[at] if at < len(widths) else SPREAD)))
    return sorted(used & set(goals))


def reset():
    # Executed once at #1885 for every scanned group, even if an enemy list is empty.
    return (put(HIT, 0), put(RAM, 0), put(TOWER, -1), put(REACH, 0), put(DIST, FAR),
            put(GAP, FAR), put(CLOSE, 0), put(SECOND, FAR), put(VILL, -1), put(VDIST, FAR),
            put(FOE, -1), put(FDIST, FAR), put(SPEARS, 0), put(SKIRMS, 0),
            put(SDIST, FAR), put(KDIST, FAR), put(SPEAR_GUARD, 0))


def damage():
    # At #1904 the original loop already has one of our soldiers selected.
    return (get('under-attack', TEMP), op(HIT, 'max', TEMP, 'g'),
            get('attacker-count', TEMP), op(HIT, 'max', TEMP, 'g'))


def fresh_scan():
    return (put(OTHER_ID, -1), put(MEM_SCAN, 0), *[put(g, -1) for g in MEM_ID],
            *[put(g, FAR) for g in MEM_GAP])


def scan_towers(q, recheck=False):
    """Use the existing enemy building scan, before it discounts ungarrisoned towers."""
    add = q.rule
    q.mark('tower')
    add([eq(MODE, 1, '>')], jump(2078))
    if recheck:
        add([either(obj('class-id', '!=', 'class-tower'), obj('hitpoints', '==', 0))], jump(2078))
        # reset() leaves TOWER=-1. The first live tower of a scan, visible or not,
        # initialises the candidate's coverage. TOWER=0: no valid visible tower so far.
        add([eq(TOWER, -1)], put(TOWER, 0), *fresh_scan())
        add([], f'(up-get-point position-curr-object {TILE})')
        add([negative(TILE)], jump('tower_incomplete'))
        add([], *xy(POS), get('unique-id', ID), copy(R, 'varTmp3265'), op(R, '*', 100))
        add([either(eq('varTmp3265', 0, '<='), eq(ID, 0, '<='), same(ID, 'varTmp3264', '!='),
                    obj('hitpoints', '<', 0), negative(POS))], jump('tower_incomplete'))
        # Deduplicate BEFORE ranking. Conflicting observations of the same ID
        # are not reliable evidence on which to overwrite an existing order.
        for uid, pos, radius in ((TOWER, FORT, REACH), (OTHER_ID, OTHER, RADIUS2),
                                 *zip(MEM_ID, MEM_POS, MEM_REACH)):
            add([same(ID, uid), either(same(POS, pos, '!='), same(POS+1, pos+1, '!='),
                                      same(R, radius, '!='))], jump('tower_incomplete'))
            if uid not in MEM_ID:
                add([same(ID, uid)], jump(2078))
        add([f'(not (up-point-explored {TILE} c:== explored-visible))'], jump('tower_memory'))
        # We only have two complete geometries. A third visible tower, even
        # one that won't rank among the closest two, disables early rechecks.
        add([eq(OTHER_ID, 0, '>')], put(OTHER_ID, INCOMPLETE))
    else:
        add([either(obj('class-id', '!=', 'class-tower'), eq('varTmp3265', 0, '<='),
                    eq('varTmp3264', 0, '<='), obj('hitpoints', '<=', 0))], jump(2078))
        add([], *xy(POS), copy(R, 'varTmp3265'), op(R, '*', 100))
        add([negative(POS)], jump(2078))
    add([], distance(CENTER, POS, D), copy(TEMP, D), op(TEMP, '-', R, 'g'))
    add([eq(TEMP, 300, '<=')], inc(CLOSE))
    if recheck:
        add([eq(TEMP, FAR, '>=')], jump('tower_incomplete'))
    add([same(TEMP, SECOND, '>=')], jump(2078))
    if recheck:
        add([same(TEMP, GAP, '>='), eq(OTHER_ID, -1)], copy(OTHER_ID, 'varTmp3264'))
    add([same(TEMP, GAP, '>=')], copy(SECOND, TEMP), point(OTHER, POS),
        copy(RADIUS2, R), jump(2078))
    if recheck:
        add([eq(TOWER, 0, '>'), eq(OTHER_ID, -1)], copy(OTHER_ID, TOWER))
    add([eq(TOWER, 0, '>')], copy(SECOND, GAP), point(OTHER, FORT), copy(RADIUS2, REACH))
    add([], copy(TOWER, 'varTmp3264'), copy(GAP, TEMP), point(FORT, POS),
        copy(REACH, R), copy(DIST, D), jump(2078))
    if recheck:
        # Rank memories apart, so they never displace a visible tower.
        q.mark('tower_memory')
        add([either(*(same(ID, uid) for uid in MEM_ID))], jump(2078))
        add([], distance(CENTER, POS, D), copy(TEMP, D), op(TEMP, '-', R, 'g'))
        add([eq(TEMP, FAR, '>=')], jump('tower_incomplete'))
        add([eq(MEM_ID[1], 0, '>')], put(MEM_SCAN, INCOMPLETE))
        near, far = zip(MEM_ID, MEM_GAP, MEM_REACH, MEM_POS)
        def keep(slot, uid, gap, radius, pos):
            return copy(slot[0], uid), copy(slot[1], gap), copy(slot[2], radius), point(slot[3], pos)
        add([same(TEMP, far[1], '>=')], jump(2078))
        add([same(TEMP, near[1], '>=')], *keep(far, ID, TEMP, R, POS), jump(2078))
        add([], *keep(far, *near), *keep(near, ID, TEMP, R, POS), jump(2078))
        q.mark('tower_incomplete')
        add([], put(OTHER_ID, INCOMPLETE), jump(2078))

    # At #2094 K has saved our roster and emptied the local list. It next runs
    # #2109 (full reset) for these modes. Do not clear the remote list or group 0.
    q.mark('cover')
    add([], put(RIDER, 0), put(BOW, 0))
    add([eq(MODE, 0), either(eq(CLASS, 'class-cavalry'), eq(CLASS, 'class-scout'))],
        put(RIDER, 1))
    add([eq(MODE, 1)], put(BOW, 1))
    add([either(eq(RIDER, 0), eq(GAP, 450, '>'))], jump(2095))
    add([], '(up-reset-filters)',
        *[f'(up-find-local c: {u} c: 40)' for u in
          ('battering-ram', 'capped-ram', 'siege-ram', 'feudal-battering-ram',
           'armored-elephant', 'siege-elephant')],
        f'(up-get-search-state {STATE})', copy(COUNT, STATE))
    q.mark('ram_loop')
    add([eq(COUNT, 0, '<=')], jump('ram_done'))
    add([], op(COUNT, '-', 1), f'(up-set-target-object search-local g: {COUNT})',
        get('target-unique-id', ID))
    add([either(same(ID, TOWER, '!='), obj('action', '!=', 'actionid-attack'),
                obj('hitpoints', '<=', 0))], jump('ram_loop'))
    add([], *xy(POS), distance(POS, FORT, D))
    add([*valid(POS), eq(D, 400, '<=')], put(RAM, 1), jump('ram_done'))
    add([], jump('ram_loop'))
    q.mark('ram_done')
    add([], '(up-reset-search _true _true _false _false)', jump(2095))


def scan_units(q):
    """#2410 is called before (2293) and after (2306) native target filtering."""
    add = q.rule
    q.mark('unit')
    back = jump(9205)  # Continue K's original worker observer, including on early exits.
    add([either(eq(MODE, 1, '>'), obj('hitpoints', '<=', 0))], back)
    add([], get('base-type', BASE), f'(up-get-point position-curr-object {TILE})')
    add([either(negative(TILE), f'(not (up-point-explored {TILE} c:== explored-visible))')], back)
    add([], *xy(POS), get('unique-id', ID), distance(POS, CENTER, D))
    add([either(negative(POS), eq(ID, 0, '<='))], back)
    add([eq('___ra3___', 2306)], jump('filtered'))
    add([eq('___ra3___', 2293, '!=')], back)
    add([eq(RIDER, 1), either(*[eq(BASE, name) for name in
                                ('spearman', 'pikeman', 'halberdier', 'donjon-spearman',
                                 'donjon-pikeman', 'donjon-halberdier')])], jump('spear'))
    add([eq(BOW, 1), either(eq(BASE, 'skirmisher'), eq(BASE, 'elite-skirmisher'),
                                 eq(BASE, 'imperial-skirmisher')),
         eq(D, 850, '<=')], inc(SKIRMS), jump('skirm'))
    add([], back)
    q.mark('skirm')
    add([same(D, KDIST, '<')], copy(KDIST, D), point(SKIRM_POS, POS))
    add([], back)
    q.mark('spear')
    add([eq(TOWER, 0, '>')], distance(POS, FORT, TEMP))
    add([eq(TOWER, 0, '>'), eq(TEMP, 600, '<=')], put(SPEAR_GUARD, 1))
    add([eq(D, 650, '<=')], inc(SPEARS))
    add([same(D, SDIST, '<')], copy(SDIST, D), point(SPEAR_POS, POS))
    add([], back)
    q.mark('filtered')
    add([eq('varTmp3356', 'class-villager'), same(D, VDIST, '<')],
        copy(VDIST, D), copy(VILL, ID), point(VILL_POS, POS), back)
    # Do not let a generic retaliation order select walls, gates or a building.
    combatants = ('class-archery', 'class-cavalry', 'class-scout', 'class-cavalry-archer',
                  'class-infantry', 'class-siege-weapon', 'class-hand-cannoneer', 'class-monk',
                  'class-spearman', 'class-pikeman', 'class-conquistador', 'class-elephant-archer')
    add([eq(HIT, 0, '>'), same(D, FDIST, '<'),
         either(*(eq('varTmp3356', c) for c in combatants))],
        copy(FDIST, D), copy(FOE, ID), point(FOE_POS, POS))
    add([], back)


def leave(pos, gap):
    return (point(SOURCE, pos), copy(DELTA, gap), op(DELTA, '-', 350),
            op(DELTA, 'min', -250), op(DELTA, 'max', -1500))


def engage(q, recheck=False):
    """Run at #2480 after native lure processing. Return normally on every pass-through."""
    add = q.rule
    q.mark('guard')
    add([eq('___ra2___', MELEE, '!='), eq('___ra2___', RANGED, '!=')], NATIVE)
    add([either(eq(GROUP, 1, '<'), eq(GROUP, 6, '>'), eq(SIZE, 1, '<'),
                eq('vec223_x', 0, '<'), eq('vec223_y', 0, '<'))], NATIVE)
    add([eq(MODE, 0, '!='), eq(MODE, 1, '!=')], NATIVE)
    add([], f'(up-get-search-state {STATE})', put(REASON, 0), put(TARGET, -1),
        point(ORIGIN, CENTER), copy(RANGE, 'var110'), op(RANGE, '*', 100),
        op(RANGE, 'max', 175), copy(INDEX, MODE), op(INDEX, '*', 6),
        op(INDEX, '+', GROUP, 'g'), op(INDEX, '+', SLOT - 1),
        f'(up-get-indirect-goal g: {INDEX} {UNTIL})')
    add([eq(STATE, 0, '<=')], NATIVE)
    # Re-entry is suppressed only after we actually sent an escape order. Slots are
    # indexed by the original AI's group numbers, not player count or player IDs.
    if recheck:
        add([], put(EARLY, 0), put(TRIED, 0), copy(SINCE, CLOCK), copy(MS, CLOCK))
        add([eq(TOWER, -1)], *fresh_scan())  # No live tower scanned since the group reset.
    add([same(UNTIL, CLOCK, '>')], jump('recheck' if recheck else 'finish'))
    add([eq(BOW, 1), eq(GAP, 150, '<=')], put(REASON, 1), jump('leave_tower'))
    add([eq(BOW, 1), eq(GAP, 300, '<='), either(eq(SKIRMS, 0, '>'), eq(HIT, 0, '>'))],
        put(REASON, 1), jump('leave_tower'))
    add([eq(RIDER, 1), eq(GAP, 250, '<='),
         either(eq(SPEAR_GUARD, 1), eq(SPEARS, 0, '>'))],
        put(REASON, 3), jump('leave_tower'))
    add([eq(RIDER, 1), eq(GAP, 250, '<='),
         either(eq(RAM, 0), eq(CLOSE, 1, '>'))],
        put(REASON, 2), jump('leave_tower'))
    # Keep normal micro after a supported breach. A nearby ram merely walking
    # past, or hitting a different building, never grants cover.
    add([eq(RIDER, 1), eq(GAP, 250, '<=')], NATIVE)
    add([], copy(TEMP, SPEARS), op(TEMP, '*', 3))
    add([eq(RIDER, 1), eq(SDIST, 400, '<='),
         either(eq(HIT, 0, '>'), same(TEMP, SIZE, '>='))],
        put(REASON, 3), point(SOURCE, SPEAR_POS), put(DELTA, -450), jump('escape'))
    add([], copy(TEMP, SKIRMS), op(TEMP, '*', 3))
    add([eq(BOW, 1), eq(KDIST, 750, '<='), eq(HIT, 0, '>'), same(TEMP, SIZE, '>=')],
        put(REASON, 4), point(SOURCE, SKIRM_POS), put(DELTA, -350), jump('escape'))
    # Native retreat and fire phases must not be interrupted by opportunistic raids.
    add([either(eq('var93', 5), eq('var122', 4), eq('var122', 5))], NATIVE)
    add([eq(HIT, 0, '>'), eq(FOE, 0, '>'), same(FDIST, RANGE, '<=')],
        put(REASON, 5), copy(TARGET, FOE), point(DEST, FOE_POS), jump('attack'))
    # A closing cavalry group can be in a winning open-field charge just outside
    # melee reach. Keep K's approach when it has a numerical edge and a clear lane.
    add([eq(HIT, 0, '>'), eq(RIDER, 1), eq(FOE, 0, '>'), eq(FDIST, 650, '<='),
         eq(SPEARS, 0), eq(GAP, 300, '>'), eq('var154', 300, '>'),
         eq('var132', 0, '>'), same(SIZE, 'var132', '>')], NATIVE)
    add([eq(HIT, 0, '>')], put(REASON, 7), jump('home'))
    # Only workers that survived the original danger filter, in reach, without
    # a military escort. Never substitute a blind move toward an old worker tile.
    add([eq(VILL, 0, '>'), eq('var132', 0), same(VDIST, RANGE, '<='),
         eq(GAP, 300, '>'), eq('var154', 300, '>')],
        put(REASON, 6), copy(TARGET, VILL), point(DEST, VILL_POS), jump('attack'))
    add([], NATIVE)

    q.mark('attack')
    # Re-select by id and verify identity. A failed up-set-target-by-id leaves
    # the previous object selected. Never issue a right-click on that object.
    add([], f'(up-set-target-by-id g: {TARGET})', get('unique-id', ID),
        get('player', TEMP), f'(up-get-point position-curr-object {TILE})')
    add([either(same(ID, TARGET, '!='), obj('hitpoints', '<=', 0), negative(TILE),
                eq(TEMP, 1, '<'), eq(TEMP, 8, '>'),
                f'(not (up-point-explored {TILE} c:== explored-visible))')], jump('invalid'))
    add([], op(SAVED, '=', 'sn-focus-player', 's'),
        f'(up-modify-sn sn-focus-player g:= {TEMP})', put(READY, 0))
    add(['(player-valid focus)', '(stance-toward focus diplomacy_stance-enemy)'], put(READY, 1))
    add([], f'(up-modify-sn sn-focus-player g:= {SAVED})')
    add([eq(READY, 0)], jump('invalid'))
    add([eq(REASON, 6), obj('class-id', '!=', 'class-villager')], jump('invalid'))
    # Avoid chasing a target just around the edge of a tower.
    add([eq(TOWER, 0, '>')], distance(FORT, DEST, D), op(D, '-', REACH, 'g'))
    add([eq(TOWER, 0, '>'), eq(D, 100, '<=')], jump('invalid'))
    add([eq(SECOND, FAR, '<')], distance(OTHER, DEST, D), op(D, '-', RADIUS2, 'g'))
    add([eq(SECOND, FAR, '<'), eq(D, 100, '<=')], jump('invalid'))
    if recheck:
        for gap, pos, radius in zip(MEM_GAP, MEM_POS, MEM_REACH):
            add([eq(gap, FAR, '<')], distance(pos, DEST, D), op(D, '-', radius, 'g'))
            add([eq(gap, FAR, '<'), eq(D, 100, '<=')], jump('invalid'))
    # Do not restart the wind-up of units already attacking this target.
    add([], f'(up-remove-objects search-local object_data-target-unique-id g:== {TARGET})',
        f'(up-get-search-state {STATE})')
    add([eq(STATE, 0, '<=')], jump('finish'))
    add([], f'(up-set-target-by-id g: {TARGET})', get('unique-id', ID))
    add([same(ID, TARGET, '==')], '(up-target-objects _true action-default formation-ignore stance-stand-ground)',
        record(recheck), jump('finish'))
    add([], jump('finish'))
    q.mark('invalid')
    add([eq(HIT, 0, '>')], put(REASON, 7), put(TARGET, -1), jump('home'))
    add([], NATIVE)


def record(recheck, scout=False):
    return f'(xs-script-call "{(ROUTE_RECORDERS if recheck else RECORDERS)[scout]}")'


def slots():
    """Point PTR at this group's first ROUTE field."""
    return copy(PTR, INDEX), op(PTR, '+', ROUTE - SLOT)


def fields(command, first, more):
    """Visit all nine fields of one group, in both blocks."""
    def visit(goals):
        return [cmd for g in goals for cmd in (command(g), op(PTR, '+', 12))]
    return (*slots(), *visit(first), op(PTR, '+', ROUTE_MORE - ROUTE - 12*len(first)), *visit(more))


def unknown_scan():
    return either(eq(OTHER_ID, INCOMPLETE), eq(MEM_SCAN, INCOMPLETE))


def recheck_route(q):
    """Replace a retreat only with complete (bounded) visible-scan evidence."""
    add = q.rule
    q.mark('recheck')
    add([unknown_scan()], jump('finish'))
    add([], *fields(lambda g: f'(up-get-indirect-goal g: {PTR} {g})',
                    (OLD, OLD+1, *KNOWN), (*MEM_OLD, SINCE)))
    add([negative(OLD)], jump('finish'))  # Hold, or issued with incomplete scan coverage.
    add([same(SINCE, MS, '>')], jump('finish'))  # The clock went back. Its bound is unknown.
    # A tower that shaped this chain but is absent from this scan has no geometry to
    # avoid. The old order may exist because of it, so keep that order.
    for g in (*KNOWN, *MEM_OLD):
        add([eq(g, 0, '>'), *(same(g, uid, '!=') for uid in (TOWER, OTHER_ID, *MEM_ID))], jump('finish'))
    # Revalidate EVERY recorded visible tower, not just the one triggering a recheck.
    for uid, pos in ((TOWER, FORT), (OTHER_ID, OTHER)):
        skip = f'validate_{uid}_done'
        add([eq(uid, 0, '<=')], jump(skip))
        add([], f'(up-set-target-by-id g: {uid})', get('unique-id', ID),
            f'(up-get-point position-curr-object {TILE})', *xy(POS))
        add([either(same(ID, uid, '!='), obj('class-id', '!=', 'class-tower'),
                    obj('hitpoints', '<=', 0), negative(TILE), same(POS, pos, '!='),
                    same(POS+1, pos+1, '!='),
                    f'(not (up-point-explored {TILE} c:== explored-visible))')], jump('finish'))
        q.mark(skip)
    add([], point(TEST, ORIGIN), f'(up-add-point {TEST} {OLD} c: 1)',
        op(TEST, '/', 2), op(TEST+1, '/', 2))
    for uid, gap, pos, radius in ((TOWER, GAP, FORT, REACH), (OTHER_ID, SECOND, OTHER, RADIUS2)):
        skip = f'skip_{uid}'
        add([either(eq(uid, 0, '<='), *(same(uid, g) for g in KNOWN))], jump(skip))
        add([], point(SOURCE, pos), copy(DELTA, gap), distance(OLD, pos, D), op(D, '-', radius, 'g'))
        add([eq(D, SAFE, '<=')], jump('reroute'))
        add([], distance(TEST, pos, D), op(D, '-', radius, 'g'),
            copy(LIMIT, gap), op(LIMIT, 'min', SAFE))
        add([same(D, LIMIT, '<')], jump('reroute'))
        q.mark(skip)
    add([], jump('finish'))
    q.mark('reroute')
    # Retain every ID already considered in this recheck chain. If the bounded
    # history fills up, stop rather than forget a tower and later call it new.
    # These scratch updates only persist if an actual replacement is issued.
    for uid in (TOWER, OTHER_ID):
        skip = f'known_{uid}_done'
        add([either(eq(uid, 0, '<='), *(same(uid, g) for g in KNOWN))], jump(skip))
        for g in KNOWN:
            add([eq(g, 0, '<=')], copy(g, uid), jump(skip))
        add([], jump('finish'))
        q.mark(skip)
    add([], put(EARLY, 1), put(REASON, REROUTE), op(DELTA, '-', 350),
        op(DELTA, 'min', -250), op(DELTA, 'max', -1500), jump('escape'))

    # Between an old and a new tower every angle above can fail. Try straight out
    # sideways. If that fails too, leave the old order and its deadline alone.
    q.mark('aside')
    add([], distance(ORIGIN, SOURCE, TEMP), op(STAGE, 'max', 3), inc(STAGE), point(DEST, ORIGIN))
    add([either(eq(TEMP, 0, '<='), eq(STAGE, 5, '>'))], jump('finish'))
    add([eq(STAGE, 4)], f'(up-cross-tiles {DEST} {SOURCE} c: 700)')
    add([eq(STAGE, 5)], f'(up-cross-tiles {DEST} {SOURCE} c: -700)')
    add([], f'(up-bound-precise-point {DEST} _true c: 100)', jump('test_destination'))

    q.mark('remember')
    # Never infer novelty later from a scan that was incomplete at issue time.
    add([unknown_scan()], *slots(), f'(up-set-indirect-goal g: {PTR} c: -1)', jump('finish'))
    add([eq(EARLY, 1)], jump('save_route'))
    add([], copy(KNOWN[0], TOWER), copy(KNOWN[1], OTHER_ID), put(KNOWN[2], -1), put(KNOWN[3], -1))
    q.mark('save_route')
    add([], *fields(lambda g: f'(up-set-indirect-goal g: {PTR} g: {g})',
                    (DEST, DEST+1, *KNOWN), (*MEM_ID, SINCE)), jump('finish'))


def recheck_geometry(q, gap, pos, radius, *, memory=False):
    """Conservative straight-segment clearance, not a prediction of the engine path.

    A visible tower must be cleared. A remembered one may not be exposed any deeper than
    by the order being replaced, and not at all if that order was clear of it.
    """
    add = q.rule
    done = f'geometry_{gap}_done'
    add([either(eq(EARLY, 0), eq(gap, FAR, '>='))], jump(done))
    add([], distance(DEST, pos, D), op(D, '-', radius, 'g'))
    if memory:
        add([], distance(OLD, pos, LIMIT), op(LIMIT, '-', radius, 'g'), op(LIMIT, 'min', SAFE))
        add([same(D, LIMIT, '<')], jump('reject'))
    else:
        add([eq(D, SAFE, '<=')], jump('reject'))
    # No worse midpoint than the old route, up to the safe clearance. Together
    # with the endpoint and the unsafe trigger this gives a strict improvement
    # for at least the newly observed tower.
    add([], point(POS, ORIGIN), f'(up-add-point {POS} {OLD} c: 1)',
        op(POS, '/', 2), op(POS+1, '/', 2), distance(POS, pos, LIMIT),
        op(LIMIT, '-', radius, 'g'), op(LIMIT, 'min', SAFE),
        distance(TEST, pos, D), op(D, '-', radius, 'g'))
    add([same(D, LIMIT, '<')], jump('reject'))
    # Prove that the straight segment also cannot dip into a larger exposure
    # between samples. Moving away monotonically is sufficient: the dot product
    # of (origin - tower) and (dest - origin) is nonnegative. Bound both factors
    # before multiplying so signed 32-bit goal arithmetic cannot overflow.
    add([], point(POS, ORIGIN), op(POS, '-', pos, 'g'), op(POS+1, '-', pos+1, 'g'),
        copy(TEMP, DEST), op(TEMP, '-', ORIGIN, 'g'), copy(D, DEST+1), op(D, '-', ORIGIN+1, 'g'))
    add([either(*(eq(g, n, rel) for g, bound in ((POS, 100000), (POS+1, 100000),
                                                (TEMP, 2500), (D, 2500))
                 for n, rel in ((-bound, '<'), (bound, '>'))))], jump('reject'))
    add([], op(POS, '*', TEMP, 'g'), op(POS+1, '*', D, 'g'), op(POS, '+', POS+1, 'g'))
    add([eq(POS, 0, '>=')], jump(done))
    # Otherwise accept only if the WHOLE segment can be proved outside SAFE:
    # any point is within span/4 of one of start/mid/end. Reserve two hundredths
    # for integer rounding of the midpoint, span and measured distances.
    add([], copy(LIMIT, SPAN), op(LIMIT, '+', 3), op(LIMIT, '/', 4), op(LIMIT, '+', SAFE+2))
    for pt in (ORIGIN, TEST, DEST):
        add([], distance(pt, pos, D), op(D, '-', radius, 'g'))
        add([same(D, LIMIT, '<')], jump('reject'))
    q.mark(done)


def escape(q, recheck=False):
    add = q.rule
    q.mark('leave_tower')
    # Move outward until the group has roughly 3.5 tiles of clearance.
    add([], *leave(FORT, GAP))
    q.mark('escape')
    add([], distance(ORIGIN, SOURCE, TEMP))
    add([eq(TEMP, 0, '<=')], jump('home'))
    add([], put(STAGE, 0))
    # When screening a tower, prefer a lateral angle over retracing the approach.
    # Inside the firing circle, take the shortest exit first.
    add([eq(REASON, 2), eq(GAP, 0, '>=')], put(STAGE, 1))
    q.mark('offset')
    add([], point(DEST, ORIGIN), f'(up-lerp-tiles {DEST} {SOURCE} g: {DELTA})')
    add([eq(STAGE, 1)], f'(up-cross-tiles {DEST} {SOURCE} c: 450)')
    add([eq(STAGE, 2)], f'(up-cross-tiles {DEST} {SOURCE} c: -450)')
    add([], f'(up-bound-precise-point {DEST} _true c: 100)',
        distance(ORIGIN, SOURCE, TEMP), distance(DEST, SOURCE, D))
    add([same(D, TEMP, '<=')], jump('reject'))
    add([], jump('test_destination'))
    q.mark('home')
    add([either(eq('vec22_x', 0, '<'), eq('vec22_y', 0, '<'))], jump('hold'))
    add([], point(HOME, 'vec22'), op(HOME, '*', 100), op(HOME+1, '*', 100),
        distance(ORIGIN, HOME, TEMP), op(TEMP, 'min', 600))
    add([eq(TEMP, 100, '<')], jump('hold'))
    add([], point(DEST, ORIGIN), f'(up-lerp-tiles {DEST} {HOME} g: {TEMP})',
        f'(up-bound-precise-point {DEST} _true c: 100)', put(STAGE, 3))
    q.mark('test_destination')
    add([negative(DEST)], jump('reject'))
    add([], point(TEST, ORIGIN), f'(up-add-point {TEST} {DEST} c: 1)',
        op(TEST, '/', 2), op(TEST+1, '/', 2), distance(DEST, ORIGIN, SPAN))
    add([eq(SPAN, 75, '<')], jump('reject'))
    # Check the midpoint too. These are geometric samples, not the engine's path.
    towers = ((GAP, FORT, REACH), (SECOND, OTHER, RADIUS2))
    for gap, pos, radius in (*towers, *(zip(MEM_GAP, MEM_POS, MEM_REACH) if recheck else ())):
        add([eq(gap, FAR, '<')], distance(DEST, pos, D), op(D, '-', radius, 'g'),
            copy(LIMIT, gap), op(LIMIT, 'min', 200))
        add([eq(gap, FAR, '<'), same(D, LIMIT, '<=')], jump('reject'))
        add([eq(gap, FAR, '<')], distance(TEST, pos, D), op(D, '-', radius, 'g'),
            op(LIMIT, 'min', 50))
        add([eq(gap, FAR, '<'), same(D, LIMIT, '<')], jump('reject'))
        if recheck:
            recheck_geometry(q, gap, pos, radius, memory=gap in MEM_GAP)
    # Path distances are measured in tiles from the selected soldier. Reject
    # unreachable destinations and excessive detours before moving the group.
    add([], point(TILE, DEST), op(TILE, '/', 100), op(TILE+1, '/', 100),
        '(up-set-target-object search-local c: 0)', put(PATH, FAR),
        f'(up-get-path-distance {TILE} _true {PATH})', copy(LIMIT, SPAN),
        op(LIMIT, '/', 100), op(LIMIT, '*', 2), op(LIMIT, '+', 5))
    add([either(eq(PATH, 0, '<'), same(PATH, LIMIT, '>'))], jump('reject'))
    deadline = (copy(UNTIL, CLOCK), op(UNTIL, '+', 1400))
    if recheck:
        # SINCE is this order's own time, or the first order's time in a recheck chain.
        add([], *deadline, copy(LIMIT, SINCE), op(LIMIT, '+', CHAIN), op(UNTIL, 'min', LIMIT, 'g'))
        deadline = ()
    add([], op(SAVED, '=', 'sn-target-point-adjustment', 's'),
        '(up-modify-sn sn-target-point-adjustment c:= 6)',
        f'(up-target-point {DEST} action-move formation-line stance-no-attack)',
        f'(up-modify-sn sn-target-point-adjustment g:= {SAVED})', *deadline,
        f'(up-set-indirect-goal g: {INDEX} g: {UNTIL})', record(recheck), jump('remember' if recheck else 'finish'))
    q.mark('reject')
    add([eq(STAGE, 2, '<')], inc(STAGE), jump('offset'))
    add([eq(STAGE, 2)], jump('home'))
    q.mark('hold')
    forget = ()
    if recheck:
        add([eq(EARLY, 1)], jump('aside'))
        # A live threat already decided this retreat, and every direction above failed. Before
        # halting there, try once to leave a remembered tower that K1 would have left by now.
        add([eq(TRIED, 0), either(eq(BOW, 1), eq(RIDER, 1)), eq(MEM_GAP[0], 300, '<=')],
            put(TRIED, 1), *leave(MEM_POS[0], MEM_GAP[0]), jump('escape'))
        forget = (*slots(), f'(up-set-indirect-goal g: {PTR} c: -1)')
    add([], put(REASON, 9), point(DEST, ORIGIN),
        '(up-target-point 0 action-stop formation-ignore stance-stand-ground)',
        copy(UNTIL, CLOCK), op(UNTIL, '+', 650),
        f'(up-set-indirect-goal g: {INDEX} g: {UNTIL})', *forget,
        record(recheck), jump('finish'))
    q.mark('finish')
    # Both paths have already unpacked state in #1879 and must repack it once.
    add([eq(MODE, 1)], jump(3029))
    add([], jump(1873))


def scout_inputs():
    # Read while #7393 still has the scout selected, before its TC search.
    return (get('unique-id', SCOUT_ID), get('under-attack', HIT),
            get('attacker-count', TEMP), op(HIT, 'max', TEMP, 'g'),
            get('action', BASE), get('target-class-id', ID))


def scout(q, recheck=False):
    add = q.rule
    q.mark('scout')
    add([either(same(SCOUT_ID, 'var72', '!='), eq('var72', 0, '<='),
                eq('varTmp2888', 'my-player-number', '!='), eq('var5152', 0, '<'),
                eq('var5152', 12, '>='))], jump(7394))
    add([either(*(eq('varTmp2882', c) for c in
                 ('class-cavalry', 'class-scout', 'class-archery', 'class-infantry',
                  'class-cavalry-archer')))], jump('scout_unit'))
    add([], jump(7394))
    q.mark('scout_unit')
    add([], copy(INDEX, 'var5152'), op(INDEX, '+', SCOUT), f'(up-get-indirect-goal g: {INDEX} {UNTIL})')
    add([same(UNTIL, CLOCK, '>')], jump(7630))
    add([eq(HIT, 0, '>')], jump('scout_break'))
    # Let a scout already in melee with a villager finish the attack.
    add([eq(BASE, 'actionid-attack'), eq(ID, 'class-villager')], jump(7630))
    add([], jump(7394))
    q.mark('scout_break')
    add([either(eq('vec22_x', 0, '<'), eq('vec22_y', 0, '<'),
                eq('vec2Tmp317_x', 0, '<'), eq('vec2Tmp317_y', 0, '<'))], jump(7630))
    add([], point(DEST, 'vec2Tmp317'), point(HOME, 'vec22'),
        op(HOME, '*', 100), op(HOME+1, '*', 100), distance(DEST, HOME, TEMP), op(TEMP, 'min', 650))
    add([eq(TEMP, 100, '<')], jump(7630))
    add([], f'(up-lerp-tiles {DEST} {HOME} g: {TEMP})',
        f'(up-bound-precise-point {DEST} _true c: 100)',
        '(up-reset-search _true _true _false _false)', '(up-add-object-by-id search-local g: var72)',
        f'(up-get-search-state {STATE})')
    add([eq(STATE, 1, '!=')], jump(7630))
    add([], op(SAVED, '=', 'sn-target-point-adjustment', 's'),
        '(up-modify-sn sn-target-point-adjustment c:= 6)',
        f'(up-target-point {DEST} action-move formation-ignore stance-no-attack)',
        f'(up-modify-sn sn-target-point-adjustment g:= {SAVED})',
        copy(UNTIL, CLOCK), op(UNTIL, '+', 2000),
        f'(up-set-indirect-goal g: {INDEX} g: {UNTIL})',
        put(REASON, 8), record(recheck, scout=True), jump(7630))


def program(*, recheck=False):
    """The default is frozen K1. recheck=True is an unpackaged experiment (docs/net-route-recheck.md)."""
    q = Program()
    scan_towers(q, recheck)
    scan_units(q)
    engage(q, recheck)
    escape(q, recheck)
    if recheck:
        recheck_route(q)
    scout(q, recheck)
    return q
