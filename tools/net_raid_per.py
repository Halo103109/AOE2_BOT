"""AB-NetF. Log visible encounters and native DUC train actions without issuing any."""
from hashlib import sha256
import json
import re

from tools import learned_priority as q, net_emit, net_fire_per as f, net_per as p
from tools import net_raid_xs as xs, net_range as r, net_shadow as s
from tools.net_divider import chunks

IDENTITY = ('AB-NetF', '0.6.9', 'AOE2_BOT-Net-069')
ALIGNED = ('AB-NetG', '0.6.9b', 'AOE2_BOT-Net-069b')
VERSION = '761788f7cf6d14a8954fc50bc43f1033c92fb74aa305ca0625d78aa2f6d9af55'
PROBE = (8, 0, 0, 0, 1, 5, 0, 9, 6, 6, 3, 2)
CALL = '(xs-script-call "abRaid")'
KIND, HEALTH, WORKERS, NEAR, TO_FORT, OK, DIAG, PAIR = range(12317, 12325)
WX, WY, TX, TY, AX, AY, DIST = range(12325, 12332)
FX, FY = 12332, 12333
EVENTS, DECISIONS, TARGETS, ORDERS = COUNTERS = tuple(range(12334, 12338))
RETURN, QLEN, SITE4, SITE7, CAN4, CAN7, FOOD, WOOD, GOLD = range(12338, 12347)
ACTIVE, STATE, ORIGINAL, ROW, KNOWN = range(12347, 12352)
W_TILE_X, W_TILE_Y, WITH, ALT4, ALT7, FOOD_GATE, WOOD_GATE = range(12352, 12359)
TILE = f'(up-get-point position-curr-object {TX})'
# #2426 reuses the native Y coordinate as a threshold after setting the reference
# point. Read the selected object before the original action list runs.
CAPTURE = '\r\n\t\t'.join((TILE, p.put(FX, -1), p.put(FY, -1),
                         f'(up-get-object-data object_data-precise-x {FX})',
                         f'(up-get-object-data object_data-precise-y {FY})'))
VISIBLE = f'(up-point-explored {TX} c:== explored-visible)'
TRACE = (p.SELF, p.NOW, KIND, f.SERIAL, 343, 344, f.MAJORITY, 345, 346, f.FORT, f.REACH,
         f.DISTANCE, f.CREW, 405, 407, 374, WORKERS, NEAR, TO_FORT, 363, 364, 15950, 15951,
         WX, WY, xs.ACK, *xs.INPUTS, *xs.SCORES, *COUNTERS)
ORDER = (p.SELF, p.NOW, p.CALLS, ACTIVE, RETURN, r.ARG, ROW, ORIGINAL, STATE, QLEN,
         SITE4, SITE7, CAN4, CAN7, FOOD, WOOD, GOLD, p.INPUTS[6], p.INPUTS[7],
         p.INPUTS[2], p.INPUTS[3], ORDERS)
ALIGNED_TRACE = (*TRACE[:21], FX, FY, *TRACE[23:], TX, TY, KNOWN, 15951, W_TILE_X, W_TILE_Y)
ALIGNED_ORDER = (*ORDER, FOOD_GATE, WOOD_GATE, ALT4, ALT7, 8, WITH)
HASHES = {
    708: 'c4593495adc0e67a2502facd468605c9c67105cd40f95317ff0ea1009883f34f',
    711: '7475f249e1cf7e31408fa7f30dd09e43b4fdd97ef103053ab36360d4a20d0d78',
    2408: 'af49d0167c2a4b84924cb16f1d100c2f5d0e72b503d0e3fd1a1b5f513852823c',
    2410: '20e3501910ab541521c54a986c8183acf951ce8692b25420c1fe54f0e3ccaa60',
}
SYMBOLS = {'varTmp3356': 15944, '___ra3___': 4, 'class-villager': 904, 'position-curr-object': 12,
           'explored-visible': 15, 'object_data-train-queue-length': 31,
           'object_data-precise-x': 38, 'object_data-precise-y': 39, 'object_data-hitpoints': 10}


def read(path, receipt):
    record = json.loads(receipt.read_bytes())
    blob = path.read_bytes()
    if (record['mode'] != 'observe' or record['job'] != VERSION or not record['test']['eligible']
            or sha256(blob).hexdigest() != record['files']['model.json']):
        raise ValueError('unexpected pursuit model')
    model = json.loads(blob)
    if (net_emit.validate(model) != (12, 32) or xs.decode(xs.render(model)) != model
            or any(model['b2'][2:]) or any(map(any, model['w2'][2:]))):
        raise ValueError('pursuit network layout mismatch')
    return model


def logger(*, aligned=False):
    if aligned:
        return (p.logger(head=69031601, foot=69031602, trace=ALIGNED_TRACE, name='abRaidRecord') + '\n'
                + p.logger(head=69031701, foot=69031702, trace=ALIGNED_ORDER, name='abOrderRecord'))
    return (p.logger(head=69021601, foot=69021602, trace=TRACE, name='abRaidRecord') + '\n'
            + p.logger(head=69021701, foot=69021702, trace=ORDER, name='abOrderRecord'))


def log(kind):
    return p.put(KIND, kind), '(xs-script-call "abRaidRecord")'


def probe(model):
    y = net_emit.score(model, PROBE)
    return [
        p.rule([p.TRUE], *[p.put(g, 0) for g in (*COUNTERS, HEALTH, DIAG, PAIR)]),
        p.rule([p.TRUE], *[p.put(g, v) for g, v in zip(xs.INPUTS, PROBE, strict=True)],
               p.put(xs.ACK, 1), CALL),
        p.rule([p.eq(xs.ACK, 2), *[p.eq(g, v) for g, v in zip(xs.SCORES, y, strict=True)]],
               p.put(HEALTH, 1)),
        p.rule([p.TRUE], *log(0)),
    ]


def before(return_address, *, aligned=False, observe=()):
    """Snapshot facts at the selected building. Preserve native targets and arguments."""
    rows = [
        p.rule([p.eq(p.HEALTH, 1, '!=')], f.jump(709)),
        p.rule([p.TRUE], q.copy(RETURN, 2), p.put(ACTIVE, 0), p.put(ORIGINAL, -1),
               p.put(ROW, -1), p.put(STATE, 0), p.put(QLEN, -1),
               f'(up-get-object-data object_data-train-queue-length {QLEN})',
               *[p.put(g, 0) for g in (SITE4, SITE7, CAN4, CAN7)]),
        # #6781 now returns via our observation section. Log the original caller.
        p.rule([p.eq(2, return_address)], p.put(RETURN, 6782),
               q.copy(ROW, r.ROW), q.copy(ORIGINAL, r.UNIT)),
        p.rule([p.eq(RETURN, 6782), p.eq(p.ARMED, 1), p.same(ROW, p.FIRST)],
               p.put(ACTIVE, 1), q.copy(STATE, r.ACTION)),
    ]
    for unit, site, can in ((4, SITE4, CAN4), (7, SITE7, CAN7)):
        site_ok, can_ok = q.can_order(unit)
        rows.extend([p.rule([site_ok], p.put(site, 1)), p.rule([can_ok], p.put(can, 1))])
    if aligned:
        # Observe the alternate escrow test without ever using it to allow a command.
        rows.extend([
            p.rule([p.TRUE], p.put(WITH, 'with-escrow'), p.put(ALT4, 0), p.put(ALT7, 0),
                   p.put(FOOD_GATE, 0), p.put(WOOD_GATE, 0)),
            p.rule([r.RESOURCES[0]], p.put(FOOD_GATE, 1)),
            p.rule([r.RESOURCES[1]], p.put(WOOD_GATE, 1)),
            p.rule([f'(up-can-train {WITH} c: 4)'], p.put(ALT4, 1)),
            p.rule([f'(up-can-train {WITH} c: 7)'], p.put(ALT7, 1)),
        ])
    facts = [f'(up-get-fact {s.FACTS[i]} {g})' for i, g in enumerate((FOOD, WOOD, GOLD))]
    if observe:
        if not aligned:
            raise ValueError('early observations require flag telemetry')
        rows.extend([p.rule([p.TRUE], *facts), *observe, p.rule([p.TRUE], f.jump(709))])
    else:
        rows.append(p.rule([p.TRUE], *facts, f.jump(709)))
    return ''.join(rows)


def after():
    return (p.rule([p.eq(p.HEALTH, 1)], p.inc(ORDERS), '(xs-script-call "abOrderRecord")')
            + p.rule([p.TRUE], f.jump(712)))


def target(*, aligned=False):
    """Observe the first native mobile search only. Do not repeat the filtered pass."""
    back = f.jump(2411)
    return ''.join([
        p.rule([p.eq(4, 2293, '!=')], back),
        p.rule([p.eq(15944, 904, '!=')], back),
        p.rule([p.eq(HEALTH, 1, '!=')], back),
        p.rule([p.TRUE], TILE),
        p.rule([f'(not {VISIBLE})'], back),
        p.rule(['(up-object-data object_data-hitpoints c:< 1)'], back),
        p.rule([p.TRUE], p.put(AX, -1), p.put(AY, -1), p.put(DIST, -1),
               f'(up-get-object-data object_data-precise-x {AX})',
               f'(up-get-object-data object_data-precise-y {AY})'),
        p.rule([p.eq(g, 0, '>=') for g in (AX, AY, 363, 364)],
               f'(up-get-point-distance vec223 {AX} {DIST})'),
        p.rule([p.eq(DIST, 0, '<')], back),
        p.rule([p.TRUE], p.inc(WORKERS), p.inc(TARGETS)),
        p.rule([f'(or {p.eq(NEAR, -1)} {p.same(DIST, NEAR, "<")})'],
               q.copy(WX, AX), q.copy(WY, AY), q.copy(NEAR, DIST),
               *([q.copy(W_TILE_X, TX), q.copy(W_TILE_Y, TY)] if aligned else [])),
        p.rule([p.TRUE], back),
    ])


def band(goal, origin, relative):
    return [q.copy(goal, origin), *([f'(up-modify-goal {goal} g:- {f.REACH})'] if relative else []),
            f'(up-modify-goal {goal} c:+ {325 if relative else 25})', *chunks(goal, 50)]


def encounter(*, aligned=False):
    """Score a bounded envelope for diagnosis only. Exact support is checked separately."""
    x = xs.INPUTS
    point = str(FX) if aligned else 'vec2Tmp446'
    valid = p.eq(OK, 1)
    out = [
        p.rule([p.TRUE], p.inc(EVENTS), p.put(OK, 0), p.put(KNOWN, 0),
               p.put(TO_FORT, -1), p.put(xs.ACK, 0)),
        p.rule([VISIBLE], p.put(KNOWN, 1)),
        p.rule([p.eq(KNOWN, 1), p.eq(WORKERS, 1, '>='), p.eq(f.DISTANCE, 0, '>=')],
               f'(up-get-point-distance {WX} {point} {TO_FORT})'),
        p.rule([p.eq(HEALTH, 1), p.eq(KNOWN, 1), p.eq(TO_FORT, 0, '>='),
                p.eq(NEAR, 0, '>='), p.eq(NEAR, 800, '<='), p.eq(f.DISTANCE, 2000, '<='),
                p.eq(TO_FORT, 3000, '<='), p.eq(f.REACH, 400, '>='), p.eq(f.REACH, 1200, '<='),
                p.eq(344, 1, '>='), p.eq(344, 16, '<=')], p.put(OK, 3)),
        p.rule([p.eq(OK, 3), p.eq(407, 0, '>='), p.eq(407, 8, '<='), p.eq(WORKERS, 8, '<='),
                p.eq(f.CREW, 0, '>='), p.eq(f.CREW, 1, '<=')],
               p.put(OK, 1), *[p.put(g, 0) for g in x[:5]]),
        p.rule([p.eq(OK, 3)], p.put(OK, 0)),
    ]
    for i, unit in enumerate((448, 38, 4, 7)):
        out.append(p.rule([valid, p.eq(345, unit)], p.put(x[i], 8)))
    out.append(p.rule([valid, *[p.eq(g, 0) for g in x[:4]]], p.put(OK, 0)))
    for i, fort in enumerate((109, 79, 82), 1):
        out.append(p.rule([valid, p.eq(f.FORT, fort)], p.put(x[4], i)))
    out.extend([
        p.rule([valid], q.copy(x[5], 344), f'(up-modify-goal {x[5]} c:min 15)',
               q.copy(x[6], f.CREW), f'(up-modify-goal {x[6]} c:* 8)',
               q.copy(x[10], 407), q.copy(x[11], WORKERS)),
        p.rule([valid], *band(x[7], f.DISTANCE, True), *band(x[8], NEAR, False)),
        p.rule([valid], *band(x[9], TO_FORT, True), p.put(xs.ACK, 1), CALL),
        p.rule([valid, p.eq(xs.ACK, 2)], p.inc(DECISIONS)),
        p.rule([valid, p.eq(xs.ACK, 2, '!=')], p.put(HEALTH, -1)),
        p.rule([valid], *log(1)),
        p.rule([p.eq(OK, 0), p.eq(WORKERS, 0, '>'), p.same(p.NOW, PAIR, '>=')],
               q.copy(PAIR, p.NOW), f'(up-modify-goal {PAIR} c:+ 5)', p.put(OK, 2)),
        p.rule([p.eq(OK, 0), p.same(p.NOW, DIAG, '>=')], q.copy(DIAG, p.NOW),
               f'(up-modify-goal {DIAG} c:+ 20)', p.put(OK, 2)),
        p.rule([p.eq(OK, 2)], *log(2)),
    ])
    return out


def attach(raw, addresses, reverse=False, *, aligned=False):
    a, b, c = addresses
    hooks = {708: (f.jump(a),), 711: (f.jump(b),),
             2408: (p.put(WORKERS, 0), p.put(NEAR, -1), p.put(WX, -1), p.put(WY, -1)),
             2410: (f.jump(c),)}
    if aligned:
        hooks[2408] += (p.put(W_TILE_X, -1), p.put(W_TILE_Y, -1))
    return f.extend(raw, HASHES, hooks, reverse)


def verify(raw, *, aligned=False):
    if re.search(rb'(?<!\d)123\d\d(?!\d)', raw):
        raise ValueError('private pursuit goal collision')
    symbols = dict(re.findall(rb'\(defconst\s+([\w-]+)\s+(-?\d+)\)', raw))
    required = dict(SYMBOLS)
    if aligned:
        required.update({'_true_': 8, 'with-escrow': 0, 'without-escrow': 1,
                         'vec2Tmp446_y': 15951, 'varTmp3370': 15951})
    for name, value in required.items():
        if symbols.get(name.encode()) != str(value).encode():
            raise ValueError('unknown pursuit symbol ' + name)
