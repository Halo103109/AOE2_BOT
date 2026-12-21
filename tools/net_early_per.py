"""Observe an existing Feudal archer request on the selected production building."""
from hashlib import sha256
import json
import re

from tools import learned_priority as q, net_per as p, net_range as r, net_shadow as s
from tools import net_emit, net_raid_per as order, net_early_xs as xs
from tools.net_divider import chunks
from tools.net_fire_per import jump

VERSION = '5ed43138191b987459df13ef4a0f5465008b6c3b3838f2b6d6044b5598f83b90'
IDENTITY = ('AB-NetH', '0.7.0', 'AOE2_BOT-Net-070')
PROBE = (10, 0, 10, 6, 0, 0, 6, 3, 4, 15, 11, 8)
CALL = '(xs-script-call "abEarly")'
HEAD = 70021601
KIND, HEALTH, SERIAL, PLAYER, ORIGINAL_TARGET, HOSTILE, CIV, MULTIPLE, VALID, RESERVED, ADVICE = range(12417, 12428)
ROSTER = tuple(range(12428, 12434))
WORKERS = tuple(range(12434, 12437))
RAW = (*ROSTER, order.FOOD, order.WOOD, order.GOLD, *WORKERS)
TRACE = (p.SELF, p.NOW, KIND, SERIAL, PLAYER, HOSTILE, CIV, r.RESUME, VALID, RESERVED, ADVICE,
         *RAW, xs.ACK, *xs.INPUTS, *xs.SCORES)
BOUNDS = ((4, 15), (0, 7), (0, 15), (2, 15), (0, 6), (0, 6),
          (25, 160), (26, 150), (45, 180), (2, 18), (4, 19), (1, 11))


def read(path, receipt):
    record = json.loads(receipt.read_bytes())
    blob = path.read_bytes()
    if (record['schema'] != 'ab.early.assessment.v1' or record['mode'] != 'observe'
            or record['steps'] != 2000 or type(record['test']['eligible']) is not bool
            or record['job'] != VERSION or not re.fullmatch('[a-f0-9]{64}', VERSION)
            or sha256(blob).hexdigest() != record['files']['model.json']):
        raise ValueError('unexpected early order study')
    model = json.loads(blob)
    if (net_emit.validate(model) != (12, 32) or xs.decode(xs.render(model)) != model
            or any(model['b2'][:3]) or any(map(any, model['w2'][:3]))):
        raise ValueError('unexpected early network layout')
    return model


def logger():
    return p.logger(head=HEAD, foot=HEAD+1, trace=TRACE, name='abEarlyRecord')


def probe(model):
    y = net_emit.score(model, PROBE)
    return [
        p.rule([p.TRUE], p.put(HEALTH, 0), p.put(KIND, 0), p.put(SERIAL, 0),
               *[p.put(g, v) for g, v in zip(xs.INPUTS, PROBE, strict=True)],
               p.put(xs.ACK, 1), CALL),
        p.rule([p.eq(xs.ACK, 2), *[p.eq(g, v) for g, v in zip(xs.SCORES, y, strict=True)]],
               p.put(HEALTH, 1)),
        p.rule([p.TRUE], '(xs-script-call "abEarlyRecord")'),
    ]


def verify(raw):
    if re.search(rb'(?<!\d)124\d\d(?!\d)', raw):
        raise ValueError('private order observation goal collision')


def observe():
    """Called after reading the actual stock and permissions in rule 708, before DUC."""
    back = jump(709)
    restore = f'(up-modify-sn sn-target-player g:= {ORIGINAL_TARGET})'
    out = [
        p.rule([p.eq(HEALTH, 1, '!=')], back),
        p.rule([p.eq(order.RETURN, 6782, '!=')], back),
        p.rule([p.eq(order.ORIGINAL, 4, '!=')], back),
        p.rule(['(current-age c:< feudal-age)'], back),
        p.rule(['(current-age c:> feudal-age)'], back),
        p.rule([p.TRUE], p.put(KIND, 1), q.copy(SERIAL, order.ORDERS), p.inc(SERIAL),
               p.put(HOSTILE, 0), p.put(CIV, -1), p.put(VALID, 0), p.put(RESERVED, 0), p.put(ADVICE, 0),
               p.put(xs.ACK, 0), f'(up-modify-goal {PLAYER} s:= 363)',
               f'(up-get-fact civilization 0 {CIV})'),
        p.rule([p.TRUE], *[p.put(g, -1) for g in (*ROSTER, *WORKERS)]),
        p.rule([p.eq(PLAYER, 1, '>='), p.eq(PLAYER, 8, '<=')],
               f'(up-modify-goal {ORIGINAL_TARGET} s:= sn-target-player)',
               f'(up-modify-sn sn-target-player g:= {PLAYER})'),
        p.rule([p.eq(PLAYER, 1, '>='), p.eq(PLAYER, 8, '<='),
                '(player-in-game target)', '(stance-toward target diplomacy_stance-enemy)',
                '(players-stance target diplomacy_stance-enemy)'], p.put(HOSTILE, 1)),
        p.rule([p.eq(HOSTILE, 1)],
               *[f'(up-get-player-fact target unit-type-count {line} {g})'
                 for line, g in zip((*p.LINES[2:], p.LINES[1], 'scout-cavalry-line'), ROSTER[2:], strict=True)]),
        p.rule([p.eq(PLAYER, 1, '>='), p.eq(PLAYER, 8, '<=')], restore),
        p.rule([p.TRUE], *[f'(up-get-fact {fact} {g})' for fact, g in
                           zip((*s.FACTS[7:11:2], *s.FACTS[3:6]), (*ROSTER[:2], *WORKERS), strict=True)],
               q.copy(MULTIPLE, ROSTER[1]), f'(up-modify-goal {MULTIPLE} c:* 2)'),
    ]
    # Observe the score even when the order is blocked. Only count advice if
    # *all* mandatory tests pass, including the still unmodified caller.
    out.extend([
        p.rule([p.TRUE], *[q.copy(g, src) for g, src in zip(xs.INPUTS, RAW, strict=True)]),
        p.rule([p.TRUE], *[op for g in xs.INPUTS[:6] for op in chunks(g, 1)]),
        p.rule([p.TRUE], *[op for g, d in zip(xs.INPUTS[6:9], (10, 10, 15), strict=True)
                           for op in chunks(g, d)]),
        p.rule([p.TRUE], *[op for g in xs.INPUTS[9:] for op in chunks(g, 1)]),
        p.rule([p.eq(HOSTILE, 1), p.eq(CIV, 7), p.same(p.NOW, r.RESUME, '>='),
                p.eq(order.ROW, q.TOP), p.eq(r.ARG, 4), p.same(MULTIPLE, ROSTER[0], '<'),
                f'(or {p.eq(ROSTER[4], 0)} {p.eq(ROSTER[5], 0)})',
                f'(or {p.eq(order.FOOD, 75, "<")} {p.eq(order.WOOD, 35, "<")})',
                *[p.eq(g, 1) for g in (order.SITE4, order.SITE7, order.CAN4, order.CAN7)]],
               p.put(VALID, 1)),
    ])
    for g, (lo, hi) in zip(RAW, BOUNDS, strict=True):
        out.append(p.rule([f'(or {p.eq(g, lo, "<")} {p.eq(g, hi, ">")})'], p.put(VALID, 0)))
    out.extend([
        p.rule([p.eq(HOSTILE, 1)], p.put(xs.ACK, 1), CALL),
        p.rule([p.eq(xs.ACK, 1)], p.put(HEALTH, -1)),
        p.rule([p.eq(VALID, 1), p.eq(order.FOOD, 69, '>=')], p.put(RESERVED, 1)),
        p.rule([p.eq(RESERVED, 1), p.eq(xs.ACK, 2), p.eq(xs.SCORES[3], 0, '>')], p.put(ADVICE, 1)),
        p.rule([p.TRUE], '(xs-script-call "abEarlyRecord")'),
    ])
    return out
