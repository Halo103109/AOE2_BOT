"""Ranged pursuit observer. Consume a verified enemy scan and shadow three native checkpoints."""
from hashlib import sha256
import json
import re

from tools import net_arc_xs as xs, net_emit, net_fire_per as fire, net_per as p
from tools import net_raid_per as raid, learned_priority as q
from tools.net_divider import chunks

IDENTITY = ('AB-NetI', '0.7.1', 'AOE2_BOT-Net-071')
VERSION = '58f620738231afee659d50aa0e314bfcc1361c266e5d24d74dfca3401c2d9e7c'
PROBE = (0, 8, 8, 8, 7, 3, 2, 9, 5, 7, 4, 9)
KIND, HEALTH, ALLOW, DECISIONS, SERIAL, GROUP, PHASE, ENTRIES, CHECKS, TIMERS, COUNT = range(12517, 12528)
HEAD = 71021601
TRACE = (p.SELF, p.NOW, KIND, fire.SERIAL, 343, raid.EVENTS, PHASE, 309, 375, ENTRIES, CHECKS, TIMERS,
         DECISIONS, xs.ACK, *xs.INPUTS, *xs.SCORES, 106, 300, 296, 84, 85)
CALL = '(xs-script-call "abArc")'
HASHES = {2436: '04a6e82210c000139380b4ec657cbb51a1ca2188ed2837569c49c65d5bdeab16'}


def verify(raw):
    # Only 12500..12527 are used. The stock script contains the literal 12536.
    if re.search(rb'(?<!\d)125(?:[01]\d|2[0-7])(?!\d)', raw):
        raise ValueError('private arc goal collision')


def read(path, receipt, baseline):
    r = json.loads(receipt.read_bytes())
    b = path.read_bytes()
    if (r['schema'] != 'ab.arc.assessment.v1' or r['mode'] != 'observe' or r['steps'] != 2000
            or type(r['test']['eligible']) is not bool or r['job'] != VERSION
            or not re.fullmatch('[a-f0-9]{64}', VERSION) or r['files']['model.json'] != sha256(b).hexdigest()
            or r['baseline_sha256'] != json.loads(baseline.read_bytes())['files']['model.json']):
        raise ValueError('arc study or baseline mismatch')
    m = json.loads(b)
    if (net_emit.validate(m) != (12, 32) or xs.decode(xs.render(m)) != m
            or any(m['b2'][2:]) or any(map(any, m['w2'][2:]))):
        raise ValueError('unexpected arc model layout')
    return m


def logger():
    return p.logger(head=HEAD, foot=HEAD+1, trace=TRACE, name='abArcRecord')


def log(kind):
    return p.put(KIND, kind), '(xs-script-call "abArcRecord")'


def probe(model):
    expected = net_emit.score(model, PROBE)
    return [p.rule([p.TRUE], *[p.put(g, 0) for g in (HEALTH, PHASE, DECISIONS, ENTRIES, CHECKS, TIMERS)]),
            p.rule([p.TRUE], *[p.put(g, v) for g, v in zip(xs.INPUTS, PROBE, strict=True)],
                   p.put(xs.ACK, 1), CALL),
            p.rule([p.eq(xs.ACK, 2), *[p.eq(g, v) for g, v in zip(xs.SCORES, expected, strict=True)]],
                   p.put(HEALTH, 1)),
            p.rule([p.TRUE], *log(0))]


def relative(g, a, b, offset):
    return (q.copy(g, a), f'(up-modify-goal {g} g:- {b})',
            f'(up-modify-goal {g} c:+ {offset+50})', *chunks(g, 100))


def encounter():
    """After abRaidRecord(1), before diagnostics. No writes to any native or prior observer goal."""
    x = xs.INPUTS
    ok = p.eq(ALLOW, 1)
    a, b, c = fire.DISTANCE, raid.NEAR, raid.TO_FORT
    out = [
        p.rule([p.TRUE], p.put(ALLOW, 0)),
        p.rule([p.eq(HEALTH, 1), p.eq(raid.OK, 1), p.eq(raid.xs.ACK, 2), p.eq(raid.KNOWN, 1),
                p.eq(374, 0, '>='), p.eq(374, 1, '<='), p.same(fire.MAJORITY, 344),
                p.eq(344, 15, '<='), p.eq(a, 350, '>='), p.eq(b, 100, '>=')],
               p.put(ALLOW, 2), q.copy(COUNT, raid.WORKERS), f'(up-modify-goal {COUNT} g:+ 407)'),
        p.rule([p.eq(ALLOW, 2), p.same(COUNT, 405), p.eq(fire.FORT, 109), p.eq(fire.REACH, 600),
                p.eq(c, 200, '>=')], p.put(ALLOW, 3), p.put(x[2], 0)),
    ]
    for reach in (800, 900, 1000):
        out.append(p.rule([p.eq(ALLOW, 2), p.same(COUNT, 405), p.eq(fire.FORT, 79),
                           p.eq(fire.REACH, reach), p.eq(c, 50, '>=')], p.put(ALLOW, 3), p.put(x[2], 8)))
    for line, upgrade in ((4, 4), (7, 7), (4, 24), (7, 6)):
        out.append(p.rule([p.eq(ALLOW, 3), p.eq(345, line), p.eq(346, upgrade),
                           p.eq(b, 695 if line == upgrade else 800, '<=')],
                          p.put(ALLOW, 1), p.put(x[0], 8*int(line == 7)), p.put(x[1], 8*int(line != upgrade))))
    out += [
        p.rule([ok], q.copy(x[3], fire.CREW), f'(up-modify-goal {x[3]} c:* 8)', q.copy(x[4], 344),
               q.copy(x[5], 407), q.copy(x[6], raid.WORKERS), q.copy(x[7], fire.REACH),
               f'(up-modify-goal {x[7]} c:/ 100)'),
        p.rule([ok], *relative(x[8], a, fire.REACH, 500), q.copy(x[9], b),
               f'(up-modify-goal {x[9]} c:+ 25)', *chunks(x[9], 50)),
        p.rule([ok], *relative(x[10], c, fire.REACH, 500)),
        p.rule([ok], *relative(x[11], a, c, 800), p.put(xs.ACK, 1), CALL),
        p.rule([ok, p.eq(xs.ACK, 2)], p.inc(DECISIONS), q.copy(SERIAL, fire.SERIAL), q.copy(GROUP, 343),
               p.put(PHASE, 1)),
        p.rule([ok, p.eq(xs.ACK, 2, '!=')], p.put(HEALTH, -1), p.put(PHASE, 0)),
        p.rule([ok], *log(1)),
    ]
    return out


def phase(k):
    if k not in (2, 3, 4):
        raise ValueError('unknown retreat stage')
    return p.rule([p.eq(PHASE, k-1), p.same(SERIAL, fire.SERIAL), p.same(GROUP, 343)],
                  p.inc((ENTRIES, CHECKS, TIMERS)[k-2]), p.put(PHASE, k), *log(k))


def enter():
    return phase(2) + p.rule([p.TRUE], fire.jump(2437))


def attach(raw, address, reverse):
    return fire.extend(raw, HASHES, {2436: (fire.jump(address),)}, reverse)
