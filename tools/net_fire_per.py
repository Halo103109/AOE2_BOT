"""AB-NetE tactical observer. Only private goals, calls, and absolute returns."""
from hashlib import sha256
import json
import re

from tools import net_fire_wire, net_fire_xs as xs, net_per as p, net_emit
from tools.learned_priority import copy
from tools.net_divider import chunks as divide

IDENTITY = ('AB-NetE', '0.6.8', 'AOE2_BOT-Net-068')
KIND, SERIAL, MAJORITY, FORT, REACH, DISTANCE, CREW, HAVE, HEALTH = range(12217, 12226)
SCANS, MATCHED, SCORED, APPLIED, RETREATED = COUNTERS = tuple(range(12226, 12231))
WORKERS, DELTA, SKIP_TIME, HEART_TIME = range(12231, 12235)
TRACE = (p.SELF, p.NOW, KIND, SERIAL, 343, 344, MAJORITY, 345, 346, FORT, REACH,
         DISTANCE, CREW, 405, 407, 374, xs.ACK, *xs.INPUTS, *xs.SCORES, *COUNTERS)
PROBE = (0, 8, 0, 0, 8, 0, 0, 2, 8, 6, 1, 3)
CALL = '(xs-script-call "abFire")'
HASHES = {
    1885: '44b188f82a6f5a53525f43a8d14fbd6a626f0cfecac94d1c8e0f273ea49511fe',
    1892: '7af4966bf2fe164b0c1d090a26d15474b4e40798f391d7a3ebff7f30c2cc6fdf',
    2426: '4155ca517740f0ea0f4207798136d8de512c76f2f4337a216cf247d4e647af23',
    2465: 'c166a6d5e52ca70b517a2e6b67b36dea87ca60c0cef864e090e0746103092a0a',
    2476: '2047d826fa3c26b23f321ffdf29be6e7c1929ccc15f0f9afc1fa618794e6aefa',
}
SYMBOLS = dict(var103=343, var104=344, var106=345, var107=346, var5258=15890, var121=374,
               var130=405, var132=407, var5345=15901, varTmp3359=15938, varTmp3361=15940,
               varTmp3363=15942, vec223=363, vec2Tmp446=15950, **{'class-tower': 952})


# Additional top-row feasibility marginals. These overlap. They never gate orders.
AVAILABILITY = dict(zip(('site_4', 'site_7', 'can_4', 'can_7', 'ready_4', 'ready_7',
                         'sites', 'can_both', 'reserve', 'pressure', 'both_pressure'),
                        range(12240, 12251), strict=True))


def capacity():
    from tools import net_range as r, learned_priority as q
    site4, can4 = q.can_order(4)
    site7, can7 = q.can_order(7)
    press = [p.eq(p.INPUTS[7], 2, '>='), p.eq(p.INPUTS[2], 4, '>='),
             p.same(r.DOUBLE, p.INPUTS[2], '<')]
    ready = [p.eq(g, 1) for g in p.READY[2:4]]
    flags = [[site4], [site7], [can4], [can7], ready[:1], ready[1:],
             [site4, site7], [can4, can7], r.RESOURCES, press, [*ready, *press]]
    return [p.rule([*r.TOP, *facts], p.inc(g))
            for g, facts in zip(AVAILABILITY.values(), flags, strict=True)]


def read_capacity(values, window):
    counts = {k: values[g - 12000] for k, g in AVAILABILITY.items()}
    top, both = window['top_arch'], window['both']
    if not (all(0 <= c <= top for c in counts.values())
            and window['funds'] <= counts['reserve']
            and window['options'] <= counts['both_pressure'] <= min(counts['pressure'], both)
            and counts['pressure'] <= window['contact']):
        raise ValueError('invalid top-row counts')
    # Both independent training facts are necessary and sufficient at this point.
    for name in ('4', '7'):
        s, c, r = (counts[k + name] for k in ('site_', 'can_', 'ready_'))
        if not (s + c - top <= r <= min(s, c) and both <= r):
            raise ValueError('inconsistent trainability')
    for prefix, key in (('site_', 'sites'), ('can_', 'can_both')):
        s, t = (counts[prefix + k] for k in ('4', '7'))
        if not (max(s + t - top, both) <= counts[key] <= min(s, t)):
            raise ValueError('inconsistent joint trainability')
    return counts


def read(path, receipt):
    record = json.loads(receipt.read_bytes())
    blob = path.read_bytes()
    if (record['mode'] != 'observe' or record['job'] !=
            '07ed4b3f0278a8c7912ef52076ce87a0df1a2733e80e31f2ec76764f68730441'
            or sha256(blob).hexdigest() != record['files']['model.json']):
        raise ValueError('unexpected maneuver model')
    model = json.loads(blob)
    if net_emit.validate(model) != (12, 32) or xs.decode(xs.render(model)) != model:
        raise ValueError('maneuver network layout mismatch')
    return model


def logger():
    return p.logger(head=net_fire_wire.HEAD, foot=net_fire_wire.TAIL,
                    trace=TRACE, name='abFireRecord')


def write(kind):
    return p.put(KIND, kind), '(xs-script-call "abFireRecord")'


def probe(model):
    expected = net_emit.score(model, PROBE)
    return [p.rule([p.TRUE], *[p.put(g, 0) for g in (*COUNTERS, SERIAL, HEALTH, HAVE,
                                                  SKIP_TIME, HEART_TIME)]),
            p.rule([p.TRUE], *[p.put(g, 0) for g in AVAILABILITY.values()]),
            p.rule([p.TRUE], *[p.put(g, v) for g, v in zip(xs.INPUTS, PROBE, strict=True)],
                   p.put(xs.ACK, 1), CALL),
            p.rule([p.eq(xs.ACK, 2),
                    *[p.eq(g, v) for g, v in zip(xs.SCORES, expected, strict=True)]],
                   p.put(HEALTH, 1)),
            p.rule([p.TRUE], *write(0))]


def jump(address):
    return f'(up-jump-direct c: {address})'


def group():
    # Native temporary 15890 holds the largest base-type frequency only here.
    return (p.rule([p.TRUE], copy(MAJORITY, 15890))
            + p.rule([p.eq(HEALTH, 1), p.same(p.NOW, HEART_TIME, '>=')],
                     copy(HEART_TIME, p.NOW), f'(up-modify-goal {HEART_TIME} c:+ 120)',
                     p.put(FORT, 0), *write(4))
            + p.rule([p.TRUE], jump(1893)))


def scan(*, encounter=(), point=15950):
    """The existing enemy-only defense scan chooses the objects, never this hook."""
    ret = jump(2427)
    x = xs.INPUTS
    destination = 'vec2Tmp446' if point == 15950 else str(point)
    rows = [
        p.rule([p.eq(HEALTH, 1, '!=')], ret),
        p.rule([p.TRUE], p.inc(SCANS), p.put(FORT, 0)),
        p.rule([p.eq(15901, 109)], p.put(FORT, 109)),
        p.rule([p.eq(15901, 952), p.eq(15942, 79)], p.put(FORT, 79)),
        p.rule([p.eq(15901, 82)], p.put(FORT, 82)),
        p.rule([p.eq(FORT, 0)], ret),
        p.rule([p.TRUE], p.inc(MATCHED), copy(REACH, 15938), copy(CREW, 15940),
               p.put(DISTANCE, -1), p.put(xs.ACK, 0), copy(WORKERS, 405),
               f'(up-modify-goal {WORKERS} g:- 407)'),
        p.rule([p.eq(i, 0, '>=') for i in (363, 364, point, point + 1)],
               f'(up-get-point-distance vec223 {destination} {DISTANCE})'),
        *encounter,
        p.rule([p.same(p.NOW, SKIP_TIME, '>=')], copy(SKIP_TIME, p.NOW),
               f'(up-modify-goal {SKIP_TIME} c:+ 20)', *write(4)),
        p.rule([p.TRUE], copy(DELTA, DISTANCE), f'(up-modify-goal {DELTA} g:- {REACH})'),
    ]
    for g, lo, hi in ((374, 0, 1), (344, 1, 8), (CREW, 0, 1), (407, 0, 4),
                      (WORKERS, 0, 6), (DELTA, -250, 500)):
        rows.append(p.rule([f'(or {p.eq(g, lo, "<")} {p.eq(g, hi, ">")})'], ret))
    rows.extend([
        p.rule([p.same(MAJORITY, 344, '!=')], ret),
        p.rule([p.same(345, 346, '!=')], ret),
        p.rule([p.eq(FORT, 109), p.eq(REACH, 600, '!=')], ret),
        p.rule([p.eq(FORT, 109, '!='), p.eq(REACH, 800, '!=')], ret),
        p.rule([p.TRUE], *[p.put(g, 0) for g in x[:7]]),
    ])
    for j, unit in enumerate((448, 38, 4, 7)):
        rows.append(p.rule([p.eq(345, unit)], p.put(x[j], 8)))
    rows.append(p.rule([p.eq(g, 0) for g in x[:4]], ret))
    for j, fort in enumerate((109, 79, 82), 4):
        rows.append(p.rule([p.eq(FORT, fort)], p.put(x[j], 8)))
    rows += [
        p.rule([p.TRUE], copy(x[7], 344), copy(x[8], CREW), f'(up-modify-goal {x[8]} c:* 8)',
               copy(x[9], DELTA), f'(up-modify-goal {x[9]} c:+ 275)', *divide(x[9], 50),
               copy(x[10], 407), copy(x[11], WORKERS), p.put(xs.ACK, 1), CALL),
        p.rule([p.eq(xs.ACK, 2, '!=')], p.put(HEALTH, -1), *write(1), ret),
        p.rule([p.TRUE], p.inc(SCORED), p.put(HAVE, 1), *write(1), ret),
    ]
    return ''.join(rows)


def sections(*, encounter=(), point=15950, checked='', timer=''):
    # At #2465 the original script tests its own pullback conditions. At #2476
    # it actually starts a timer. Neither action is controlled by our scores.
    return [group(), scan(encounter=encounter, point=point),
            p.rule([p.eq(HAVE, 1)], p.inc(APPLIED), p.put(HAVE, 2), *write(2))
            + checked + p.rule([p.TRUE], jump(2466)),
            p.rule([p.eq(HAVE, 2)], p.inc(RETREATED), p.put(HAVE, 3), *write(3))
            + timer + p.rule([p.TRUE], jump(2477))]


def attach(raw, addresses, reverse=False, *, tile=None):
    if len(addresses) != 4:
        raise ValueError('four observer entry points expected')
    hooks = {1885: (p.inc(SERIAL), p.put(HAVE, 0)),
             **{n: (jump(addr),) for n, addr in zip((1892, 2426, 2465, 2476), addresses, strict=True)}}
    return extend(raw, HASHES, hooks, reverse, prefaces={2426: tile} if tile else {})


def extend(raw, hashes, hooks, reverse, *, prefaces=None):
    """Check the untouched native rule before adding or removing observer actions."""
    end = b')\r\n\t'
    marker = b'\r\n\t\t=>\r\n\t\t'
    for n, digest in hashes.items():
        first, after = (f'; Rule #{i}\r\n'.encode() for i in (n, n + 1))
        if raw.count(first) != 1 or raw.count(after) != 1:
            raise ValueError('non-unique observer hook')
        start, stop = raw.index(first), raw.index(after)
        block = raw[start:stop]
        added = b''.join(b'\r\n\t\t' + cmd.encode('ascii') for cmd in hooks[n])
        suffix = added + end if reverse else end
        if not block.endswith(suffix):
            raise ValueError('observer actions changed')
        base = block[:-len(suffix)] + end
        if prefaces and n in prefaces:
            prefix = marker + prefaces[n].encode('ascii') + b'\r\n\t\t'
            if base.count(prefix if reverse else marker) != 1:
                raise ValueError('observer prefix changed')
            if reverse:
                base = base.replace(prefix, marker)
        if sha256(base).hexdigest() != digest:
            raise ValueError('wrong observer anchor')
        if not reverse and prefaces and n in prefaces:
            base = base.replace(marker, prefix)
        raw = raw[:start] + (base if reverse else base[:-len(end)] + added + end) + raw[stop:]
    return raw


def verify(raw):
    if re.search(rb'(?<!\d)122(?:[0-4][0-9]|50)(?!\d)', raw):
        raise ValueError('private maneuver goal collision')
    symbols = dict(re.findall(rb'\(defconst\s+([\w-]+)\s+(-?\d+)\)', raw))
    for name, value in SYMBOLS.items():
        if symbols.get(name.encode()) != str(value).encode():
            raise ValueError('unknown maneuver symbol ' + name)
