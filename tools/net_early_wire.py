"""Demultiplex AB-NetH. Pair every real early record with the following native order."""
from collections import Counter
import struct

from tools import net_decode, net_early_per as per, net_raid_wire as prior

HEADER = 'seat seconds kind serial target hostile civ resume valid reserved advice'.split()
SIZE = struct.Struct('<42i')
LEN = SIZE.size


def split(blob):
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError('expected bytes')
    data = memoryview(blob).cast('B')
    rows, carry = [], bytearray()
    pos = 0
    pending = None
    while pos < len(data):
        if len(data)-pos < 4:
            raise ValueError('truncated early header')
        head, = prior.HEADER.unpack_from(data, pos)
        if pending is not None and head != prior.ALIGNED_ORDER:
            raise ValueError('expecting the native order after early telemetry')
        size = LEN if head == per.HEAD else prior.LENGTH.get(head)
        if size is None or head in (prior.RAID, prior.ORDER) or pos+size > len(data):
            raise ValueError('unexpected early frame')
        if head == per.HEAD:
            w = SIZE.unpack_from(data, pos)
            r = dict(zip(HEADER, w[1:12], strict=True))
            if (w[-1] != per.HEAD+1 or not 1 <= r['seat'] <= 8 or r['seconds'] < 0
                    or r['kind'] not in (0, 1) or r['serial'] < r['kind']):
                raise ValueError('invalid early boundary or identity')
            r.update(raw=list(w[12:24]), ack=w[24], x=list(w[25:37]), scores=list(w[37:41]))
            rows.append(r)
            if r['kind']:
                pending = r
        else:
            if pending is not None:
                w = prior.FORMAT[head].unpack_from(data, pos)
                if (w[1], w[2], w[22]) != (pending['seat'], pending['seconds'], pending['serial']):
                    raise ValueError('unpaired early observation')
                pending = None
            carry.extend(data[pos:pos+size])
        pos += size
    if pending is not None:
        raise ValueError('missing native order')
    prior.split(carry)
    return bytes(carry), rows


def derive(raw):
    """Replay the 12 features without depending on the training or emission code."""
    if len(raw) != 12 or any(type(v) is not int for v in raw):
        raise ValueError('invalid telemetry input')
    div = (1,)*6 + (10, 10, 15) + (1,)*3
    return [max(0, min(15, v//d)) for v, d in zip(raw, div, strict=True)]


def exclusions(r, order):
    a, b, aa, ss, p, c, food, wood, gold, vf, vw, vg = r['raw']
    ok = dict(
        target=r['hostile'] == 1,
        civ=r['civ'] == 7,
        top=order['row'] == 15,
        original=order['unit'] == 4,
        cooldown=r['seconds'] >= r['resume'],
        site=order['ready4'] == order['ready7'] == 1,
        permission=order['can4'] == order['can7'] == 1,
        pressure=a >= 4 and a > 2*b and ss >= 2,
        roster=a <= 15 and b >= 0 and 0 <= aa <= 15 and ss <= 15
               and 0 <= p <= 6 and 0 <= c <= 6 and not p*c,
        low=food < 75 or wood < 35,
        stock=25 <= food <= 160 and 26 <= wood <= 150 and 45 <= gold <= 180,
        workers=2 <= vf <= 18 and 4 <= vw <= 19 and 1 <= vg <= 11)
    return [k for k, passed in ok.items() if not passed]


def summarize(rows, orders, model):
    """A positive score is never an order. Keep eligibility, reservation and advice distinct."""
    if not rows or rows[0]['kind'] != 0 or rows[0]['serial'] != 0 or rows[0]['x'] != list(per.PROBE):
        raise ValueError('expected fresh early probe')
    if rows[0]['ack'] != 2 or rows[0]['scores'] != net_decode.score(model, rows[0]['x']):
        raise ValueError('early probe failed')
    seat = rows[0]['seat']
    lookup = {o['order_serial']: o for o in orders if o['seat'] == seat}
    if len(lookup) != sum(o['seat'] == seat for o in orders):
        raise ValueError('ambiguous order serial')
    counts = Counter()
    examined = []
    last = rows[0]
    for r in rows[1:]:
        if (r['seat'] != seat or r['kind'] != 1 or r['seconds'] < last['seconds']
                or r['serial'] <= last['serial'] or r['hostile'] not in (0, 1)
                or r['resume'] < 0 or r['hostile'] and (not 1 <= r['target'] <= 8 or r['target'] == seat)):
            raise ValueError('invalid early sequence')
        last = r
        o = lookup.get(r['serial'])
        if (not o or o['return_to'] != 6782 or o['original'] != 4 or o['seconds'] != r['seconds']
                or r['raw'][6:9] != [o[k] for k in ('food', 'wood', 'gold')]):
            raise ValueError('missing or inconsistent request')
        if r['x'] != derive(r['raw']):
            raise ValueError('early input drift')
        if r['hostile']:
            if r['ack'] != 2 or r['scores'] != net_decode.score(model, r['x']):
                raise ValueError('early XS drift')
        elif r['ack'] != 0 or r['raw'][2:6] != [-1]*4:
            raise ValueError('unexpected scoring without enemy')
        reasons = exclusions(r, o)
        valid = not reasons
        reserved = valid and r['raw'][6] >= 69
        positive = r['ack'] == 2 and r['scores'][3] > 0
        if (r['valid'], r['reserved'], r['advice']) != (valid, reserved, reserved and positive):
            raise ValueError('early gate drift')
        counts.update(reasons)
        examined.append(dict(seconds=r['seconds'], order=r['serial'], reasons=reasons,
                             reserved=reserved, positive=positive, advice=bool(r['advice'])))
    return dict(seat=seat, requests=len(examined), scored=sum(r['ack'] == 2 for r in rows[1:]),
                positive=sum(v['positive'] for v in examined), valid=sum(not v['reasons'] for v in examined),
                reserved=sum(v['reserved'] for v in examined), advice=sum(v['advice'] for v in examined),
                excluded=dict(counts), decisions=examined)
