"""Sequential AB-NetI observation records, linked to the earlier encounter by event ID."""
from collections import Counter, defaultdict
from math import hypot
import struct

from tools import net_arc, net_arc_per as per, net_decode, net_early_wire as early
from tools import net_raid_wire as prior, net_raid_geometry as geometry, net_raid_audit as reference

FIELDS = ('seat seconds kind serial group events phase order_mode group_mode entered checked '
          'timers scored ack').split()
NATIVE = ('flag_a', 'flag_b', 'flag_c', 'px', 'py')
FRAME = struct.Struct('<37i')
LENGTH = {**prior.LENGTH, early.per.HEAD: early.LEN, per.HEAD: FRAME.size}


def split(blob):
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError('expected numeric telemetry')
    data = memoryview(blob).cast('B')
    carry, extra, previous = bytearray(), [], None
    pos = 0
    while pos < len(data):
        if len(data)-pos < 4:
            raise ValueError('partial arc header')
        head, = prior.HEADER.unpack_from(data, pos)
        size = LENGTH.get(head)
        if size is None or pos+size > len(data):
            raise ValueError('bad or truncated arc observation')
        if head == per.HEAD:
            w = FRAME.unpack_from(data, pos)
            r = dict(zip(FIELDS, w[1:15], strict=True))
            if (w[-1] != head+1 or r['kind'] not in range(5) or r['seconds'] < 0
                    or not 1 <= r['seat'] <= 8 or r['phase'] != r['kind']
                    or r['kind'] == 1 and previous != prior.ALIGNED_RAID):
                raise ValueError('invalid arc frame')
            r.update(x=list(w[15:27]), scores=list(w[27:31]))
            r.update(zip(NATIVE, w[31:36], strict=True))
            extra.append(r)
        else:
            carry.extend(data[pos:pos+size])
        previous = head
        pos += size
    early.split(carry)
    return bytes(carry), extra


def barrier(r):
    """Predict the two early returns from the four native flag bits and two modes."""
    if r['flag_a'] & 128 or not r['flag_b'] & 128 or r['flag_c'] & ((1 << 24) | (1 << 27)):
        return 'flags'
    if r['group_mode'] not in (3, 4) and r['order_mode'] not in (5, 6, 7):
        return 'mode'
    return 'open'


def waypoint(r, e):
    """Bearing of a candidate rally point, not an observed move command."""
    if min(r['px'], r['py']) < 0:
        return 'unknown'
    dx, dy = r['px'] - e['gx'], r['py'] - e['gy']
    fx, fy = e['gx'] - e['fx'], e['gy'] - e['fy']
    length = hypot(dx, dy)*hypot(fx, fy)
    if not length:
        return 'unknown'
    product = dx*fx + dy*fy
    return 'away' if product >= .5*length else 'toward' if product <= -.5*length else 'side'


def summarize(rows, encounters, model):
    if not rows or rows[0]['kind'] or rows[0]['x'] != list(per.PROBE):
        raise ValueError('missing arc self-test')
    seat = rows[0]['seat']
    measured = [r for r in encounters if r['kind'] == 1]
    if (not encounters or any(r['seat'] != seat for r in encounters)
            or measured and not geometry.quality(encounters)['verified']):
        raise ValueError('unknown seat or unverified geometry')
    expected = [r for r in measured if not net_arc.supported(r)]
    blocked = Counter(k for r in measured for k in net_arc.supported(r))
    n = [0, 0, 0, 0]
    last = None
    groups = defaultdict(list)
    stage, snapshot, entered = {}, {}, {}
    checked, timers = set(), set()
    bearings, gates, phases = Counter(), Counter(), Counter()
    advice, previous = Counter(), Counter()
    first = []
    for i, r in enumerate(rows):
        k = r['kind']
        if (r['seat'] != seat or (not k) != (not i) or r['phase'] != k or r['ack'] != 2
                or r['scores'] != net_decode.score(model, r['x'])
                or last and (r['seconds'] < last['seconds'] or r['serial'] < last['serial'])):
            raise ValueError('arc chronology, score or acknowledgement error')
        last = r
        key = r['serial'], r['group']
        if k == 1:
            if n[0] >= len(expected):
                raise ValueError('unexpected arc advice')
            e = expected[n[0]]
            if (any(r[j] != e[j] for j in ('seat', 'seconds', 'serial', 'group', 'events'))
                    or r['x'] != net_arc.observation(e)):
                raise ValueError('alternate input or scan')
            pick = reference.decision(r['scores'])
            old = reference.decision(e['scores'])
            groups[key].append(pick)
            stage[key] = 1
            snapshot[key] = e
            advice[pick] += 1
            previous[(old, pick)] += 1
            if len(first) < 5:
                first.append(dict(seconds=r['seconds'], group=r['group'], x=r['x'], scores=r['scores'],
                                  old=old, new=pick))
        if k > 1:
            if stage.get(key) != k-1:
                raise ValueError('orphan, skipped or repeated retreat stage')
            if any(r[name] != rows[i-1][name] for name in ('x', 'scores')) or i == 1:
                raise ValueError('arc state changed between encounter and retreat check')
            if k == 2:
                entered[key] = barrier(r)
            elif k == 3:
                checked.add(key)
                bearings[waypoint(r, snapshot[key])] += 1
            else:
                timers.add(key)
            stage[key] = k
        if k:
            n[k-1] += 1
        if n != [r[c] for c in ('scored', 'entered', 'checked', 'timers')]:
            raise ValueError('missing arc stage')
    if n[0] != len(expected):
        raise ValueError('missing arc decisions')
    for key, votes in groups.items():
        signal = votes[0] if len(set(votes)) == 1 else 'mixed'
        if key in entered:
            gates[entered[key]] += 1
        for kind, pool in (('seen', groups), ('entered', entered), ('checked', checked), ('timers', timers)):
            if key in pool:
                phases[signal+'_'+kind] += 1
    return dict(seat=seat, observed=len(measured), eligible=n[0], exclusions=dict(blocked),
                entered=n[1], checked=n[2], timers=n[3], advice=dict(advice), groups=len(groups),
                multi=sum(len(v)>1 for v in groups.values()),
                conflicts=sum(len(set(v))>1 for v in groups.values()),
                unanimous_withdraw=sum(set(v) == {'withdraw'} for v in groups.values()),
                barriers=dict(gates), bearings=dict(bearings), phases=dict(phases),
                barrier_mismatch=sum((gate == 'open') != (key in checked) for key, gate in entered.items()),
                transitions={a+'_'+b: v for (a, b), v in previous.items()}, examples=first)
