"""Read the two additional K1 records before running all original K checks."""
from __future__ import annotations
import struct

from tools import net_fire_wire, net_fork_wire

NOTICE_HEAD, CONTACT_HEAD = 75031601, 75031701
NOTICE_FIELDS = ('seat', 'seconds', 'code', 'value')
CONTACT_FIELDS = tuple(('seat seconds serial group unit upgrade n reason tower_id tower_range '
                        'tower_distance ram spears skirms under target_id gx gy goalx goaly').split())
HEADER = struct.Struct('<i')
NOTICE = struct.Struct(f'<{len(NOTICE_FIELDS)+2}i')
CONTACT = struct.Struct(f'<{len(CONTACT_FIELDS)+2}i')
EXTRA = {NOTICE_HEAD: ('notice', NOTICE, NOTICE_FIELDS),
         CONTACT_HEAD: ('contact', CONTACT, CONTACT_FIELDS)}

START = struct.Struct('<4i')
FAR = 65535  # The generator's distance when no tower was scanned.
SCOUT_GROUPS = (6, 7, 8)  # Goal 16, bounded by the original script's rule 7392.
CLEARANCE = {1: 300, 2: 250}  # Widest tower margin that can trigger either retreat.


def _scout_ok(e):
    """SCOUT_TRACE writes constants here. Zero is tolerated where it writes -1."""
    return (e['group'] in SCOUT_GROUPS
            and not any(e[k] for k in ('serial', 'tower_range', 'ram', 'spears', 'skirms'))
            and max(e['tower_id'], e['tower_distance'], e['target_id']) <= 0)


def _group_ok(e):
    """Facts that engage() and escape() must have established before TRACE is written."""
    why, tower, hit = e['reason'], e['tower_id'], e['under']
    margin = e['tower_distance'] - e['tower_range']
    if tower > 0:
        if e['tower_range'] <= 0 or e['tower_range'] % 100 or e['tower_distance'] < 0:
            return False
    elif e['ram'] or e['tower_range'] or tower and (tower, e['tower_distance']) != (-1, FAR):
        return False
    if why in CLEARANCE and (tower < 0 or margin > CLEARANCE[why]):
        return False
    if why == 3 and not e['spears'] and (tower <= 0 or margin > 250):
        return False
    if why == 4 and 3*e['skirms'] < e['n']:
        return False
    if why in (4, 5, 7) and not hit or why == 6 and hit:
        return False
    if (e['target_id'] > 0) != (why in (5, 6)):
        return False
    # Only a hold keeps the group centre as its goal. An attack may coincide with it.
    held = (e['gx'], e['gy']) == (e['goalx'], e['goaly'])
    return why in (5, 6) or held == (why == 9)


def split(blob):
    """The offset is in the restored K stream. Do not scan payloads for magic numbers."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError('expected numeric telemetry')
    view = memoryview(blob).cast('B')
    legacy, events = bytearray(), []
    pos = 0
    scans = {}  # Last group scan by seat. A K startup resets the counter.
    while pos < len(view):
        if pos + HEADER.size > len(view):
            raise ValueError('short record header')
        head, = HEADER.unpack_from(view, pos)
        if head in EXTRA:
            kind, fmt, fields = EXTRA[head]
            if pos + fmt.size > len(view):
                raise ValueError(f'truncated {kind} frame')
            nums = fmt.unpack_from(view, pos)
            if nums[-1] != head + 1:
                raise ValueError(f'bad {kind} footer')
            e = dict(zip(fields, nums[1:-1], strict=True), kind=kind, offset=len(legacy))
            if not 1 <= e['seat'] <= 8 or e['seconds'] < 0:
                raise ValueError('bad seat or clock')
            if kind == 'notice':
                if not 1 <= e['code'] <= 9253:
                    raise ValueError('invalid message site')
            elif (e['n'] < 1 or e['ram'] not in (0, 1) or not 1 <= e['reason'] <= 9
                  or min(e['spears'], e['skirms'], e['under']) < 0):
                raise ValueError('bad contact data')
            else:
                if (min(e[k] for k in ('gx', 'gy', 'goalx', 'goaly')) < 0
                        or not (_scout_ok if e['reason'] == 8 else _group_ok)(e)):
                    raise ValueError('contact reason contradicts its identity')
                if e['reason'] != 8:
                    # #1885 increments the serial once for each scanned group.
                    scan = e['serial'], e['group']
                    last = scans.get(e['seat'], scan)
                    if scan[0] < last[0] or scan[0] == last[0] and scan != last:
                        raise ValueError('reversed or shared group scan')
                    scans[e['seat']] = scan
            events.append(e)
            pos += fmt.size
        else:
            size = net_fork_wire.LENGTH.get(head)
            if not size or pos + size > len(view):
                raise ValueError(f'unknown or incomplete K frame at {pos}')
            if head == net_fire_wire.HEAD:
                _, seat, _, kind = START.unpack_from(view, pos)
                if kind == 0:
                    scans.pop(seat, None)
            legacy.extend(view[pos:pos+size])
            pos += size
    return bytes(legacy), events
