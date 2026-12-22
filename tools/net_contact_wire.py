"""Read the two additional K1 records before running all original K checks."""
from __future__ import annotations
import struct

from tools import net_fork_wire

NOTICE_HEAD, CONTACT_HEAD = 75031601, 75031701
NOTICE_FIELDS = ('seat', 'seconds', 'code', 'value')
CONTACT_FIELDS = tuple(('seat seconds serial group unit upgrade n reason tower_id tower_range '
                        'tower_distance ram spears skirms under target_id gx gy goalx goaly').split())
HEADER = struct.Struct('<i')
NOTICE = struct.Struct(f'<{len(NOTICE_FIELDS)+2}i')
CONTACT = struct.Struct(f'<{len(CONTACT_FIELDS)+2}i')
EXTRA = {NOTICE_HEAD: ('notice', NOTICE, NOTICE_FIELDS),
         CONTACT_HEAD: ('contact', CONTACT, CONTACT_FIELDS)}


def split(blob):
    """The offset is in the restored K stream. Do not scan payloads for magic numbers."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError('expected numeric telemetry')
    view = memoryview(blob).cast('B')
    legacy, events = bytearray(), []
    pos = 0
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
            events.append(e)
            pos += fmt.size
        else:
            size = net_fork_wire.LENGTH.get(head)
            if not size or pos + size > len(view):
                raise ValueError(f'unknown or incomplete K frame at {pos}')
            legacy.extend(view[pos:pos+size])
            pos += size
    return bytes(legacy), events
