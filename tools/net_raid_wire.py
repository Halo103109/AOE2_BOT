"""Strict, sequential AB-NetF mixed record reader. Never resynchronize by byte search."""
import struct

from tools import net_dual_wire, net_fire_wire, net_wire

RAID, ORDER = 69021601, 69021701
HEADER = struct.Struct('<i')
FORMAT = {RAID: struct.Struct('<48i'), ORDER: struct.Struct('<24i')}
LENGTH = {net_wire.HEAD: net_dual_wire.FRAME_SIZE, net_fire_wire.HEAD: net_fire_wire.FRAME_SIZE,
          **{head: item.size for head, item in FORMAT.items()}}
CONTEXT = ('seat seconds kind serial group n majority unit upgrade fort reach distance crew total '
           'army mode workers worker_distance worker_to_fort gx gy fx fy wx wy ack').split()
COUNTERS = 'events decisions targets orders'.split()
PRODUCTION = ('seat seconds calls active return_to unit row original argstate queue_length ready4 '
              'ready7 can4 can7 food wood gold enemy4 enemy7 own4 own7 order_serial').split()


def split(blob):
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError('expected bytes-like object')
    data = memoryview(blob).cast('B')
    carry, raids, orders = bytearray(), [], []
    pos = 0
    while pos < len(data):
        if len(data) - pos < HEADER.size:
            raise ValueError('truncated header')
        head, = HEADER.unpack_from(data, pos)
        if head not in LENGTH:
            raise ValueError(f'unexpected head at {pos}')
        end = pos + LENGTH[head]
        if end > len(data):
            raise ValueError(f'truncated frame at {pos}')
        if head in FORMAT:
            words = FORMAT[head].unpack_from(data, pos)
            if words[-1] != head + 1 or not 1 <= words[1] <= 8 or words[2] < 0:
                raise ValueError(f'invalid boundary, seat or time at {pos}')
            if head == RAID:
                if words[3] not in (0, 1, 2):
                    raise ValueError(f'invalid encounter kind at {pos}')
                row = dict(zip(CONTEXT, words[1:27], strict=True))
                row.update(x=list(words[27:39]), scores=list(words[39:43]))
                row.update(zip(COUNTERS, words[43:47], strict=True))
                raids.append(row)
            else:
                orders.append(dict(zip(PRODUCTION, words[1:23], strict=True)))
        else:
            carry.extend(data[pos:end])
        pos = end
    legacy = bytes(carry)
    net_fire_wire.split(legacy)
    return legacy, raids, orders
