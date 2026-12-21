"""Strict, sequential AB-NetF mixed record reader. Never resynchronize by byte search."""
import struct

from tools import net_dual_wire, net_fire_wire, net_wire

RAID, ORDER = 69021601, 69021701
ALIGNED_RAID, ALIGNED_ORDER = 69031601, 69031701
HEADER = struct.Struct('<i')
FORMAT = {RAID: struct.Struct('<48i'), ORDER: struct.Struct('<24i'),
          ALIGNED_RAID: struct.Struct('<54i'), ALIGNED_ORDER: struct.Struct('<30i')}
LENGTH = {net_wire.HEAD: net_dual_wire.FRAME_SIZE, net_fire_wire.HEAD: net_fire_wire.FRAME_SIZE,
          **{head: item.size for head, item in FORMAT.items()}}
CONTEXT = ('seat seconds kind serial group n majority unit upgrade fort reach distance crew total '
           'army mode workers worker_distance worker_to_fort gx gy fx fy wx wy ack').split()
COUNTERS = 'events decisions targets orders'.split()
PRODUCTION = ('seat seconds calls active return_to unit row original argstate queue_length ready4 '
              'ready7 can4 can7 food wood gold enemy4 enemy7 own4 own7 order_serial').split()


BUILDING = 'tile_x tile_y visible reused_y worker_tile_x worker_tile_y'.split()
ESCROW = 'food_gate wood_gate alt4 alt7 default_flag alternate_flag'.split()


def split(blob):
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError('expected bytes-like object')
    data = memoryview(blob).cast('B')
    carry, raids, orders = bytearray(), [], []
    pos = 0
    mode = None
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
            aligned = head in (ALIGNED_RAID, ALIGNED_ORDER)
            if mode is not None and mode != aligned:
                raise ValueError('mixed AB-NetF and AB-NetG frames')
            mode = aligned
            words = FORMAT[head].unpack_from(data, pos)
            if words[-1] != head + 1 or not 1 <= words[1] <= 8 or words[2] < 0:
                raise ValueError(f'invalid boundary, seat or time at {pos}')
            if head in (RAID, ALIGNED_RAID):
                if words[3] not in (0, 1, 2):
                    raise ValueError(f'invalid encounter kind at {pos}')
                row = dict(zip(CONTEXT, words[1:27], strict=True))
                row.update(x=list(words[27:39]), scores=list(words[39:43]))
                row.update(zip(COUNTERS, words[43:47], strict=True))
                if aligned:
                    row.update(zip(BUILDING, words[47:53], strict=True))
                raids.append(row)
            else:
                order = dict(zip(PRODUCTION, words[1:23], strict=True))
                if aligned:
                    order.update(zip(ESCROW, words[23:29], strict=True))
                orders.append(order)
        else:
            carry.extend(data[pos:end])
        pos = end
    legacy = bytes(carry)
    net_fire_wire.split(legacy)
    return legacy, raids, orders
