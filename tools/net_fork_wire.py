"""Sequential splitter for observe-only fork records paired with early archer requests (<37i)."""

from __future__ import annotations

import struct

from tools import net_early_per, net_early_wire, net_fork, net_house_wire

HEAD = 75021601
TAIL = 75021602
FIELDS = ('seat', 'seconds', 'serial', 'target', 'ack', 'valid', 'advice')
LINK = FIELDS[:4]
SHARED = 9  # Leading raw inputs that both records copy from the same request.
FRAME = struct.Struct('<37i')
LENGTH = {
    **net_house_wire.LENGTH, net_early_per.HEAD: net_early_wire.SIZE.size, HEAD: FRAME.size}


def _decode_early(data: memoryview, pos: int) -> dict:
    words = net_early_wire.SIZE.unpack_from(data, pos)
    row = dict(zip(net_early_wire.HEADER, words[1:12], strict=True))
    row['raw'] = list(words[12:24])
    return row


def _decode_frame(data: memoryview, pos: int, early: dict | None) -> dict:
    """Decode one fork record; `early` is the directly preceding early frame, if any."""
    words = FRAME.unpack_from(data, pos)
    if words[-1] != TAIL:
        raise ValueError(f'bad fork frame tail at offset {pos}')
    if early is None or (early['kind'], early['hostile'], early['civ']) != (1, 1, 7):
        raise ValueError(f'fork record without an eligible early request at offset {pos}')
    row = dict(zip(FIELDS, words[1:8], strict=True))
    row.update(raw=list(words[8:20]), x=list(words[20:32]), scores=list(words[32:36]))
    if (not 1 <= row['seat'] <= 8 or row['seconds'] < 0 or row['serial'] < 1
            or not 1 <= row['target'] <= 8 or row['target'] == row['seat']):
        raise ValueError(f'invalid fork identity at offset {pos}')
    raw, scores = row['raw'], row['scores']
    if (any(row[k] != early[k] for k in LINK) or raw[:SHARED] != early['raw'][:SHARED]
            or raw[-1] != row['seconds']):
        raise ValueError(f'fork record does not match its early request at offset {pos}')
    if row['x'] != net_fork.encode(raw):
        raise ValueError(f'fork input drift at offset {pos}')
    gate = row['valid'], row['advice']
    if row['ack'] == 2:
        passed = gate == (1, int(scores[3] > scores[2]))
    else:
        passed = row['ack'] == 1 and gate == (0, 0) and not any(scores)
    if not passed:
        raise ValueError(f'invalid fork acknowledgement or advice at offset {pos}')
    return row


def split(blob: bytes | bytearray | memoryview) -> tuple[bytes, list[dict]]:
    """Return the untouched legacy bytes and the fork records; never skip a bad record."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError('expected bytes-like object')
    data = memoryview(blob).cast('B')
    carry, rows = bytearray(), []
    early, last = None, {}
    pos = 0
    while pos < len(data):
        if len(data) - pos < net_house_wire.HEADER.size:
            raise ValueError(f'truncated frame header at offset {pos}')
        head, = net_house_wire.HEADER.unpack_from(data, pos)
        size = LENGTH.get(head)
        if size is None:
            raise ValueError(f'unknown frame header {head} at offset {pos}')
        end = pos + size
        if end > len(data):
            raise ValueError(f'truncated frame at offset {pos}')
        if head == HEAD:
            row = _decode_frame(data, pos, early)
            before = last.get(row['seat'])
            if before and (row['serial'] <= before['serial'] or row['seconds'] < before['seconds']):
                raise ValueError(f'repeated or reversed fork record at offset {pos}')
            last[row['seat']] = row
            rows.append(row)
        else:
            carry.extend(data[pos:end])
        early = _decode_early(data, pos) if head == net_early_per.HEAD else None
        pos = end
    legacy = bytes(carry)
    net_house_wire.split(legacy)
    return legacy, rows
