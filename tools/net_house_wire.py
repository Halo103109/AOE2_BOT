"""Sequential splitter for interleaved legacy traces and house/arm frames (<16i)."""

from __future__ import annotations

import struct

from tools import net_arc_wire, net_housing_audit

HEAD = 74021601
TAIL = 74021602
ARMS = (0, 1, 2, 3)
FIELDS = (
    'seat', 'seconds', 'arm', 'headroom', 'cap_left', 'queued', 'houses',
    'total', 'wood', 'can', 'attempts', 'failures', 'denied', 'retries',
)
HEADER = struct.Struct('<i')
FRAME = struct.Struct('<16i')
FRAME_SIZE = FRAME.size
LENGTH = {**net_arc_wire.LENGTH, HEAD: FRAME_SIZE}


def _decode_frame(data: memoryview, pos: int) -> dict[str, int]:
    words = FRAME.unpack_from(data, pos)
    if words[0] != HEAD or words[-1] != TAIL:
        raise ValueError(f'bad house frame magic at offset {pos}')
    row = dict(zip(FIELDS, words[1:15], strict=True))
    if row['arm'] not in ARMS:
        raise ValueError(f'invalid arm {row["arm"]} at offset {pos}')
    if not 0 <= row['retries'] <= row['failures']:
        raise ValueError(f'invalid retries {row["retries"]} at offset {pos}')
    return row


def split(
    blob: bytes | bytearray | memoryview,
) -> tuple[bytes, list[dict[str, int]]]:
    """Split house/arm frames from a sequential stream and re-verify legacy bytes."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError('expected bytes-like object')
    data = memoryview(blob).cast('B')
    carry = bytearray()
    rows: list[dict[str, int]] = []
    arms: dict[int, int] = {}
    retries: dict[int, int] = {}
    pos = 0
    total = len(data)

    while pos < total:
        if total - pos < HEADER.size:
            raise ValueError(f'truncated frame header at offset {pos}')
        head, = HEADER.unpack_from(data, pos)
        size = LENGTH.get(head)
        if size is None:
            raise ValueError(f'unknown frame header {head} at offset {pos}')
        end = pos + size
        if end > total:
            raise ValueError(f'truncated frame at offset {pos}')
        if head == HEAD:
            row = _decode_frame(data, pos)
            seat = row['seat']
            if seat in arms and arms[seat] != row['arm']:
                raise ValueError(f'arm changed for seat {seat} at offset {pos}')
            if seat in retries and row['retries'] < retries[seat]:
                raise ValueError(f'retries went backwards for seat {seat} at offset {pos}')
            arms[seat] = row['arm']
            retries[seat] = row['retries']
            rows.append(row)
        else:
            carry.extend(data[pos:end])
        pos = end

    legacy = bytes(carry)
    net_arc_wire.split(legacy)
    audit_rows = [{k: row[k] for k in net_housing_audit.INPUT_FIELDS} for row in rows]
    net_housing_audit.summarize(audit_rows)
    return legacy, rows
