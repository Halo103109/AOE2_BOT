"""Independent decoder and cross-checker for dual-network trace frames (<33i + <34i)."""

from __future__ import annotations

import struct

from tools import net_decode, net_wire

HEAD = 67021601
TAIL = 67021602
GOAL_START = 12120
GOAL_END = 12151
EXTRA_COUNT = GOAL_END - GOAL_START + 1

_EXTRA = struct.Struct("<34i")
_HEAD_BYTES = struct.pack("<i", HEAD)
_ZERO_X = (0,) * 12
_IDLE_ACKS = frozenset((-1, 0, 1))

EXTRA_SIZE = _EXTRA.size
FRAME_SIZE = net_wire.FRAME_SIZE + EXTRA_SIZE


def split(
    blob: bytes | bytearray | memoryview,
    *,
    allow_tail: bool = False,
) -> tuple[bytes, list[list[int]]]:
    """Split sequential dual-network frames into legacy bytes and 32-int extra lists."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError("blob must be bytes-like")
    buf = memoryview(blob).cast("B")
    n = len(buf)
    full = n - (n % FRAME_SIZE)
    legacy_buf = bytearray()
    extras: list[list[int]] = []

    for pos in range(0, full, FRAME_SIZE):
        extra_pos = pos + net_wire.FRAME_SIZE
        legacy_buf.extend(buf[pos:extra_pos])
        vals = _EXTRA.unpack_from(buf, extra_pos)
        if vals[0] != HEAD or vals[33] != TAIL:
            raise ValueError(f"bad extra frame magic at offset {extra_pos}")
        extras.append(list(vals[1:33]))

    legacy = bytes(legacy_buf)
    net_wire.decode(legacy)

    rem = n - full
    if rem:
        if not allow_tail:
            raise ValueError(f"trailing bytes ({rem}) at offset {full}")
        tail = buf[full:]
        if rem < net_wire.FRAME_SIZE:
            net_wire.decode(tail, allow_tail=True)
        else:
            net_wire.decode(tail[:net_wire.FRAME_SIZE])
            extra_tail = tail[net_wire.FRAME_SIZE:]
            if extra_tail[:4] != _HEAD_BYTES[:len(extra_tail)]:
                raise ValueError(f"bad trailing extra header at offset {full + net_wire.FRAME_SIZE}")

    return legacy, extras


def audit(
    blob: bytes | bytearray | memoryview,
    model: object,
    *,
    allow_tail: bool = False,
) -> list[dict[str, object]]:
    """Decode dual-network frames via split and cross-check aux scores against model."""
    legacy, extras = split(blob, allow_tail=allow_tail)
    net_decode.score(model, _ZERO_X)
    frames = net_wire.decode(legacy)
    rows: list[dict[str, object]] = []

    for idx, (frame, extra) in enumerate(zip(frames, extras)):
        x = extra[:12]
        scores = extra[12:16]
        ack = extra[16]
        raw = extra[17:]
        if ack == 2:
            if net_decode.score(model, x) != scores:
                raise ValueError(f"frame {idx}: aux score mismatch")
        elif ack not in _IDLE_ACKS:
            raise ValueError(f"frame {idx}: invalid aux ack {ack}")
        rows.append({
            "frame": frame,
            "x": x,
            "scores": scores,
            "ack": ack,
            "raw": raw,
        })

    return rows
