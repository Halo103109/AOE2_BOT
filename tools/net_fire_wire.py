"""Strict sequential splitter for interleaved dual-network (<67i) and tactical fire (<40i) traces."""

from __future__ import annotations

import struct

from tools import net_dual_wire, net_wire

HEAD = 68021601
TAIL = 68021602

_HEAD = struct.Struct("<i")
_FRAME = struct.Struct("<40i")
FRAME_SIZE = _FRAME.size

_KINDS = frozenset((0, 1, 2, 3, 4))
_HEADER_FIELDS = (
    "seat",
    "seconds",
    "kind",
    "serial",
    "group",
    "n",
    "majority",
    "unit",
    "upgrade",
    "fort",
    "reach",
    "distance",
    "crew",
    "total",
    "army",
    "mode",
    "ack",
)
_COUNTER_FIELDS = ("scans", "matched", "scored", "applied", "retreated")


def _unpack_fire(buf: memoryview, pos: int) -> dict[str, object]:
    vals = _FRAME.unpack_from(buf, pos)
    if vals[0] != HEAD or vals[39] != TAIL:
        raise ValueError(f"bad fire frame magic at offset {pos}")
    seat, seconds, kind = vals[1], vals[2], vals[3]
    if not (1 <= seat <= 8):
        raise ValueError(f"invalid fire seat {seat} at offset {pos}")
    if seconds < 0:
        raise ValueError(f"invalid fire seconds {seconds} at offset {pos}")
    if kind not in _KINDS:
        raise ValueError(f"invalid fire kind {kind} at offset {pos}")

    frame: dict[str, object] = dict(zip(_HEADER_FIELDS, vals[1:18]))
    frame["x"] = list(vals[18:30])
    frame["scores"] = list(vals[30:34])
    for name, value in zip(_COUNTER_FIELDS, vals[34:39]):
        frame[name] = value
    return frame


def split(
    blob: bytes | bytearray | memoryview,
) -> tuple[bytes, list[dict[str, object]]]:
    """Split an interleaved stream into verified dual-network bytes and unpacked fire frames."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError("blob must be bytes-like")
    buf = memoryview(blob).cast("B")
    size = len(buf)
    pos = 0
    dual_buf = bytearray()
    fire: list[dict[str, object]] = []

    while pos < size:
        if size - pos < _HEAD.size:
            raise ValueError(f"truncated frame header at offset {pos}")
        head = _HEAD.unpack_from(buf, pos)[0]
        if head == net_wire.HEAD:
            end = pos + net_dual_wire.FRAME_SIZE
            if end > size:
                raise ValueError(f"truncated dual frame at offset {pos}")
            dual_buf.extend(buf[pos:end])
            pos = end
        elif head == HEAD:
            end = pos + FRAME_SIZE
            if end > size:
                raise ValueError(f"truncated fire frame at offset {pos}")
            fire.append(_unpack_fire(buf, pos))
            pos = end
        else:
            raise ValueError(f"unexpected frame header {head} at offset {pos}")

    dual = bytes(dual_buf)
    net_dual_wire.split(dual)
    return dual, fire
