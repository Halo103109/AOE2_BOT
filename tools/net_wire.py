"""Pure in-memory decoder for AoE2 XS neural-network trace frames (<33i)."""

from __future__ import annotations

import struct

HEAD = 64021601
TAIL = 64021602
_FRAME = struct.Struct("<33i")
_HEAD = struct.Struct("<i")
FRAME_SIZE = _FRAME.size


def decode(raw: bytes, *, allow_tail: bool = False) -> list[dict[str, object]]:
    """Decode sequential <33i XS trace frames from raw bytes."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise TypeError("raw must be bytes-like")
    buf = memoryview(raw).cast("B")
    n = len(buf)
    full = n - (n % FRAME_SIZE)
    frames: list[dict[str, object]] = []

    for pos in range(0, full, FRAME_SIZE):
        vals = _FRAME.unpack_from(buf, pos)
        if vals[0] != HEAD or vals[32] != TAIL:
            raise ValueError(f"bad frame magic at offset {pos}")
        kind, seat, seconds, target, ack = vals[1:6]
        x = list(vals[6:18])
        scores = list(vals[18:22])
        first, win, old, want, changed, count, calls, changes, issued, issued_all = vals[22:32]

        if kind not in (1, 2, 3):
            raise ValueError(f"invalid kind {kind} at offset {pos}")
        if not (1 <= seat <= 8) or seconds < 0 or ack != 2:
            raise ValueError(f"invalid header fields at offset {pos}")
        if kind in (2, 3):
            if not (1 <= target <= 8) or target == seat:
                raise ValueError(f"invalid target {target} for seat {seat} at offset {pos}")
            if any(v < 0 or v > 15 for v in x[:8]) or any(v not in (0, 8) for v in x[8:]):
                raise ValueError(f"invalid input vector at offset {pos}")
            if changed not in (0, 1):
                raise ValueError(f"invalid changed {changed} at offset {pos}")
            if not (calls >= changes >= issued >= 0 and calls >= issued_all >= issued):
                raise ValueError(f"invalid counters at offset {pos}")
            if kind == 3 and count not in (0, 1):
                raise ValueError(f"invalid count {count} at offset {pos}")

        frames.append({
            "kind": kind, "seat": seat, "seconds": seconds, "target": target, "ack": ack,
            "x": x, "scores": scores, "first": first, "win": win, "old": old, "want": want,
            "changed": changed, "count": count, "calls": calls, "changes": changes,
            "issued": issued, "issued_all": issued_all,
        })

    rem = n - full
    if rem:
        if not allow_tail or rem < 4 or _HEAD.unpack_from(buf, full)[0] != HEAD:
            raise ValueError(f"trailing bytes ({rem}) at offset {full}")
    return frames
