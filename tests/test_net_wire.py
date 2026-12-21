"""Unit tests for tools.net_wire."""

from __future__ import annotations

import struct
import unittest

from tools.net_wire import FRAME_SIZE, HEAD, TAIL, decode

_KEYS = (
    "kind", "seat", "seconds", "target", "ack", "x", "scores",
    "first", "win", "old", "want", "changed", "count",
    "calls", "changes", "issued", "issued_all",
)


def _pack(kind: int = 2, **kw: object) -> bytes:
    d: dict[str, object] = (
        {"head": HEAD, "tail": TAIL, "kind": 1, "seat": 1, "seconds": 0, "target": -1, "ack": 2,
         "x": [-1] * 12, "scores": [-1] * 4, "first": -1, "win": -1, "old": -1, "want": -1,
         "changed": -1, "count": -1, "calls": -1, "changes": -1, "issued": -1, "issued_all": -1}
        if kind == 1 else
        {"head": HEAD, "tail": TAIL, "kind": kind, "seat": 1, "seconds": 120, "target": 2, "ack": 2,
         "x": [0, 1, 2, 3, 4, 5, 14, 15, 0, 8, 0, 8], "scores": [-100, 0, 50, 999],
         "first": 2, "win": 3, "old": 1, "want": 3, "changed": 1,
         "count": -1 if kind == 2 else 1, "calls": 10, "changes": 4, "issued": 2, "issued_all": 6}
    )
    d.update(kw)
    return struct.pack(
        "<33i", d["head"], d["kind"], d["seat"], d["seconds"], d["target"], d["ack"],
        *d["x"], *d["scores"], d["first"], d["win"], d["old"], d["want"],
        d["changed"], d["count"], d["calls"], d["changes"], d["issued"], d["issued_all"], d["tail"],
    )


class TestNetWire(unittest.TestCase):
    def test_empty_and_buffer_types(self) -> None:
        self.assertEqual(decode(b""), [])
        self.assertEqual(decode(b"", allow_tail=True), [])
        raw = _pack(1)
        self.assertEqual(decode(bytearray(raw)), decode(memoryview(raw)))
        with self.assertRaises(TypeError):
            decode("bad")  # type: ignore[arg-type]

    def test_roundtrip_multi_match_and_no_dedup(self) -> None:
        f1 = _pack(1, seat=3, seconds=0)
        f2 = _pack(2, seat=8, seconds=500, target=1, count=-1, old=-1, want=99,
                   calls=5, changes=2, issued=2, issued_all=5)
        f3 = _pack(3, seat=2, seconds=10, target=7, changed=0, count=0,
                   calls=0, changes=0, issued=0, issued_all=0)
        got = decode(f1 + f1 + f2 + f3)
        self.assertEqual(len(got), 4)
        self.assertEqual(got[0], got[1])
        self.assertEqual(tuple(got[0].keys()), _KEYS)
        self.assertIs(type(got[2]["x"]), list)
        self.assertIs(type(got[2]["scores"]), list)
        self.assertEqual(got[0]["target"], -1)
        self.assertEqual(got[0]["x"], [-1] * 12)
        self.assertEqual(got[2]["scores"], [-100, 0, 50, 999])
        self.assertEqual((got[2]["count"], got[2]["issued_all"]), (-1, 5))
        self.assertEqual((got[3]["kind"], got[3]["count"], got[3]["calls"]), (3, 0, 0))

    def test_magic_and_stray_bytes(self) -> None:
        good = _pack(2)
        self.assertEqual(len(good), FRAME_SIZE)
        for bad in (
            _pack(2, head=HEAD + 1),
            _pack(2, tail=TAIL + 1),
            b"\x00" + good,
            good + b"\x00" + good,
            good + b"\x00",
            good + good[:-4],
        ):
            with self.assertRaises(ValueError):
                decode(bad)
        with self.assertRaises(ValueError):
            decode(_pack(2, tail=TAIL + 1), allow_tail=True)

    def test_allow_tail(self) -> None:
        f1, f2 = _pack(1), _pack(3)
        for cut in (4, 25, FRAME_SIZE - 4, FRAME_SIZE - 1):
            self.assertEqual(decode(f1 + f2[:cut], allow_tail=True), decode(f1))
        self.assertEqual(decode(f2[:20], allow_tail=True), [])
        for bad_tail in (f2[:1], f2[:3], b"\x00\x00\x00\x00", struct.pack("<2i", HEAD - 1, 1)):
            with self.assertRaises(ValueError):
                decode(f1 + bad_tail, allow_tail=True)

    def test_field_validation(self) -> None:
        bad_cases = [
            _pack(0), _pack(4), _pack(-1),
            _pack(1, seat=0), _pack(1, seat=9), _pack(1, seconds=-1), _pack(1, ack=1),
            _pack(2, seat=0), _pack(2, seconds=-1), _pack(2, ack=0),
            _pack(2, target=0), _pack(2, target=9), _pack(2, seat=4, target=4),
            _pack(3, seat=5, target=5),
            _pack(2, x=[-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            _pack(2, x=[0, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 0]),
            _pack(2, x=[0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0]),
            _pack(2, x=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]),
            _pack(2, changed=-1), _pack(2, changed=2),
            _pack(2, calls=3, changes=4, issued=2, issued_all=3),
            _pack(2, calls=5, changes=1, issued=2, issued_all=2),
            _pack(2, calls=5, changes=2, issued=-1, issued_all=0),
            _pack(2, calls=5, changes=2, issued=2, issued_all=1),
            _pack(2, calls=5, changes=2, issued=2, issued_all=6),
            _pack(3, count=-1), _pack(3, count=2),
        ]
        for raw in bad_cases:
            with self.assertRaises(ValueError):
                decode(raw)
        self.assertEqual(decode(_pack(2, count=9))[0]["count"], 9)
        self.assertEqual(decode(_pack(3, count=1))[0]["count"], 1)


if __name__ == "__main__":
    unittest.main()
