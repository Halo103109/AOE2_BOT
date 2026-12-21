"""Synthetic unit tests for tools.net_fire_wire."""

from __future__ import annotations

import struct
import unittest
from unittest import mock

from tools import net_dual_wire, net_fire_wire, net_wire
from tools.net_fire_wire import FRAME_SIZE, HEAD, TAIL, split

_SENTINELS = (-2147483648, -1, 0, 1, 999999, 2147483647)


def _pack_dual(kind: int = 2, seat: int = 1, target: int = 2, seconds: int = 120) -> bytes:
    if kind == 1:
        legacy = struct.pack(
            "<33i", net_wire.HEAD, 1, seat, seconds, -1, 2,
            *([-1] * 12), *([-1] * 4), -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, net_wire.TAIL,
        )
    else:
        legacy = struct.pack(
            "<33i", net_wire.HEAD, kind, seat, seconds, target, 2,
            0, 1, 2, 3, 4, 5, 14, 15, 0, 8, 0, 8, -10, 0, 15, 42,
            2, 3, 1, 3, 1, -1 if kind == 2 else 1, 10, 4, 2, 6, net_wire.TAIL,
        )
    extra = struct.pack(
        "<34i", net_dual_wire.HEAD, *range(12), -5, 0, 5, 9, 2, *range(15), net_dual_wire.TAIL,
    )
    return legacy + extra


def _pack_fire(**kw: object) -> bytes:
    d: dict[str, object] = {
        "head": HEAD, "tail": TAIL, "seat": 1, "seconds": 0, "kind": 0,
        "serial": -1, "group": -1, "n": -1, "majority": -1, "unit": -1,
        "upgrade": -1, "fort": -1, "reach": -1, "distance": -1, "crew": -1,
        "total": -1, "army": -1, "mode": -1, "ack": -1,
        "x": [-1] * 12, "scores": [-1] * 4,
        "scans": 0, "matched": 0, "scored": 0, "applied": 0, "retreated": 0,
    }
    d.update(kw)
    return struct.pack(
        "<40i", d["head"], d["seat"], d["seconds"], d["kind"], d["serial"], d["group"],
        d["n"], d["majority"], d["unit"], d["upgrade"], d["fort"], d["reach"],
        d["distance"], d["crew"], d["total"], d["army"], d["mode"], d["ack"],
        *d["x"], *d["scores"], d["scans"], d["matched"], d["scored"], d["applied"],
        d["retreated"], d["tail"],
    )


class TestNetFireWire(unittest.TestCase):
    def test_exports_empty_buffer_types_and_dual_delegation(self) -> None:
        self.assertEqual((HEAD, TAIL, FRAME_SIZE), (68021601, 68021602, 160))
        for empty in (b"", bytearray(), memoryview(b"")):
            self.assertEqual(split(empty), (b"", []))
        for bad in ("bad", None, 123, [1, 2]):
            with self.assertRaises(TypeError):
                split(bad)  # type: ignore[arg-type]

        sample = _pack_dual(1, seat=1, seconds=3) + _pack_fire(seat=2, seconds=4, kind=1)
        self.assertEqual(split(bytearray(sample)), split(memoryview(sample)))
        with mock.patch.object(
            net_fire_wire.net_dual_wire, "split", wraps=net_dual_wire.split
        ) as spy:
            dual, fire = split(sample)
            spy.assert_called_once_with(dual)
        self.assertEqual(len(dual), net_dual_wire.FRAME_SIZE)
        self.assertEqual(len(fire), 1)

    def test_pure_and_interleaved_multi_seat_and_sentinels(self) -> None:
        d1 = _pack_dual(1, seat=1, seconds=3)
        d2 = _pack_dual(2, seat=2, target=1, seconds=90)
        d3 = _pack_dual(3, seat=8, target=2, seconds=180)
        self.assertEqual(split(d1 + d2), (d1 + d2, []))

        f_init = _pack_fire(seat=1, seconds=0, kind=0)
        f_mid = _pack_fire(
            seat=4, seconds=75, kind=2, serial=11, group=3, n=12, majority=8,
            unit=38, upgrade=2, fort=1, reach=5, distance=18, crew=4, total=22,
            army=35, mode=1, ack=2, x=list(range(12)), scores=[-30, 0, 12, 44],
            scans=9, matched=6, scored=5, applied=3, retreated=2,
        )
        f_extreme = _pack_fire(
            seat=8, seconds=2147483647, kind=4, serial=-2147483648, group=2147483647,
            n=-1, majority=-999, unit=0, upgrade=-1, fort=999999, reach=-2,
            distance=-3, crew=-4, total=-5, army=-6, mode=-7, ack=99,
            x=[*_SENTINELS, *reversed(_SENTINELS)], scores=[-2147483648, -1, 0, 2147483647],
            scans=-1, matched=-2, scored=999, applied=-2147483648, retreated=2147483647,
        )
        f_k1 = _pack_fire(seat=2, seconds=10, kind=1)
        f_k3 = _pack_fire(seat=7, seconds=11, kind=3)

        pure_dual, pure_fire = split(f_init + f_k1 + f_mid + f_k3 + f_extreme)
        self.assertEqual(pure_dual, b"")
        self.assertEqual([r["kind"] for r in pure_fire], [0, 1, 2, 3, 4])

        blob = f_init + d1 + f_mid + d2 + d3 + f_extreme
        dual, fire = split(blob)
        self.assertIs(type(dual), bytes)
        self.assertEqual(dual, d1 + d2 + d3)
        self.assertEqual(len(fire), 3)
        self.assertEqual(fire[0]["serial"], -1)
        self.assertEqual(fire[0]["x"], [-1] * 12)
        self.assertEqual(fire[0]["scores"], [-1] * 4)
        self.assertEqual(
            tuple(fire[1].keys()),
            (
                "seat", "seconds", "kind", "serial", "group", "n", "majority", "unit",
                "upgrade", "fort", "reach", "distance", "crew", "total", "army", "mode",
                "ack", "x", "scores", "scans", "matched", "scored", "applied", "retreated",
            ),
        )
        self.assertEqual(fire[1], {
            "seat": 4, "seconds": 75, "kind": 2, "serial": 11, "group": 3, "n": 12,
            "majority": 8, "unit": 38, "upgrade": 2, "fort": 1, "reach": 5,
            "distance": 18, "crew": 4, "total": 22, "army": 35, "mode": 1, "ack": 2,
            "x": list(range(12)), "scores": [-30, 0, 12, 44],
            "scans": 9, "matched": 6, "scored": 5, "applied": 3, "retreated": 2,
        })
        self.assertEqual(fire[2]["serial"], -2147483648)
        self.assertEqual(fire[2]["retreated"], 2147483647)
        self.assertEqual(fire[2]["x"], [*_SENTINELS, *reversed(_SENTINELS)])

    def test_corrupt_misaligned_and_invalid_fields_never_skip(self) -> None:
        good_d = _pack_dual(2)
        good_f = _pack_fire(seat=2, seconds=5, kind=2)
        bad_cases = [
            b"\x00" + good_f,
            b"\x00\x00\x00\x00" + good_f,
            good_f + b"\x00\x00\x00\x00" + good_d,
            good_d + struct.pack("<i", net_dual_wire.HEAD) + good_f,
            good_d[:net_wire.FRAME_SIZE] + good_f,
            good_d[:net_wire.FRAME_SIZE] + good_f + good_d,
            good_d[net_wire.FRAME_SIZE:] + good_f,
            _pack_fire(head=HEAD + 1) + good_f,
            good_d + _pack_fire(tail=TAIL + 1) + good_d,
            _pack_fire(tail=net_dual_wire.TAIL),
            _pack_fire(seat=0),
            _pack_fire(seat=9),
            _pack_fire(seconds=-1),
            _pack_fire(kind=-1),
            _pack_fire(kind=5),
            good_d[:-4] + struct.pack("<i", net_dual_wire.TAIL + 1) + good_f,
            good_d[:8] + struct.pack("<i", 9) + good_d[12:],
        ]
        for idx, blob in enumerate(bad_cases):
            with self.subTest(corrupt=idx):
                with self.assertRaises(ValueError):
                    split(blob)

    def test_truncation_rejected(self) -> None:
        d = _pack_dual(2)
        f = _pack_fire(seat=3, seconds=12, kind=1)
        for prefix in (b"", d, f):
            for cut in (1, 3, 4, 72, 156, 159):
                with self.subTest(prefix=len(prefix), fire_cut=cut):
                    with self.assertRaises(ValueError):
                        split(prefix + f[:cut])
            for cut in (1, 3, 4, 131, 132, 136, 264, 267):
                with self.subTest(prefix=len(prefix), dual_cut=cut):
                    with self.assertRaises(ValueError):
                        split(prefix + d[:cut])


if __name__ == "__main__":
    unittest.main()
