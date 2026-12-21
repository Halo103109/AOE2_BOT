"""Unit tests for tools.net_fire_boundary."""

from __future__ import annotations

import struct
import unittest

from tools import net_fire_vector as vec, net_fire_wire as wire
from tools.net_fire_boundary import REASONS, summarize


def _frame(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "seat": 1, "seconds": 60, "kind": 4, "serial": 1, "group": 1,
        "mode": 0, "n": 4, "majority": 4, "unit": 448, "upgrade": 448,
        "fort": 109, "reach": 600, "crew": 1, "army": 2, "total": 5,
        "distance": 600, "ack": 0,
    }
    base.update(overrides)
    return base


def _pack(**overrides: object) -> bytes:
    d = _frame(**overrides)
    return struct.pack(
        "<40i", wire.HEAD, d["seat"], d["seconds"], d["kind"], d["serial"],
        d["group"], d["n"], d["majority"], d["unit"], d["upgrade"], d["fort"],
        d["reach"], d["distance"], d["crew"], d["total"], d["army"], d["mode"],
        d["ack"], *([-1] * 12), *([-1] * 4), 0, 0, 0, 0, 0, wire.TAIL,
    )


def _zeros(**updates: int) -> dict[str, int]:
    return {**dict.fromkeys(REASONS, 0), **updates}


class NetFireBoundaryTests(unittest.TestCase):
    def test_empty_filtering_and_wire_split(self) -> None:
        self.assertEqual(REASONS, (
            "mode", "n", "majority", "upgrade", "unit",
            "fort", "reach", "crew", "army", "workers", "distance",
        ))
        empty = summarize([])
        self.assertEqual(empty, {"sampled": 0, "eligible": 0, "first": _zeros(), "overlap": _zeros()})
        self.assertEqual((list(empty["first"]), list(empty["overlap"])), (list(REASONS), list(REASONS)))

        blob = b"".join((
            _pack(kind=0, fort=-1), _pack(kind=1, fort=109),
            _pack(kind=2, fort=109, mode=2), _pack(kind=3, fort=79, reach=900),
            _pack(kind=4, fort=-1, mode=2), _pack(kind=4, fort=0, mode=2),
            _pack(kind=4, fort=109, reach=600, crew=0),
            _pack(kind=4, fort=79, reach=900, distance=900),
        ))
        _, records = wire.split(blob)
        snap = [dict(r) for r in records]
        want = {"sampled": 2, "eligible": 1, "first": _zeros(reach=1), "overlap": _zeros(reach=1)}
        self.assertEqual(summarize(records), want)
        self.assertEqual(summarize(r for r in records), want)
        self.assertEqual(records, snap)

    def test_isolated_reasons_and_domain_boundaries(self) -> None:
        valid = [
            _frame(mode=0, n=1, majority=1, unit=448, upgrade=448, fort=109, reach=600, crew=0, army=0, total=0, distance=350),
            _frame(mode=1, n=8, majority=8, unit=38, upgrade=38, fort=79, reach=800, crew=1, army=4, total=10, distance=1300),
            _frame(mode=1, n=4, majority=4, unit=4, upgrade=4, fort=82, reach=800, crew=0, army=0, total=6, distance=550),
            _frame(mode=0, n=2, majority=2, unit=7, upgrade=7, fort=109, reach=600, crew=1, army=4, total=4, distance=1100),
        ]
        for rec in valid:
            self.assertIsNotNone(vec.derive(rec))
        self.assertEqual(summarize(valid), {"sampled": 4, "eligible": 4, "first": _zeros(), "overlap": _zeros()})

        cases = (
            ("mode", {"mode": -1}), ("mode", {"mode": 2}),
            ("n", {"n": 0, "majority": 0}), ("n", {"n": 9, "majority": 9}),
            ("majority", {"n": 4, "majority": 3}),
            ("upgrade", {"unit": 448, "upgrade": 546}),
            ("unit", {"unit": 93, "upgrade": 93}),
            ("fort", {"fort": 234, "reach": 800, "distance": 800}),
            ("reach", {"fort": 109, "reach": 800, "distance": 800}),
            ("reach", {"fort": 82, "reach": 600, "distance": 600}),
            ("crew", {"crew": 2}),
            ("army", {"army": -1, "total": 2}), ("army", {"army": 5, "total": 8}),
            ("workers", {"army": 2, "total": 1}), ("workers", {"army": 2, "total": 9}),
            ("distance", {"distance": 349}), ("distance", {"distance": 1101}),
        )
        for reason, overrides in cases:
            rec = _frame(**overrides)
            with self.subTest(reason=reason, overrides=overrides):
                self.assertIsNone(vec.derive(rec))
                self.assertEqual(summarize([rec]), {
                    "sampled": 1, "eligible": 0,
                    "first": _zeros(**{reason: 1}), "overlap": _zeros(**{reason: 1}),
                })

    def test_overlap_precedence_and_type_guards(self) -> None:
        records = [
            _frame(),
            _frame(n=9, majority=4, unit=93, upgrade=94),
            _frame(unit=93, upgrade=94, fort=234, reach=800, distance=1301),
            _frame(army=5, total=12),
            _frame(mode=2, n=0, majority=1, unit=93, upgrade=94, fort=79, reach=900, crew=-1, army=5, total=12, distance=1401),
        ]
        got = summarize(records)
        self.assertEqual(got, {
            "sampled": 5, "eligible": 1,
            "first": _zeros(mode=1, n=1, upgrade=1, army=1),
            "overlap": _zeros(
                mode=1, n=2, majority=2, upgrade=3, unit=3,
                fort=1, reach=1, crew=1, army=2, workers=2, distance=2,
            ),
        })
        self.assertEqual(sum(got["first"].values()) + got["eligible"], got["sampled"])
        for bad in ("bad", b"raw", {"kind": 4}):
            with self.assertRaises(TypeError):
                summarize(bad)  # type: ignore[arg-type]
        for bad_rec in (123, _frame(fort=True), _frame(mode=True)):
            with self.assertRaises(TypeError):
                summarize([bad_rec])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
