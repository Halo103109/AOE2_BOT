"""Offline unit tests for tools.net_house_wire."""

from __future__ import annotations

import struct
import unittest

from tools import (
    net_arc_per, net_arc_wire, net_dual_wire, net_early_per, net_early_wire,
    net_fire_wire, net_house_wire as wire, net_housing_audit as audit,
    net_raid_wire, net_wire,
)


def _row(seconds: int, seat: int = 1, arm: int = 0, **over: int) -> dict[str, int]:
    row = {
        'seat': seat, 'seconds': seconds, 'arm': arm, 'headroom': 5, 'cap_left': 50,
        'queued': 1, 'houses': 2, 'total': 2, 'wood': 100, 'can': 1,
        'attempts': 0, 'failures': 0, 'denied': 0, 'retries': 0,
    }
    row.update(over)
    return row


def _pack(row: dict[str, int], *, head: int = wire.HEAD, tail: int = wire.TAIL) -> bytes:
    return wire.FRAME.pack(head, *(row[k] for k in wire.FIELDS), tail)


def _legacy_frames() -> tuple[bytes, bytes, bytes, bytes, bytes]:
    dual = (
        struct.pack('<33i', net_wire.HEAD, 1, 1, 0, 0, 2, *([0] * 26), net_wire.TAIL)
        + struct.pack('<34i', net_dual_wire.HEAD, *([0] * 32), net_dual_wire.TAIL)
    )
    fire = struct.pack('<40i', net_fire_wire.HEAD, 1, 5, 0, *([0] * 35), net_fire_wire.TAIL)
    early = net_early_wire.SIZE.pack(
        net_early_per.HEAD, 1, 3, 0, 0, *([0] * 36), net_early_per.HEAD + 1)
    raid = net_raid_wire.FORMAT[net_raid_wire.ALIGNED_RAID].pack(
        net_raid_wire.ALIGNED_RAID, 1, 10, 1, *([0] * 49), net_raid_wire.ALIGNED_RAID + 1)
    arc = net_arc_wire.FRAME.pack(
        net_arc_per.HEAD, 1, 10, 1, 1, 0, 0, 1, *([0] * 28), net_arc_per.HEAD + 1)
    return dual, fire, early, raid, arc


class HouseWireTests(unittest.TestCase):
    def test_empty_constants_and_type_errors(self) -> None:
        self.assertEqual((wire.HEAD, wire.TAIL, wire.FRAME_SIZE, len(wire.FIELDS)),
                         (74021601, 74021602, 64, 14))
        for empty in (b'', bytearray(), memoryview(b'')):
            self.assertEqual(wire.split(empty), (b'', []))
        for bad in (None, 'abc', [1, 2], 7):
            with self.assertRaises(TypeError):
                wire.split(bad)  # type: ignore[arg-type]

    def test_interleaved_legacy_and_multi_seat_arms(self) -> None:
        dual, fire, early, raid, arc = _legacy_frames()
        r1 = _row(10, seat=1, arm=0, headroom=-3, cap_left=-2, attempts=2, failures=1, retries=1)
        r2 = _row(0, seat=2, arm=1, headroom=0, cap_left=4, attempts=3, failures=2, denied=1, retries=1)
        r3 = _row(11, seat=1, arm=0, headroom=2, cap_left=-1, attempts=3, failures=2, retries=2)
        r4 = _row(1, seat=2, arm=1, headroom=1, cap_left=3, attempts=3, failures=2, denied=1, retries=2)
        r5 = _row(5, seat=3, arm=2, headroom=0, cap_left=0)
        blob = b''.join([dual, _pack(r1), fire, _pack(r2), early, raid, _pack(r3), arc, _pack(r4), _pack(r5)])
        legacy, rows = wire.split(memoryview(bytearray(blob)))
        self.assertEqual(legacy, dual + fire + early + raid + arc)
        self.assertEqual(rows, [r1, r2, r3, r4, r5])
        self.assertEqual(wire.split(legacy), (legacy, []))
        net_arc_wire.split(legacy)
        stripped = [{k: row[k] for k in audit.INPUT_FIELDS} for row in rows]
        summary = {item['seat']: item for item in audit.summarize(stripped)}
        self.assertEqual((summary[1]['pop_cap_seconds'], summary[2]['housing_short_seconds']), (1, 1))

    def test_rejects_truncation_unknown_magic_and_bad_legacy(self) -> None:
        dual, _, _, _, arc = _legacy_frames()
        good = _pack(_row(1))
        for bad in (
            b'\x01\x02\x03', good[:4], good[:-1], good + b'\x00', dual[:-1],
            struct.pack('<i', 74021600) + b'\x00' * 60,
            _pack(_row(1), tail=wire.TAIL + 1),
            good + arc,
            good + dual[:-1] + b'\xff',
        ):
            with self.assertRaises(ValueError):
                wire.split(bad)

    def test_rejects_arm_errors_and_retries_violations(self) -> None:
        for bad in (
            _pack(_row(1, arm=-1)),
            _pack(_row(1, arm=3)),
            _pack(_row(1, seat=1, arm=0)) + _pack(_row(2, seat=1, arm=1)),
            _pack(_row(1, seat=1, arm=2)) + _pack(_row(1, seat=2, arm=0)) + _pack(_row(2, seat=1, arm=0)),
            _pack(_row(1, attempts=2, failures=1, retries=-1)),
            _pack(_row(1, attempts=2, failures=1, retries=2)),
            _pack(_row(1, attempts=3, failures=2, retries=2)) + _pack(_row(2, attempts=4, failures=3, retries=1)),
        ):
            with self.assertRaises(ValueError):
                wire.split(bad)

    def test_rejects_housing_audit_violations(self) -> None:
        for bad in (
            _pack(_row(1, seat=0)), _pack(_row(1, seat=9)), _pack(_row(-1)),
            _pack(_row(1, wood=-1)), _pack(_row(1, can=2)),
            _pack(_row(1, houses=3, total=2)),
            _pack(_row(1, attempts=1, failures=2)),
            _pack(_row(1, attempts=2, failures=1, denied=2)),
            _pack(_row(5)) + _pack(_row(5)), _pack(_row(5)) + _pack(_row(4)),
            _pack(_row(1, attempts=2, failures=1, denied=1)) + _pack(_row(2, attempts=1, failures=1, denied=1)),
            _pack(_row(1, attempts=2, failures=2, denied=1)) + _pack(_row(2, attempts=2, failures=1, denied=1)),
            _pack(_row(1, attempts=2, failures=2, denied=2)) + _pack(_row(2, attempts=2, failures=2, denied=1)),
        ):
            with self.assertRaises(ValueError):
                wire.split(bad)


if __name__ == '__main__':
    unittest.main()
