"""Synthetic unit tests for tools.net_outcomes.

These tests verify troop-count time-series auditing only; post-order changes in
x[3] (capped at 15) are time-series evidence, not order completion attribution.
"""

from __future__ import annotations

import json
import struct
import unittest
from unittest import mock

from tools import net_outcomes, net_wire
from tools.net_outcomes import summarize


class _SubInt(int):
    pass


def _pack(
    kind: int,
    *,
    seat: int = 1,
    seconds: int = 100,
    skirm: int = 0,
    archer: int = 6,
    enemy_skirm: int = 3,
    first: int = 15,
    win: int = 15,
    old: int = 4,
    want: int = 7,
    changed: int = 1,
    count: int | None = None,
    calls: int = 10,
    changes: int = 4,
    issued: int = 2,
    issued_all: int = 4,
) -> bytes:
    """Pack a single valid <33i wire frame for synthetic trace construction."""
    if kind == 1:
        x = [0, 0, 0, 13, 0, 0, 11, 12, 0, 8, 0, 8]
        scores = [10, 20, 30, 40]
        return struct.pack(
            "<33i",
            net_wire.HEAD, 1, seat, seconds, 0, 2,
            *x, *scores, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0,
            net_wire.TAIL,
        )
    target = 2 if seat != 2 else 1
    x = [0, 0, archer, skirm, 0, 0, 4, enemy_skirm, 0, 0, 0, 0]
    scores = [0, -100, 100, 200]
    cnt = (0 if kind == 2 else 1) if count is None else count
    return struct.pack(
        "<33i",
        net_wire.HEAD, kind, seat, seconds, target, 2,
        *x, *scores, first, win, old, want, changed, cnt,
        calls, changes, issued, issued_all,
        net_wire.TAIL,
    )


class NetOutcomesTests(unittest.TestCase):
    def test_empty_and_buffer_types_and_json_serializable(self) -> None:
        self.assertEqual(summarize(b""), [])
        raw = b"".join([
            _pack(1, seat=2, seconds=3),
            _pack(2, seat=2, seconds=100, skirm=2),
            _pack(3, seat=2, seconds=100, skirm=2),
            _pack(2, seat=2, seconds=125, skirm=3),
            _pack(2, seat=2, seconds=140, skirm=4),
        ])
        out_bytes = summarize(raw)
        self.assertEqual(summarize(bytearray(raw)), out_bytes)
        self.assertEqual(summarize(memoryview(raw)), out_bytes)
        encoded = json.dumps(out_bytes, allow_nan=False)
        self.assertEqual(json.loads(encoded), out_bytes)
        self.assertEqual(
            out_bytes,
            [{
                "seat": 2,
                "horizon": 40,
                "last_seconds": 140,
                "skirm_issued": 1,
                "totals": {
                    "orders": 1,
                    "observed": 1,
                    "gained": 1,
                    "overlap": 0,
                    "censored": 0,
                    "saturated": 0,
                },
                "orders": [{
                    "seconds": 100,
                    "start_skirm": 2,
                    "first_gain_s": 25,
                    "last_skirm": 4,
                    "observations": 2,
                    "overlap": False,
                    "censored": False,
                    "saturated": False,
                }],
            }],
        )

    def test_multi_seat_sorted_and_isolated(self) -> None:
        raw = b"".join([
            # Interleaved seats 7, 1, 4 (reverse/unsorted encounter order)
            _pack(1, seat=7, seconds=3),
            _pack(1, seat=1, seconds=3),
            _pack(1, seat=4, seconds=3),
            # Seat 7: one redirected order at t=200, skirm 1 -> 0 -> 2 at +30s
            _pack(2, seat=7, seconds=200, skirm=1),
            _pack(3, seat=7, seconds=200, skirm=1),
            # Seat 1: native skirm order at t=195 (must NOT overlap seat 7!)
            _pack(3, seat=1, seconds=195, skirm=5, old=7, want=7, changed=0),
            # Seat 1: kind=2 observation at t=205 with skirm=15 (must NOT affect seat 7!)
            _pack(2, seat=1, seconds=205, skirm=15),
            # Seat 7: dip then net gain at +30s, then drop back to 1 at +40s
            _pack(2, seat=7, seconds=210, skirm=0),
            _pack(2, seat=7, seconds=230, skirm=2),
            _pack(2, seat=7, seconds=240, skirm=1),
            # Seat 4: only kind=1 (no orders, still reported in sorted seat order)
        ])
        got = summarize(raw, horizon=40)
        self.assertEqual([row["seat"] for row in got], [1, 4, 7])
        self.assertEqual(got[0], {
            "seat": 1,
            "horizon": 40,
            "last_seconds": 205,
            "skirm_issued": 1,
            "totals": {
                "orders": 0, "observed": 0, "gained": 0,
                "overlap": 0, "censored": 0, "saturated": 0,
            },
            "orders": [],
        })
        self.assertEqual(got[1], {
            "seat": 4,
            "horizon": 40,
            "last_seconds": 3,
            "skirm_issued": 0,
            "totals": {
                "orders": 0, "observed": 0, "gained": 0,
                "overlap": 0, "censored": 0, "saturated": 0,
            },
            "orders": [],
        })
        self.assertEqual(got[2], {
            "seat": 7,
            "horizon": 40,
            "last_seconds": 240,
            "skirm_issued": 1,
            "totals": {
                "orders": 1, "observed": 1, "gained": 1,
                "overlap": 0, "censored": 0, "saturated": 0,
            },
            "orders": [{
                "seconds": 200,
                "start_skirm": 1,
                "first_gain_s": 30,
                "last_skirm": 1,
                "observations": 3,
                "overlap": False,
                "censored": False,
                "saturated": False,
            }],
        })

    def test_exact_boundaries_for_window_and_censoring(self) -> None:
        # Horizon = 40, order at t=100:
        # - delta=0 (t=100) excluded
        # - delta=40 (t=140) included
        # - delta=41 (t=141) excluded
        raw_exact = b"".join([
            _pack(1, seat=3, seconds=3),
            _pack(3, seat=3, seconds=100, skirm=2),
            # Same-second kind=2 AFTER kind=3 must be excluded (delta == 0)
            _pack(2, seat=3, seconds=100, skirm=15),
            # Exactly at horizon boundary: included
            _pack(2, seat=3, seconds=140, skirm=3),
            # One second past horizon: excluded (would otherwise set saturated & change last)
            _pack(2, seat=3, seconds=141, skirm=15),
        ])
        got = summarize(raw_exact, horizon=40)[0]
        self.assertEqual(got["orders"], [{
            "seconds": 100,
            "start_skirm": 2,
            "first_gain_s": 40,
            "last_skirm": 3,
            "observations": 1,
            "overlap": False,
            "censored": False,
            "saturated": False,
        }])

        # Censoring exact boundary: last_seconds == t0 + horizon -> NOT censored
        raw_uncensored_edge = b"".join([
            _pack(1, seat=3, seconds=3),
            _pack(3, seat=3, seconds=100, skirm=2),
            # kind=3 at t=140 advances last_seconds to 140 but is NOT a kind=2 observation
            _pack(3, seat=3, seconds=140, skirm=9, old=4, want=4, changed=0),
        ])
        edge_ok = summarize(raw_uncensored_edge, horizon=40)[0]
        self.assertEqual(edge_ok["last_seconds"], 140)
        self.assertEqual(edge_ok["orders"], [{
            "seconds": 100,
            "start_skirm": 2,
            "first_gain_s": None,
            "last_skirm": None,
            "observations": 0,
            "overlap": False,
            "censored": False,
            "saturated": False,
        }])
        self.assertEqual(edge_ok["totals"]["observed"], 0)
        self.assertEqual(edge_ok["totals"]["censored"], 0)

        # Censoring 1s short: last_seconds == t0 + horizon - 1 -> censored
        raw_censored = b"".join([
            _pack(1, seat=3, seconds=3),
            _pack(3, seat=3, seconds=100, skirm=2),
            _pack(2, seat=3, seconds=139, skirm=2),
        ])
        cens = summarize(raw_censored, horizon=40)[0]
        self.assertEqual(cens["last_seconds"], 139)
        self.assertTrue(cens["orders"][0]["censored"])
        self.assertEqual(cens["totals"]["censored"], 1)

        # Horizon = 1 minimal positive horizon
        raw_h1 = b"".join([
            _pack(3, seat=5, seconds=10, skirm=4),
            _pack(2, seat=5, seconds=11, skirm=5),
            _pack(2, seat=5, seconds=12, skirm=6),
        ])
        h1 = summarize(raw_h1, horizon=1)[0]
        self.assertEqual(h1["orders"][0]["first_gain_s"], 1)
        self.assertEqual(h1["orders"][0]["last_skirm"], 5)
        self.assertEqual(h1["orders"][0]["observations"], 1)
        self.assertFalse(h1["orders"][0]["censored"])

    def test_overlap_forward_backward_boundaries_and_non_overlapping_types(self) -> None:
        # Horizon = 40; inspect overlap from earlier, later, and exact +/-40s boundaries.
        raw = b"".join([
            _pack(1, seat=2, seconds=3),
            # Order A at t=100: isolated from native order at t=59 (-41s) and t=141 (+41s)
            _pack(3, seat=2, seconds=59, skirm=1, old=7, want=7, changed=0),
            # Non-issued count=0 and non-skirm want=4 inside window must NOT cause overlap
            _pack(3, seat=2, seconds=90, skirm=1, old=7, want=7, changed=0, count=0),
            _pack(3, seat=2, seconds=95, skirm=1, old=4, want=4, changed=0, count=1),
            _pack(2, seat=2, seconds=100, skirm=1, old=4, want=7, changed=1),
            _pack(3, seat=2, seconds=100, skirm=1),  # Order A
            _pack(3, seat=2, seconds=141, skirm=1, old=7, want=7, changed=0),
            # Order B at t=300: overlapped by native want=7 at exactly t=260 (-40s)
            _pack(3, seat=2, seconds=260, skirm=2, old=7, want=7, changed=0),
            _pack(3, seat=2, seconds=300, skirm=2),  # Order B
            # Order C at t=500: overlapped by queue-reordered want=7 at exactly t=540 (+40s)
            _pack(3, seat=2, seconds=500, skirm=2),  # Order C
            _pack(3, seat=2, seconds=540, skirm=2, first=15, win=12, old=38, want=7, changed=1),
            # Order D at t=700 and Order E at t=730: two redirects overlapping each other
            _pack(3, seat=2, seconds=700, skirm=2),  # Order D
            _pack(3, seat=2, seconds=730, skirm=2),  # Order E
            _pack(2, seat=2, seconds=800, skirm=3),
        ])
        got = summarize(raw, horizon=40)[0]
        self.assertEqual(got["skirm_issued"], 9)
        self.assertEqual(len(got["orders"]), 5)
        self.assertEqual([o["seconds"] for o in got["orders"]], [100, 300, 500, 700, 730])
        self.assertEqual(
            [o["overlap"] for o in got["orders"]],
            [False, True, True, True, True],
        )
        self.assertEqual(got["totals"]["orders"], 5)
        self.assertEqual(got["totals"]["overlap"], 4)

    def test_empty_observations_and_censored_empty(self) -> None:
        raw_empty = b"".join([
            _pack(1, seat=6, seconds=3),
            # Order 1 at t=100: no kind=2 in (100, 140], kind=2 at t=150 (not censored, empty obs)
            _pack(3, seat=6, seconds=100, skirm=3),
            _pack(2, seat=6, seconds=150, skirm=5),
            # Order 2 at t=200: log ends right at t=200 (censored, empty obs)
            _pack(3, seat=6, seconds=200, skirm=5),
        ])
        got = summarize(raw_empty, horizon=40)[0]
        self.assertEqual(got["totals"], {
            "orders": 2,
            "observed": 0,
            "gained": 0,
            "overlap": 0,
            "censored": 1,
            "saturated": 0,
        })
        self.assertEqual(got["orders"], [
            {
                "seconds": 100,
                "start_skirm": 3,
                "first_gain_s": None,
                "last_skirm": None,
                "observations": 0,
                "overlap": False,
                "censored": False,
                "saturated": False,
            },
            {
                "seconds": 200,
                "start_skirm": 5,
                "first_gain_s": None,
                "last_skirm": None,
                "observations": 0,
                "overlap": False,
                "censored": True,
                "saturated": False,
            },
        ])

        # Censored order that still has a partial observation before log end, plus t=0 order
        raw_partial = b"".join([
            _pack(3, seat=6, seconds=0, skirm=0),
            _pack(2, seat=6, seconds=20, skirm=0),
            _pack(3, seat=6, seconds=180, skirm=3),
            _pack(2, seat=6, seconds=200, skirm=4),
        ])
        got_partial = summarize(raw_partial, horizon=40)[0]
        self.assertEqual(got_partial["orders"][0], {
            "seconds": 0,
            "start_skirm": 0,
            "first_gain_s": None,
            "last_skirm": 0,
            "observations": 1,
            "overlap": False,
            "censored": False,
            "saturated": False,
        })
        self.assertEqual(got_partial["orders"][1], {
            "seconds": 180,
            "start_skirm": 3,
            "first_gain_s": 20,
            "last_skirm": 4,
            "observations": 1,
            "overlap": False,
            "censored": True,
            "saturated": False,
        })

    def test_same_timestamp_events(self) -> None:
        raw = b"".join([
            _pack(1, seat=2, seconds=3),
            # Two redirected orders at the exact same second t=100 -> must overlap each other
            _pack(2, seat=2, seconds=100, skirm=2),
            _pack(3, seat=2, seconds=100, skirm=2),
            _pack(3, seat=2, seconds=100, skirm=2),
            # Same-second kind=2 right after both orders -> excluded (delta == 0)
            _pack(2, seat=2, seconds=100, skirm=9),
            # Two kind=2 observations at the exact same future second t=115:
            # first stays 2, second rises to 3, then another at t=115 drops to 1
            _pack(2, seat=2, seconds=115, skirm=2),
            _pack(2, seat=2, seconds=115, skirm=3),
            _pack(2, seat=2, seconds=115, skirm=1),
            _pack(2, seat=2, seconds=140, skirm=1),
        ])
        got = summarize(raw, horizon=40)[0]
        self.assertEqual(got["totals"], {
            "orders": 2,
            "observed": 2,
            "gained": 2,
            "overlap": 2,
            "censored": 0,
            "saturated": 0,
        })
        for order in got["orders"]:
            self.assertEqual(order, {
                "seconds": 100,
                "start_skirm": 2,
                "first_gain_s": 15,
                "last_skirm": 1,
                "observations": 4,
                "overlap": True,
                "censored": False,
                "saturated": False,
            })

    def test_saturation_cases(self) -> None:
        raw = b"".join([
            _pack(1, seat=1, seconds=3),
            # Order 1 at t=100: starts at 14, hits 15 at +20s, drops to 14 at +35s -> saturated & gained
            _pack(3, seat=1, seconds=100, skirm=14),
            _pack(2, seat=1, seconds=120, skirm=15),
            _pack(2, seat=1, seconds=135, skirm=14),
            # Order 2 at t=200: starts at 15 (already saturated), obs stays 15 -> saturated, no gain possible
            _pack(3, seat=1, seconds=200, skirm=15),
            _pack(2, seat=1, seconds=220, skirm=15),
            # Order 3 at t=300: starts at 15 with empty obs & censored -> still saturated
            _pack(3, seat=1, seconds=300, skirm=15),
        ])
        got = summarize(raw, horizon=40)[0]
        self.assertEqual(got["totals"], {
            "orders": 3,
            "observed": 2,
            "gained": 1,
            "overlap": 0,
            "censored": 1,
            "saturated": 3,
        })
        self.assertEqual(got["orders"][0], {
            "seconds": 100,
            "start_skirm": 14,
            "first_gain_s": 20,
            "last_skirm": 14,
            "observations": 2,
            "overlap": False,
            "censored": False,
            "saturated": True,
        })
        self.assertEqual(got["orders"][1], {
            "seconds": 200,
            "start_skirm": 15,
            "first_gain_s": None,
            "last_skirm": 15,
            "observations": 1,
            "overlap": False,
            "censored": False,
            "saturated": True,
        })
        self.assertEqual(got["orders"][2], {
            "seconds": 300,
            "start_skirm": 15,
            "first_gain_s": None,
            "last_skirm": None,
            "observations": 0,
            "overlap": False,
            "censored": True,
            "saturated": True,
        })

    def test_redirect_filter_excludes_every_single_mismatch(self) -> None:
        raw = b"".join([
            _pack(1, seat=2, seconds=3),
            # Violates kind == 3
            _pack(2, seat=2, seconds=10, skirm=1, first=15, win=15, old=4, want=7, changed=1, count=1),
            # Violates count == 1
            _pack(3, seat=2, seconds=20, skirm=1, first=15, win=15, old=4, want=7, changed=1, count=0),
            # Violates first == 15
            _pack(3, seat=2, seconds=30, skirm=1, first=14, win=15, old=4, want=7, changed=1, count=1),
            # Violates win == 15
            _pack(3, seat=2, seconds=40, skirm=1, first=15, win=14, old=4, want=7, changed=1, count=1),
            # Violates first == win == 15 (both 14)
            _pack(3, seat=2, seconds=50, skirm=1, first=14, win=14, old=4, want=7, changed=1, count=1),
            # Violates old == 4
            _pack(3, seat=2, seconds=60, skirm=1, first=15, win=15, old=38, want=7, changed=1, count=1),
            # Violates want == 7
            _pack(3, seat=2, seconds=70, skirm=1, first=15, win=15, old=4, want=4, changed=1, count=1),
            # Violates changed == 1
            _pack(3, seat=2, seconds=80, skirm=1, first=15, win=15, old=4, want=7, changed=0, count=1),
        ])
        got = summarize(raw, horizon=40)[0]
        self.assertEqual(got["orders"], [])
        self.assertEqual(got["totals"]["orders"], 0)
        # 5 of the above have kind==3, count==1, want==7 (at 30, 40, 50, 60, 80)
        self.assertEqual(got["skirm_issued"], 5)

    def test_validation_and_wire_decode_delegation(self) -> None:
        for bad_type in (True, False, 40.0, "40", None, _SubInt(40)):
            with self.subTest(horizon=bad_type), self.assertRaises(TypeError):
                summarize(b"", horizon=bad_type)  # type: ignore[arg-type]

        for bad_val in (0, -1, -40):
            with self.subTest(horizon=bad_val), self.assertRaises(ValueError):
                summarize(b"", horizon=bad_val)

        # horizon must be keyword-only
        with self.assertRaises(TypeError):
            summarize(b"", 40)  # type: ignore[misc]

        # Non-bytes blob rejected via net_wire.decode
        with self.assertRaises(TypeError):
            summarize("bad")  # type: ignore[arg-type]

        # Truncated trailing bytes rejected (complete log required)
        good = _pack(1, seat=1, seconds=3)
        with self.assertRaises(ValueError):
            summarize(good + good[:16])

        # Non-monotonic per-seat seconds rejected
        bad_time = _pack(1, seat=1, seconds=10) + _pack(2, seat=1, seconds=9)
        with self.assertRaises(ValueError):
            summarize(bad_time)

        # Duplicate / late kind=1 for the same seat rejected
        dup_boot = _pack(1, seat=1, seconds=3) + _pack(1, seat=1, seconds=3)
        with self.assertRaises(ValueError):
            summarize(dup_boot)
        late_boot = _pack(2, seat=1, seconds=10) + _pack(1, seat=1, seconds=11)
        with self.assertRaises(ValueError):
            summarize(late_boot)

        # Verify tools.net_wire.decode is called directly rather than reimplemented
        with mock.patch.object(net_outcomes.net_wire, "decode", wraps=net_wire.decode) as spy:
            summarize(good, horizon=10)
            spy.assert_called_once_with(good)


if __name__ == "__main__":
    unittest.main()
