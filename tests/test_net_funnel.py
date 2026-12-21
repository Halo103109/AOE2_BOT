"""Synthetic unit tests for tools.net_funnel."""

from __future__ import annotations

import struct
import unittest
from unittest import mock

from tools import net_decode, net_per, net_proof, net_wire
from tools.net_funnel import summary

MODEL = {
    "w1": [[1, -2, 3, 0, 2, -1, 1, 2, 0, 1, -1, 2], [-1, 2, 1, 3, -2, 2, 0, -1, 1, 0, 2, -1]],
    "b1": [5, -3],
    "w2": [[2, -1], [-2, 3], [1, 2], [3, 1]],
    "b2": [10, -5, 7, 0],
}
PROBE = list(net_per.PROBES[-1])
X1 = [3, 1, 0, 2, 4, 0, 1, 0, 0, 8, 0, 8]
X2 = [0, 5, 2, 1, 0, 6, 3, 2, 8, 0, 8, 8]
X3 = [2, 2, 4, 0, 1, 2, 5, 1, 0, 0, 0, 0]
X4 = [1, 0, 3, 1, 2, 1, 0, 4, 0, 0, 8, 8]

_ROW_KEYS = {
    "seat", "calls", "eligible", "changed", "receipts", "issued_all", "issued",
    "pending", "first_call_s", "first_change_s", "first_issue_s",
    "distinct_inputs", "by_pair",
}
_PAIR_KEYS = {"old", "want", "calls", "receipts", "issued_all"}


def _pack(kind: int, seat: int = 1, sec: int = 3, **kw: object) -> bytes:
    x = list(kw.pop("x", PROBE if kind == 1 else X1))
    scores = list(kw.pop("scores", net_decode.score(MODEL, x)))
    base = (
        {"target": 0, "ack": 2, "first": -1, "win": -1, "old": -1, "want": -1,
         "changed": -1, "count": -1, "calls": 0, "changes": 0, "issued": 0, "issued_all": 0}
        if kind == 1 else
        {"target": 2 if seat != 2 else 3, "ack": 2, "first": 15, "win": 12, "old": 38, "want": 93,
         "changed": 1, "count": 0 if kind == 2 else 1,
         "calls": 1, "changes": 1, "issued": int(kind == 3), "issued_all": int(kind == 3)}
    )
    base.update(kw)
    return struct.pack(
        "<33i", net_wire.HEAD, kind, seat, sec, base["target"], base["ack"],
        *x, *scores, base["first"], base["win"], base["old"], base["want"],
        base["changed"], base["count"], base["calls"], base["changes"],
        base["issued"], base["issued_all"], net_wire.TAIL,
    )


class TestNetFunnel(unittest.TestCase):
    def test_empty_and_type_checks(self) -> None:
        self.assertEqual(summary(b"", MODEL), [])
        with self.assertRaises(TypeError):
            summary("bad", MODEL)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            summary(b"", {"w1": [[1]], "b1": [0], "w2": [[1]] * 4, "b2": [0] * 4})

    def test_interleaved_seats_cancellations_missing_receipts_and_multimatch(self) -> None:
        raw = b"".join([
            _pack(1, seat=4, sec=3),
            _pack(1, seat=7, sec=4, target=-1),
            _pack(1, seat=1, sec=3),
            # Seat 4 call 1: eligible unchanged (4 -> 4), receipt count=1 (issued_all only)
            _pack(2, seat=4, sec=200, target=8, x=X1, first=15, win=15, old=4, want=4,
                  changed=0, calls=1, changes=0, issued=0, issued_all=0),
            # Interleaved Seat 7 call 1: ineligible (first=-1)
            _pack(2, seat=7, sec=190, target=2, x=X3, first=-1, win=-1, old=0, want=0,
                  changed=0, calls=1, changes=0, issued=0, issued_all=0),
            _pack(3, seat=4, sec=201, target=8, x=X1, first=15, win=15, old=4, want=4,
                  changed=0, count=1, calls=1, changes=0, issued=0, issued_all=1),
            # Seat 4 call 2: eligible changed (93 -> 38), missing receipt (superseded by call 3)
            _pack(2, seat=4, sec=205, target=6, x=X2, first=14, win=11, old=93, want=38,
                  changed=1, calls=2, changes=1, issued=0, issued_all=1),
            # Interleaved Seat 7 call 2: eligible changed (7 -> 4), cancelled receipt (count=0)
            _pack(2, seat=7, sec=208, target=2, x=X2, first=13, win=10, old=7, want=4,
                  changed=1, calls=2, changes=1, issued=0, issued_all=0),
            # Seat 4 call 3: eligible changed (38 -> 93), cancelled receipt (count=0)
            _pack(2, seat=4, sec=210, target=8, x=X3, first=15, win=12, old=38, want=93,
                  changed=1, calls=3, changes=2, issued=0, issued_all=1),
            _pack(3, seat=7, sec=209, target=2, x=X2, first=13, win=10, old=7, want=4,
                  changed=1, count=0, calls=2, changes=1, issued=0, issued_all=0),
            _pack(3, seat=4, sec=211, target=8, x=X3, first=15, win=12, old=38, want=93,
                  changed=1, count=0, calls=3, changes=2, issued=0, issued_all=1),
            # Seat 4 call 4: repeat input X1, changed (38 -> 93), receipt count=1 at 216s
            _pack(2, seat=4, sec=215, target=5, x=X1, first=15, win=12, old=38, want=93,
                  changed=1, calls=4, changes=3, issued=0, issued_all=1),
            _pack(3, seat=4, sec=216, target=5, x=X1, first=15, win=12, old=38, want=93,
                  changed=1, count=1, calls=4, changes=3, issued=1, issued_all=2),
            # Seat 4 call 5: ineligible with new input X4 (excluded from by_pair)
            _pack(2, seat=4, sec=220, target=5, x=X4, first=-1, win=-1, old=0, want=0,
                  changed=0, calls=5, changes=3, issued=1, issued_all=2),
            # Seat 4 call 6: eligible unchanged (7 -> 7), trailing missing receipt before match 2
            _pack(2, seat=4, sec=225, target=5, x=X2, first=12, win=12, old=7, want=7,
                  changed=0, calls=6, changes=3, issued=1, issued_all=2),
            # Match 2 for Seat 4 starting at sec=0 (checks 0s timestamps are not treated as None)
            _pack(1, seat=4, sec=0),
            _pack(2, seat=4, sec=0, target=3, x=X4, first=14, win=10, old=4, want=38,
                  changed=1, calls=1, changes=1, issued=0, issued_all=0),
            _pack(3, seat=4, sec=0, target=3, x=X4, first=14, win=10, old=4, want=38,
                  changed=1, count=1, calls=1, changes=1, issued=1, issued_all=1),
            _pack(2, seat=4, sec=5, target=3, x=X1, first=14, win=10, old=4, want=38,
                  changed=1, calls=2, changes=2, issued=1, issued_all=1),
            _pack(3, seat=4, sec=6, target=3, x=X1, first=14, win=10, old=4, want=38,
                  changed=1, count=1, calls=2, changes=2, issued=2, issued_all=2),
        ])

        got = summary(memoryview(bytearray(raw)), MODEL)
        expected = [
            {
                "seat": 4,
                "calls": 6,
                "eligible": 5,
                "changed": 3,
                "receipts": 3,
                "issued_all": 2,
                "issued": 1,
                "pending": 2,
                "first_call_s": 200,
                "first_change_s": 205,
                "first_issue_s": 216,
                "distinct_inputs": 4,
                "by_pair": [
                    {"old": 4, "want": 4, "calls": 1, "receipts": 1, "issued_all": 1},
                    {"old": 7, "want": 7, "calls": 1, "receipts": 0, "issued_all": 0},
                    {"old": 38, "want": 93, "calls": 2, "receipts": 2, "issued_all": 1},
                    {"old": 93, "want": 38, "calls": 1, "receipts": 0, "issued_all": 0},
                ],
            },
            {
                "seat": 7,
                "calls": 2,
                "eligible": 1,
                "changed": 1,
                "receipts": 1,
                "issued_all": 0,
                "issued": 0,
                "pending": 0,
                "first_call_s": 190,
                "first_change_s": 208,
                "first_issue_s": None,
                "distinct_inputs": 2,
                "by_pair": [
                    {"old": 7, "want": 4, "calls": 1, "receipts": 1, "issued_all": 0},
                ],
            },
            {
                "seat": 1,
                "calls": 0,
                "eligible": 0,
                "changed": 0,
                "receipts": 0,
                "issued_all": 0,
                "issued": 0,
                "pending": 0,
                "first_call_s": None,
                "first_change_s": None,
                "first_issue_s": None,
                "distinct_inputs": 0,
                "by_pair": [],
            },
            {
                "seat": 4,
                "calls": 2,
                "eligible": 2,
                "changed": 2,
                "receipts": 2,
                "issued_all": 2,
                "issued": 2,
                "pending": 0,
                "first_call_s": 0,
                "first_change_s": 0,
                "first_issue_s": 0,
                "distinct_inputs": 2,
                "by_pair": [
                    {"old": 4, "want": 38, "calls": 2, "receipts": 2, "issued_all": 2},
                ],
            },
        ]
        self.assertEqual(got, expected)
        for row in got:
            self.assertEqual(set(row), _ROW_KEYS)
            self.assertEqual(row["pending"], row["eligible"] - row["receipts"])
            for item in row["by_pair"]:
                self.assertEqual(set(item), _PAIR_KEYS)

    def test_ineligible_only_session(self) -> None:
        raw = b"".join([
            _pack(1, seat=2, sec=3),
            _pack(2, seat=2, sec=95, target=1, x=X1, first=-1, win=-1, old=0, want=0,
                  changed=0, calls=1, changes=0, issued=0, issued_all=0),
            _pack(2, seat=2, sec=100, target=1, x=X1, first=-1, win=-1, old=0, want=0,
                  changed=0, calls=2, changes=0, issued=0, issued_all=0),
        ])
        self.assertEqual(summary(raw, MODEL), [{
            "seat": 2,
            "calls": 2,
            "eligible": 0,
            "changed": 0,
            "receipts": 0,
            "issued_all": 0,
            "issued": 0,
            "pending": 0,
            "first_call_s": 95,
            "first_change_s": None,
            "first_issue_s": None,
            "distinct_inputs": 1,
            "by_pair": [],
        }])

    def test_precheck_audit_runs_and_rejects_invalid_logs(self) -> None:
        k1 = _pack(1, seat=2, sec=10)
        k2 = _pack(2, seat=2, sec=20, target=5, x=X1, calls=1, changes=1, issued=0, issued_all=0)
        k3 = _pack(3, seat=2, sec=20, target=5, x=X1, count=1, calls=1, changes=1, issued=1, issued_all=1)
        bad_scores = [v + 1 for v in net_decode.score(MODEL, X1)]
        bad_cases = {
            "bad_probe_scores": _pack(1, seat=2, scores=[v + 1 for v in net_decode.score(MODEL, PROBE)]),
            "kind2_before_kind1": k2,
            "kind3_without_kind2": k1 + k3,
            "kind3_after_ineligible": k1 + _pack(
                2, seat=2, sec=20, target=5, first=-1, win=-1, old=0, want=0,
                changed=0, calls=1, changes=0, issued=0, issued_all=0,
            ) + _pack(
                3, seat=2, sec=20, target=5, first=-1, win=-1, old=0, want=0,
                changed=0, count=0, calls=1, changes=0, issued=0, issued_all=0,
            ),
            "duplicate_kind3": k1 + k2 + k3 + _pack(
                3, seat=2, sec=20, target=5, x=X1, count=0, calls=1, changes=1, issued=1, issued_all=1,
            ),
            "score_mismatch": k1 + _pack(2, seat=2, sec=20, target=5, x=X1, scores=bad_scores, calls=1, changes=1),
            "counter_mismatch": k1 + _pack(2, seat=2, sec=20, target=5, x=X1, calls=2, changes=1),
            "sec_backwards": k1 + k2 + _pack(
                3, seat=2, sec=19, target=5, x=X1, count=1, calls=1, changes=1, issued=1, issued_all=1,
            ),
            "k3_pair_mismatch": k1 + k2 + _pack(
                3, seat=2, sec=20, target=5, x=X1, want=7, count=1, calls=1, changes=1, issued=1, issued_all=1,
            ),
            "truncated_tail": k1 + k2[:16],
        }
        for name, raw in bad_cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                summary(raw, MODEL)

        with mock.patch.object(net_proof, "audit", side_effect=ValueError("audit gate")) as m:
            with self.assertRaisesRegex(ValueError, "audit gate"):
                summary(k1 + k2 + k3, MODEL)
            m.assert_called_once_with(k1 + k2 + k3, MODEL)


if __name__ == "__main__":
    unittest.main()
