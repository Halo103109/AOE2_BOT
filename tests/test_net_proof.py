"""Synthetic unit tests for tools.net_proof."""

from __future__ import annotations

import struct
import unittest

from tools import net_decode, net_per, net_wire
from tools.net_proof import audit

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


class TestNetProof(unittest.TestCase):
    def test_empty_and_model_check(self) -> None:
        self.assertEqual(audit(b"", MODEL), [])
        with self.assertRaises(ValueError):
            audit(b"", {"w1": [[1]], "b1": [0], "w2": [[1]] * 4, "b2": [0] * 4})

    def test_multiplayer_multimatch_and_receipts(self) -> None:
        raw = b"".join([
            _pack(1, seat=4, sec=3),
            _pack(1, seat=7, sec=4, target=-1),
            _pack(1, seat=1, sec=3),
            # Seat 4 call 1: changed=1, executed count=1 (interleaved with seat 7)
            _pack(2, seat=4, sec=200, target=8, x=X1, calls=1, changes=1, issued=0, issued_all=0),
            _pack(2, seat=7, sec=190, target=2, x=X3, first=-1, win=-1, old=0, want=0,
                  changed=0, calls=1, changes=0, issued=0, issued_all=0),
            _pack(3, seat=4, sec=200, target=8, x=X1, count=1, calls=1, changes=1, issued=1, issued_all=1),
            # Seat 4 call 2: changed=1, suggestion unexecuted (no kind=3)
            _pack(2, seat=4, sec=205, target=6, x=X2, calls=2, changes=2, issued=1, issued_all=1),
            # Seat 4 call 3: changed=0, kind=3 count=1 -> issued_all +1, issued unchanged
            _pack(2, seat=4, sec=210, target=8, x=X3, first=15, win=15, old=4, want=4,
                  changed=0, calls=3, changes=2, issued=1, issued_all=1),
            _pack(3, seat=4, sec=211, target=8, x=X3, first=15, win=15, old=4, want=4,
                  changed=0, count=1, calls=3, changes=2, issued=1, issued_all=2),
            # Seat 4 call 4: changed=1, kind=3 count=0 -> no issued increment
            _pack(2, seat=4, sec=215, target=5, x=X1, calls=4, changes=3, issued=1, issued_all=2),
            _pack(3, seat=4, sec=215, target=5, x=X1, count=0, calls=4, changes=3, issued=1, issued_all=2),
            # Match 2 for seat 4: clock resets to 3s, new session appended in order
            _pack(1, seat=4, sec=3),
            _pack(2, seat=4, sec=100, target=3, x=X2, first=14, win=14, old=7, want=7,
                  changed=0, calls=1, changes=0, issued=0, issued_all=0),
        ])
        got = audit(memoryview(bytearray(raw)), MODEL)
        expected = [
            {"seat": 4, "calls": 4, "changes": 3, "issued": 1, "issued_all": 2, "inputs": [X1, X2, X3, X1]},
            {"seat": 7, "calls": 1, "changes": 0, "issued": 0, "issued_all": 0, "inputs": [X3]},
            {"seat": 1, "calls": 0, "changes": 0, "issued": 0, "issued_all": 0, "inputs": []},
            {"seat": 4, "calls": 1, "changes": 0, "issued": 0, "issued_all": 0, "inputs": [X2]},
        ]
        self.assertEqual(got, expected)
        for row in got:
            self.assertEqual(set(row), {"seat", "calls", "changes", "issued", "issued_all", "inputs"})

    def test_validation_errors(self) -> None:
        k1 = _pack(1, seat=2, sec=10)
        k2 = _pack(2, seat=2, sec=20, target=5, x=X1, calls=1, changes=1, issued=0, issued_all=0)
        k3 = _pack(3, seat=2, sec=20, target=5, x=X1, count=1, calls=1, changes=1, issued=1, issued_all=1)
        bad_scores = [v + 1 for v in net_decode.score(MODEL, X1)]
        bad_cases = {
            "bad_probe_x": _pack(1, seat=2, x=X1),
            "bad_probe_scores": _pack(1, seat=2, scores=[v + 1 for v in net_decode.score(MODEL, PROBE)]),
            "kind1_nonzero_calls": _pack(1, seat=2, calls=1),
            "kind1_bad_ack": _pack(1, seat=2, ack=1),
            "kind2_before_kind1": k2,
            "kind3_before_kind1": k3,
            "kind3_after_kind1": k1 + k3,
            "kind3_wrong_seat": _pack(1, seat=3, sec=10) + k1 + k2 + _pack(3, seat=3, sec=20, target=5, x=X1),
            "kind3_duplicate": k1 + k2 + k3 + _pack(3, seat=2, sec=20, target=5, x=X1, count=0, calls=1, changes=1, issued=1, issued_all=1),
            "kind3_after_ineligible": k1 + _pack(2, seat=2, sec=20, target=5, first=-1, win=-1, old=0, want=0, changed=0, calls=1, changes=0) + _pack(3, seat=2, sec=20, target=5, first=-1, win=-1, old=0, want=0, changed=0, count=0, calls=1, changes=0, issued=0, issued_all=0),
            "sec_backwards_k2": k1 + _pack(2, seat=2, sec=9, target=5, calls=1, changes=1),
            "sec_backwards_k3": k1 + k2 + _pack(3, seat=2, sec=19, target=5, x=X1, count=1, calls=1, changes=1, issued=1, issued_all=1),
            "calls_start_0": k1 + _pack(2, seat=2, sec=20, target=5, changed=0, calls=0, changes=0),
            "calls_start_2": k1 + _pack(2, seat=2, sec=20, target=5, calls=2, changes=1),
            "calls_skip": k1 + k2 + _pack(2, seat=2, sec=25, target=5, x=X2, calls=3, changes=2),
            "k2_bad_scores": k1 + _pack(2, seat=2, sec=20, target=5, x=X1, scores=bad_scores, calls=1, changes=1),
            "k3_bad_scores": k1 + k2 + _pack(3, seat=2, sec=20, target=5, x=X1, scores=bad_scores, count=1, calls=1, changes=1, issued=1, issued_all=1),
            "k3_x_mismatch": k1 + k2 + _pack(3, seat=2, sec=20, target=5, x=X2, count=1, calls=1, changes=1, issued=1, issued_all=1),
            "k3_first_mismatch": k1 + k2 + _pack(3, seat=2, sec=20, target=5, x=X1, first=14, count=1, calls=1, changes=1, issued=1, issued_all=1),
            "k3_win_mismatch": k1 + k2 + _pack(3, seat=2, sec=20, target=5, x=X1, win=11, count=1, calls=1, changes=1, issued=1, issued_all=1),
            "k3_old_mismatch": k1 + k2 + _pack(3, seat=2, sec=20, target=5, x=X1, old=4, count=1, calls=1, changes=1, issued=1, issued_all=1),
            "k3_want_mismatch": k1 + k2 + _pack(3, seat=2, sec=20, target=5, x=X1, want=7, count=1, calls=1, changes=1, issued=1, issued_all=1),
            "k3_changed_mismatch": k1 + k2 + _pack(3, seat=2, sec=20, target=5, x=X1, changed=0, count=1, calls=1, changes=1, issued=0, issued_all=1),
            "k3_target_mismatch": k1 + k2 + _pack(3, seat=2, sec=20, target=6, x=X1, count=1, calls=1, changes=1, issued=1, issued_all=1),
            "k2_changes_mismatch": k1 + _pack(2, seat=2, sec=20, target=5, changed=0, calls=1, changes=1),
            "k2_ineligible_changed": k1 + _pack(2, seat=2, sec=20, target=5, first=-1, win=-1, changed=1, calls=1, changes=1),
            "k3_issued_mismatch": k1 + k2 + _pack(3, seat=2, sec=20, target=5, x=X1, count=1, calls=1, changes=1, issued=0, issued_all=1),
            "k3_issued_all_mismatch": k1 + k2 + _pack(3, seat=2, sec=20, target=5, x=X1, count=0, calls=1, changes=1, issued=0, issued_all=1),
            "truncated_tail": k1 + k2[:16],
        }
        for name, raw in bad_cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit(raw, MODEL)


if __name__ == "__main__":
    unittest.main()
