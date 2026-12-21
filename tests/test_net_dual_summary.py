"""Synthetic unit tests for tools.net_dual_summary."""

from __future__ import annotations

import struct
import unittest
from unittest import mock

from tools import (
    net_choice_facts,
    net_decode,
    net_dual_summary,
    net_dual_wire,
    net_funnel,
    net_per,
    net_wire,
)
from tools.net_dual_summary import summarize

ACTIVE_MODEL = {
    "w1": [
        [1, -2, 3, 0, 2, -1, 1, 2, 0, 1, -1, 2],
        [-1, 2, 1, 3, -2, 2, 0, -1, 1, 0, 2, -1],
    ],
    "b1": [5, -3],
    "w2": [[2, -1], [-2, 3], [1, 2], [3, 1]],
    "b2": [10, -5, 7, 0],
}

# For non-negative h0 = x[6] (food // 10), y3 - y2 = 2 * x[6] - 10:
# food < 50 -> y3 < y2 (shadow veto), food in [50, 59] -> tie (shadow veto), food >= 60 -> y3 > y2.
AUX_MODEL = {
    "w1": [
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [1, -1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1],
    ],
    "b1": [0, 2],
    "w2": [[1, 1], [-1, 2], [0, 1], [2, 1]],
    "b2": [0, 3, 10, 0],
}

PROBE = list(net_per.PROBES[-1])
SEAT_KEYS = {
    "seat", "primary", "calls", "answered", "valid",
    "drift", "extra", "options", "veto", "issues",
}
ISSUE_KEYS = {"seconds", "raw", "x", "scores", "ack", "derived"}


def _prim_x(*, archer: int = 6, skirm: int = 2, castle: int = 0) -> list[int]:
    return [1, 2, archer, skirm, 0, 1, 4, 3, 0, 0, 0, 8 if castle else 0]


def _raw(
    *,
    food: int = 40,
    wood: int = 80,
    gold: int = 45,
    vill_food: int = 6,
    vill_wood: int = 7,
    vill_gold: int = 3,
    vill_total: int = 18,
    archer_live: int = 6,
    archer_total: int = 7,
    skirm_live: int = 2,
    skirm_total: int = 2,
    civ_id: int = 7,
    enemy_scout: int = 1,
    action: int = 0,
    aux_health: int = 1,
) -> list[int]:
    return [
        food, wood, gold, vill_food, vill_wood, vill_gold, vill_total,
        archer_live, archer_total, skirm_live, skirm_total,
        civ_id, enemy_scout, action, aux_health,
    ]


def _pack_dual(
    kind: int,
    *,
    seat: int = 1,
    sec: int = 3,
    legacy_kw: dict[str, object] | None = None,
    raw: list[int] | None = None,
    ack: int = 2,
    aux_x: list[int] | None = None,
    aux_scores: list[int] | None = None,
) -> bytes:
    lkw = dict(legacy_kw or {})
    px = list(lkw.pop("x", PROBE if kind == 1 else _prim_x()))
    pscores = list(lkw.pop("scores", net_decode.score(ACTIVE_MODEL, px)))
    base = (
        {
            "target": 0, "ack": 2, "first": -1, "win": -1, "old": -1, "want": -1,
            "changed": -1, "count": -1, "calls": 0, "changes": 0, "issued": 0, "issued_all": 0,
        }
        if kind == 1
        else {
            "target": 2 if seat != 2 else 3, "ack": 2, "first": 15, "win": 15,
            "old": 4, "want": 7, "changed": 1, "count": 0 if kind == 2 else 1,
            "calls": 1, "changes": 1, "issued": int(kind == 3), "issued_all": int(kind == 3),
        }
    )
    base.update(lkw)
    legacy = struct.pack(
        "<33i",
        net_wire.HEAD, kind, seat, sec, base["target"], base["ack"],
        *px, *pscores, base["first"], base["win"], base["old"], base["want"],
        base["changed"], base["count"], base["calls"], base["changes"],
        base["issued"], base["issued_all"], net_wire.TAIL,
    )

    raw_vals = list(_raw() if raw is None else raw)
    if aux_x is None:
        ax = [0] * 12 if kind == 1 else net_choice_facts.derive(px, raw_vals)["x"]
    else:
        ax = list(aux_x)
    if aux_scores is None:
        ascores = net_decode.score(AUX_MODEL, ax) if ack == 2 else [-1, -1, -1, -1]
    else:
        ascores = list(aux_scores)
    extra = struct.pack(
        "<34i",
        net_dual_wire.HEAD, *ax, *ascores, ack, *raw_vals, net_dual_wire.TAIL,
    )
    return legacy + extra


class TestNetDualSummary(unittest.TestCase):
    def test_empty_types_and_delegation(self) -> None:
        self.assertEqual(summarize(b"", ACTIVE_MODEL, AUX_MODEL), [])

        probe = _pack_dual(1, seat=3, sec=3)
        self.assertEqual(
            summarize(bytearray(probe), ACTIVE_MODEL, AUX_MODEL),
            summarize(memoryview(probe), ACTIVE_MODEL, AUX_MODEL),
        )

        for bad_blob in ("bad", None, 123):
            with self.assertRaises(TypeError):
                summarize(bad_blob, ACTIVE_MODEL, AUX_MODEL)  # type: ignore[arg-type]

        bad_model = {"w1": [[1]], "b1": [0], "w2": [[1]] * 4, "b2": [0] * 4}
        with self.assertRaises(ValueError):
            summarize(b"", bad_model, AUX_MODEL)
        with self.assertRaises(ValueError):
            summarize(b"", ACTIVE_MODEL, bad_model)

        sample = b"".join([
            _pack_dual(1, seat=1, sec=3),
            _pack_dual(2, seat=1, sec=120, raw=_raw(action=2),
                       legacy_kw={"calls": 1, "changes": 1, "issued": 0, "issued_all": 0}),
        ])
        with (
            mock.patch.object(net_dual_summary.net_dual_wire, "split", wraps=net_dual_wire.split) as s_split,
            mock.patch.object(net_dual_summary.net_dual_wire, "audit", wraps=net_dual_wire.audit) as s_audit,
            mock.patch.object(net_dual_summary.net_funnel, "summary", wraps=net_funnel.summary) as s_funnel,
            mock.patch.object(net_dual_summary.net_choice_facts, "derive", wraps=net_choice_facts.derive) as s_derive,
        ):
            summarize(sample, ACTIVE_MODEL, AUX_MODEL)
            self.assertGreaterEqual(s_split.call_count, 1)
            s_audit.assert_called_once_with(sample, AUX_MODEL)
            s_funnel.assert_called_once()
            s_derive.assert_called_once()

    def test_multiseat_unanswered_anomalies_options_veto_and_issues(self) -> None:
        feudal_x = _prim_x(archer=6, skirm=2, castle=0)
        castle_x = _prim_x(archer=6, skirm=2, castle=1)

        # Seat 2 (Session 1) raw snapshots
        s2_c1_raw = _raw(food=40, civ_id=1, action=2)   # non-Byzantine civ, y3 < y2 -> shadow veto
        s2_r1_raw = _raw(food=40, civ_id=1, action=3)   # kind=3 receipt count=1 -> issue
        s2_c2_raw = _raw(food=50, civ_id=7, action=2)   # tie y3 == y2 -> shadow veto
        s2_r2_raw = _raw(food=50, civ_id=7, action=3)   # kind=3 receipt count=0 -> not an issue
        s2_c3_raw = _raw(food=90, civ_id=19, action=2)  # y3 > y2 -> aux agrees (no veto)
        s2_r3_raw = _raw(food=90, civ_id=19, action=3, aux_health=0)  # kind=3 count=1, ack=0 -> still issue
        s2_c4_raw = _raw(food=40, civ_id=7, action=2)   # Castle age (x[11]=8) -> option, not veto
        s2_c5_raw = _raw(food=40, civ_id=7, action=0)   # Regular swap (win=12, action=0) -> not option/issue

        # Seat 5 raw snapshots: unanswered, excess workers, drift, invalid live count
        s5_unans_raw = _raw(food=40, action=2)
        s5_extra_unans_raw = _raw(food=40, vill_food=6, vill_wood=5, vill_gold=4, vill_total=12, action=0)
        s5_extra_ans_raw = _raw(food=40, vill_food=7, vill_wood=7, vill_gold=6, vill_total=18, action=2)
        s5_drift_raw = _raw(food=40, action=2)
        s5_drift_x = list(net_choice_facts.derive(feudal_x, s5_drift_raw)["x"])
        s5_drift_x[6] = 1  # differs from derived food bin (4), still keeps y3 < y2
        s5_bad_live_raw = _raw(food=40, archer_live=5, archer_total=6, action=0)  # disagrees with feudal_x[2]=6
        s5_bad_live_r_raw = _raw(food=40, archer_live=5, archer_total=6, action=3)
        s5_bad_live_x = list(net_choice_facts.derive(feudal_x, s5_bad_live_raw)["x"])
        s5_bad_live_x[0] = 5  # drifted

        # Seat 2 (Session 2)
        s2m2_raw = _raw(food=30, civ_id=4, action=2)

        blob = b"".join([
            # Probes for interleaved seats 2, 5, 1
            _pack_dual(1, seat=2, sec=3),
            _pack_dual(1, seat=5, sec=3, ack=-1, aux_x=[-1] * 12, raw=[-1] * 15),
            _pack_dual(1, seat=1, sec=3),
            # Seat 2 call 1 + receipt (count=1, issue #1)
            _pack_dual(
                2, seat=2, sec=200, raw=s2_c1_raw,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "calls": 1, "changes": 1, "issued": 0, "issued_all": 0},
            ),
            # Interleaved Seat 5 call 1: unanswered (ack=0) with stale aux_x, option=1, no drift/valid/veto
            _pack_dual(
                2, seat=5, sec=201, raw=s5_unans_raw, ack=0, aux_x=[9] * 12,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "calls": 1, "changes": 1, "issued": 0, "issued_all": 0},
            ),
            _pack_dual(
                3, seat=2, sec=202, raw=s2_r1_raw,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "count": 1, "calls": 1, "changes": 1, "issued": 1, "issued_all": 1},
            ),
            # Seat 2 call 2 (tie -> veto) + cancelled receipt (count=0 -> no issue)
            _pack_dual(
                2, seat=2, sec=210, raw=s2_c2_raw,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "calls": 2, "changes": 2, "issued": 1, "issued_all": 1},
            ),
            _pack_dual(
                3, seat=2, sec=211, raw=s2_r2_raw,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "count": 0, "calls": 2, "changes": 2, "issued": 1, "issued_all": 1},
            ),
            # Seat 5 call 2: unanswered (ack=1) with abnormal workers (excess=3 -> extra+1)
            _pack_dual(
                2, seat=5, sec=215, raw=s5_extra_unans_raw, ack=1, aux_x=[-1] * 12,
                legacy_kw={"x": feudal_x, "first": -1, "win": -1, "old": 0, "want": 0,
                           "changed": 0, "calls": 2, "changes": 1, "issued": 0, "issued_all": 0},
            ),
            # Seat 2 call 3 (y3 > y2 -> no veto) + receipt (count=1, ack=0 -> issue #2)
            _pack_dual(
                2, seat=2, sec=220, raw=s2_c3_raw,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "calls": 3, "changes": 3, "issued": 1, "issued_all": 1},
            ),
            _pack_dual(
                3, seat=2, sec=221, raw=s2_r3_raw, ack=0, aux_x=[-1] * 12,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "count": 1, "calls": 3, "changes": 3, "issued": 2, "issued_all": 2},
            ),
            # Seat 5 call 3: answered with abnormal workers (excess=2 -> extra+1, valid=False, option=1, veto=0)
            _pack_dual(
                2, seat=5, sec=225, raw=s5_extra_ans_raw, ack=2,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "calls": 3, "changes": 2, "issued": 0, "issued_all": 0},
            ),
            # Seat 2 call 4: Castle age (x[11]=8) -> option=1, veto=0
            _pack_dual(
                2, seat=2, sec=230, raw=s2_c4_raw,
                legacy_kw={"x": castle_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "calls": 4, "changes": 4, "issued": 2, "issued_all": 2},
            ),
            # Seat 5 call 4: valid facts but drifted aux_x -> valid+1, drift+1, option+1, veto=0
            _pack_dual(
                2, seat=5, sec=235, raw=s5_drift_raw, ack=2, aux_x=s5_drift_x,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "calls": 4, "changes": 3, "issued": 0, "issued_all": 0},
            ),
            # Seat 2 call 5: regular swap (win=12, action=0) + receipt count=1 -> not option, not issue
            _pack_dual(
                2, seat=2, sec=240, raw=s2_c5_raw,
                legacy_kw={"x": feudal_x, "first": 15, "win": 12, "old": 4, "want": 7,
                           "changed": 1, "calls": 5, "changes": 5, "issued": 2, "issued_all": 2},
            ),
            _pack_dual(
                3, seat=2, sec=241, raw=s2_c5_raw,
                legacy_kw={"x": feudal_x, "first": 15, "win": 12, "old": 4, "want": 7,
                           "changed": 1, "count": 1, "calls": 5, "changes": 5, "issued": 3, "issued_all": 3},
            ),
            # Seat 5 call 5: invalid live archer count + drift + kind=3 receipt (first==win==15 -> issue)
            _pack_dual(
                2, seat=5, sec=250, raw=s5_bad_live_raw, ack=2, aux_x=s5_bad_live_x,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "calls": 5, "changes": 4, "issued": 0, "issued_all": 0},
            ),
            _pack_dual(
                3, seat=5, sec=251, raw=s5_bad_live_r_raw, ack=2, aux_x=s5_bad_live_x,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "count": 1, "calls": 5, "changes": 4, "issued": 1, "issued_all": 1},
            ),
            # Match 2 for Seat 2
            _pack_dual(1, seat=2, sec=3),
            _pack_dual(
                2, seat=2, sec=150, raw=s2m2_raw,
                legacy_kw={"x": feudal_x, "first": 15, "win": 15, "old": 4, "want": 7,
                           "changed": 1, "calls": 1, "changes": 1, "issued": 0, "issued_all": 0},
            ),
        ])

        legacy, _ = net_dual_wire.split(blob)
        primaries = net_funnel.summary(legacy, ACTIVE_MODEL)
        got = summarize(blob, ACTIVE_MODEL, AUX_MODEL)

        self.assertEqual(len(got), 4)
        for row in got:
            self.assertEqual(set(row), SEAT_KEYS)
            for issue in row["issues"]:
                self.assertEqual(set(issue), ISSUE_KEYS)

        s2_r1_derived = net_choice_facts.derive(feudal_x, s2_r1_raw)
        s2_r3_derived = net_choice_facts.derive(feudal_x, s2_r3_raw)
        s5_r_derived = net_choice_facts.derive(feudal_x, s5_bad_live_r_raw)

        expected = [
            {
                "seat": 2,
                "primary": primaries[0],
                "calls": 5,
                "answered": 5,
                "valid": 5,
                "drift": 0,
                "extra": 0,
                "options": 4,
                "veto": 2,
                "issues": [
                    {
                        "seconds": 202,
                        "raw": s2_r1_raw,
                        "x": s2_r1_derived["x"],
                        "scores": net_decode.score(AUX_MODEL, s2_r1_derived["x"]),
                        "ack": 2,
                        "derived": s2_r1_derived,
                    },
                    {
                        "seconds": 221,
                        "raw": s2_r3_raw,
                        "x": [-1] * 12,
                        "scores": [-1, -1, -1, -1],
                        "ack": 0,
                        "derived": s2_r3_derived,
                    },
                ],
            },
            {
                "seat": 5,
                "primary": primaries[1],
                "calls": 5,
                "answered": 3,
                "valid": 1,
                "drift": 2,
                "extra": 2,
                "options": 3,
                "veto": 0,
                "issues": [
                    {
                        "seconds": 251,
                        "raw": s5_bad_live_r_raw,
                        "x": s5_bad_live_x,
                        "scores": net_decode.score(AUX_MODEL, s5_bad_live_x),
                        "ack": 2,
                        "derived": s5_r_derived,
                    },
                ],
            },
            {
                "seat": 1,
                "primary": primaries[2],
                "calls": 0,
                "answered": 0,
                "valid": 0,
                "drift": 0,
                "extra": 0,
                "options": 0,
                "veto": 0,
                "issues": [],
            },
            {
                "seat": 2,
                "primary": primaries[3],
                "calls": 1,
                "answered": 1,
                "valid": 1,
                "drift": 0,
                "extra": 0,
                "options": 1,
                "veto": 1,
                "issues": [],
            },
        ]
        self.assertEqual(got, expected)

    def test_strict_dual_score_audit_rejects_tampering(self) -> None:
        feudal_x = _prim_x()
        raw = _raw(action=2)
        ax = net_choice_facts.derive(feudal_x, raw)["x"]
        good_p_scores = net_decode.score(ACTIVE_MODEL, feudal_x)
        good_a_scores = net_decode.score(AUX_MODEL, ax)

        k1 = _pack_dual(1, seat=2, sec=3)
        k2 = _pack_dual(
            2, seat=2, sec=100, raw=raw,
            legacy_kw={"x": feudal_x, "calls": 1, "changes": 1, "issued": 0, "issued_all": 0},
        )

        # Baseline passes
        res = summarize(k1 + k2, ACTIVE_MODEL, AUX_MODEL)
        self.assertEqual(len(res), 1)

        # Swapped models must fail
        with self.assertRaises(ValueError):
            summarize(k1 + k2, AUX_MODEL, ACTIVE_MODEL)

        bad_blobs = {
            "tampered_primary_score": k1 + _pack_dual(
                2, seat=2, sec=100, raw=raw,
                legacy_kw={
                    "x": feudal_x,
                    "scores": [good_p_scores[0] + 1, *good_p_scores[1:]],
                    "calls": 1, "changes": 1, "issued": 0, "issued_all": 0,
                },
            ),
            "tampered_aux_score": k1 + _pack_dual(
                2, seat=2, sec=100, raw=raw,
                aux_scores=[good_a_scores[0] + 1, *good_a_scores[1:]],
                legacy_kw={"x": feudal_x, "calls": 1, "changes": 1, "issued": 0, "issued_all": 0},
            ),
            "invalid_aux_ack": k1 + _pack_dual(
                2, seat=2, sec=100, raw=raw, ack=3,
                legacy_kw={"x": feudal_x, "calls": 1, "changes": 1, "issued": 0, "issued_all": 0},
            ),
            "truncated_frame": k1 + k2[:-4],
            "kind2_before_kind1": k2,
        }
        for name, bad in bad_blobs.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                summarize(bad, ACTIVE_MODEL, AUX_MODEL)


if __name__ == "__main__":
    unittest.main()
