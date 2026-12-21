"""Synthetic unit tests for tools.net_division.summarize."""

from __future__ import annotations

import copy
from fractions import Fraction
import json
import math
import struct
import unittest

from tools import net_choice_facts, net_decode, net_dual_wire, net_per, net_wire
from tools.net_division import summarize

# y3 - y2 = 2 * x[6] - 10:
# x[6] <= 4 -> y3 < y2 (False), x[6] == 5 -> y3 == y2 (False), x[6] >= 6 -> y3 > y2 (True).
AUX_FOOD_MODEL = {
    "w1": [
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    ],
    "b1": [0],
    "w2": [[0], [0], [0], [2]],
    "b2": [0, 0, 10, 0],
}

# y3 - y2 = 2 * x[6] + 4 * x[0] - 10.
AUX_MIXED_MODEL = {
    "w1": [
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ],
    "b1": [0, 0],
    "w2": [[0, 0], [0, 0], [0, 0], [2, 4]],
    "b2": [0, 0, 10, 0],
}

ACTIVE_MODEL = {
    "w1": [[1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0]],
    "b1": [0],
    "w2": [[1], [0], [1], [2]],
    "b2": [0, 0, 0, 0],
}

PROBE = list(net_per.PROBES[-1])
SEAT_KEYS = {
    "seat",
    "calls",
    "invalid",
    "other_mismatches",
    "floor",
    "half_up",
    "even",
    "columns",
    "changed",
}
COL_KEYS = {
    "divisor",
    "unsaturated",
    "ties",
    "ties_lower_even",
    "ties_lower_odd",
    "floor",
    "half_up",
    "even",
}


def _prim_x(
    *,
    archer: int = 6,
    skirm: int = 2,
    enemy_spear: int = 1,
    enemy_archer: int = 4,
    enemy_skirm: int = 3,
    castle: int = 0,
) -> list[int]:
    return [
        1,
        2,
        archer,
        skirm,
        0,
        enemy_spear,
        enemy_archer,
        enemy_skirm,
        0,
        0,
        0,
        8 if castle else 0,
    ]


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
        food,
        wood,
        gold,
        vill_food,
        vill_wood,
        vill_gold,
        vill_total,
        archer_live,
        archer_total,
        skirm_live,
        skirm_total,
        civ_id,
        enemy_scout,
        action,
        aux_health,
    ]


def _row(
    *,
    seat: int = 1,
    kind: int = 2,
    ack: int = 2,
    prim_x: list[int] | None = None,
    raw: list[int] | None = None,
    aux_x: list[int] | None = None,
    res_bins: tuple[int, int, int] | None = None,
    x_overrides: dict[int, int] | None = None,
) -> dict[str, object]:
    px = list(_prim_x() if prim_x is None else prim_x)
    rv = list(_raw() if raw is None else raw)
    if aux_x is None:
        ax = list(net_choice_facts.derive(px, rv)["x"])
    else:
        ax = list(aux_x)
    if res_bins is not None:
        ax[6], ax[7], ax[8] = res_bins
    if x_overrides:
        for idx, val in x_overrides.items():
            ax[idx] = val
    return {
        "frame": {
            "kind": kind,
            "seat": seat,
            "seconds": 100,
            "target": 2 if seat != 2 else 3,
            "ack": 2,
            "x": px,
            "scores": [0, 0, 0, 0],
            "first": -1,
            "win": -1,
            "old": 0,
            "want": 0,
            "changed": 0,
            "count": 0,
            "calls": 1,
            "changes": 0,
            "issued": 0,
            "issued_all": 0,
        },
        "x": ax,
        "scores": [0, 0, 0, 0],
        "ack": ack,
        "raw": rv,
    }


def _pack_dual(
    kind: int,
    *,
    seat: int = 1,
    sec: int = 3,
    prim_x: list[int] | None = None,
    raw: list[int] | None = None,
    ack: int = 2,
    aux_x: list[int] | None = None,
    aux_model: dict[str, object] = AUX_FOOD_MODEL,
) -> bytes:
    px = list((PROBE if kind == 1 else _prim_x()) if prim_x is None else prim_x)
    pscores = net_decode.score(ACTIVE_MODEL, px)
    if kind == 1:
        meta = (0, 2, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0)
    else:
        target = 2 if seat != 2 else 3
        meta = (target, 2, -1, -1, 0, 0, 0, 0, 1, 0, 0, 0)
    legacy = struct.pack(
        "<33i",
        net_wire.HEAD,
        kind,
        seat,
        sec,
        meta[0],
        meta[1],
        *px,
        *pscores,
        *meta[2:],
        net_wire.TAIL,
    )
    rv = list(_raw() if raw is None else raw)
    if aux_x is None:
        ax = [0] * 12 if kind == 1 else net_choice_facts.derive(px, rv)["x"]
    else:
        ax = list(aux_x)
    ascores = net_decode.score(aux_model, ax) if ack == 2 else [-1, -1, -1, -1]
    extra = struct.pack(
        "<34i",
        net_dual_wire.HEAD,
        *ax,
        *ascores,
        ack,
        *rv,
        net_dual_wire.TAIL,
    )
    return legacy + extra


class TestNetDivision(unittest.TestCase):
    def test_ties_half_up_even_and_floor_distinction(self) -> None:
        # Four food/wood tie cases plus gold divisor=15 (odd, never ties):
        # 1) food=5 (q=0 even tie): floor=0, half_up=1, even=0
        #    wood=15 (q=1 odd tie): floor=1, half_up=2, even=2
        #    gold=7 (2*7=14 < 15):  floor=0, half_up=0, even=0
        # 2) food=15 (q=1 odd tie): floor=1, half_up=2, even=2
        #    wood=25 (q=2 even tie): floor=2, half_up=3, even=2
        #    gold=8 (2*8=16 > 15):  floor=0, half_up=1, even=1
        # 3) food=145 (q=14 even tie, down=14 != up=15 -> unsaturated tie!):
        #    floor=14, half_up=15, even=14
        #    wood=135 (q=13 odd tie): floor=13, half_up=14, even=14
        #    gold=217 (q=14, r=7 -> 14): floor=14, half_up=14, even=14
        # 4) food=146 (non-tie round up: 14 vs 15, unsaturated)
        #    wood=144 (non-tie round down: 14, unsaturated)
        #    gold=218 (q=14, r=8 -> 14 vs 15, unsaturated)
        cases = [
            (_raw(food=5, wood=15, gold=7), (1, 2, 0)),
            (_raw(food=15, wood=25, gold=8), (2, 3, 1)),
            (_raw(food=145, wood=135, gold=217), (15, 14, 14)),
            (_raw(food=146, wood=144, gold=218), (15, 14, 15)),
        ]
        # Observed values match half_up on all 4 frames.
        rows = [_row(seat=2, raw=rv, res_bins=bins) for rv, bins in cases]
        snapshot = copy.deepcopy(rows)

        got = summarize(rows)
        self.assertEqual(rows, snapshot)
        self.assertEqual(len(got), 1)
        s = got[0]
        self.assertEqual(set(s.keys()), SEAT_KEYS)
        for col in s["columns"]:
            self.assertEqual(set(col.keys()), COL_KEYS)

        self.assertEqual(
            s,
            {
                "seat": 2,
                "calls": 4,
                "invalid": 0,
                "other_mismatches": 0,
                "floor": 4,
                "half_up": 0,
                "even": 3,
                "columns": [
                    {
                        "divisor": 10,
                        "unsaturated": 4,
                        "ties": 3,
                        "ties_lower_even": 2,  # 5, 145
                        "ties_lower_odd": 1,   # 15
                        "floor": 4,
                        "half_up": 0,
                        "even": 2,             # 5 (1 vs 0), 145 (15 vs 14)
                    },
                    {
                        "divisor": 10,
                        "unsaturated": 4,
                        "ties": 3,
                        "ties_lower_even": 1,  # 25
                        "ties_lower_odd": 2,   # 15, 135
                        "floor": 3,            # 15, 25, 135
                        "half_up": 0,
                        "even": 1,             # 25 (3 vs 2)
                    },
                    {
                        "divisor": 15,
                        "unsaturated": 4,
                        "ties": 0,
                        "ties_lower_even": 0,
                        "ties_lower_odd": 0,
                        "floor": 2,            # 8, 218
                        "half_up": 0,
                        "even": 0,
                    },
                ],
                "changed": None,
            },
        )
        # Ensure JSON serializability with changed -> null.
        encoded = json.loads(json.dumps(got, allow_nan=False))
        self.assertIsNone(encoded[0]["changed"])

        # Same raw inputs when PER follows round-half-to-even instead.
        even_bins = [(0, 2, 0), (2, 2, 1), (14, 14, 14), (15, 14, 15)]
        even_rows = [
            _row(seat=2, raw=rv, res_bins=bins)
            for (rv, _), bins in zip(cases, even_bins)
        ]
        ev = summarize(even_rows)[0]
        self.assertEqual(ev["even"], 0)
        self.assertEqual(ev["half_up"], 3)
        self.assertEqual(ev["floor"], 4)
        self.assertEqual([c["even"] for c in ev["columns"]], [0, 0, 0])
        self.assertEqual([c["half_up"] for c in ev["columns"]], [2, 1, 0])
        self.assertEqual([c["floor"] for c in ev["columns"]], [2, 2, 2])

    def test_saturation_excludes_unsaturated_and_ties_but_keeps_mismatch_checks(self) -> None:
        # Saturated raw values:
        # food=150 (q=15, r=0), food=155 (q=15, r=5 -> tie collapsed to 15/15!),
        # food=165 (q=16, r=5 -> tie collapsed to 15/15!),
        # wood=155 (saturated tie), gold=225 (q=15, r=0), gold=233 (q=15, r=8).
        rows = [
            _row(seat=1, raw=_raw(food=150, wood=155, gold=225), res_bins=(15, 15, 15)),
            _row(seat=1, raw=_raw(food=155, wood=165, gold=233), res_bins=(15, 15, 15)),
            # Saturated raw value where observed x[6] unexpectedly reports 14 ->
            # still counts as mismatch against all 3 clamped rules, still saturated.
            _row(seat=1, raw=_raw(food=200, wood=300, gold=400), res_bins=(14, 15, 15)),
            # Boundary just below saturation: food=149, wood=145 (tie!), gold=224.
            _row(seat=1, raw=_raw(food=149, wood=145, gold=224), res_bins=(15, 15, 15)),
        ]
        res = summarize(rows)[0]
        self.assertEqual(res["calls"], 4)
        self.assertEqual(res["invalid"], 0)
        self.assertEqual(res["floor"], 2)    # frame 3 (14!=15) + frame 4 (15!=14)
        self.assertEqual(res["half_up"], 1)  # frame 3 (14!=15)
        self.assertEqual(res["even"], 2)     # frame 3 (14!=15) + frame 4 wood=145 (15!=14)

        self.assertEqual(
            res["columns"],
            [
                {
                    "divisor": 10,
                    "unsaturated": 1,
                    "ties": 0,
                    "ties_lower_even": 0,
                    "ties_lower_odd": 0,
                    "floor": 2,
                    "half_up": 1,
                    "even": 1,
                },
                {
                    "divisor": 10,
                    "unsaturated": 1,
                    "ties": 1,
                    "ties_lower_even": 1,
                    "ties_lower_odd": 0,
                    "floor": 1,
                    "half_up": 0,
                    "even": 1,
                },
                {
                    "divisor": 15,
                    "unsaturated": 1,
                    "ties": 0,
                    "ties_lower_even": 0,
                    "ties_lower_odd": 0,
                    "floor": 1,
                    "half_up": 0,
                    "even": 0,
                },
            ],
        )

    def test_seats_sorting_filtering_invalid_and_non_resource_fields(self) -> None:
        rows = [
            # Ignored: kind=1, kind=3, and kind=2 with ack != 2 (even on unseen seats 7, 8).
            _row(seat=8, kind=1, ack=2, aux_x=[-1] * 12, raw=[-1] * 15),
            _row(seat=7, kind=3, ack=2),
            _row(seat=6, kind=2, ack=0, aux_x=[-1] * 12, raw=[-1] * 15),
            _row(seat=6, kind=2, ack=1, aux_x=[-1] * 12, raw=[-1] * 15),
            _row(seat=6, kind=2, ack=-1, aux_x=[-1] * 12, raw=[-1] * 15),
            # Seat 5 (arrives first): 1 valid with multiple non-resource diffs + 1 negative food.
            _row(
                seat=5,
                raw=_raw(food=40, wood=80, gold=45),
                x_overrides={0: 0, 5: 15, 11: 14},  # 3 non-resource diffs -> +1 frame
            ),
            _row(seat=5, raw=_raw(food=-1, wood=80, gold=45), res_bins=(0, 8, 3)),
            # Seat 1 (arrives second): negative wood and negative gold only -> calls=0, invalid=2.
            _row(seat=1, raw=_raw(food=40, wood=-5, gold=45), res_bins=(4, 0, 3)),
            _row(seat=1, raw=_raw(food=40, wood=80, gold=-1), res_bins=(4, 8, 0)),
            # Seat 3 (arrives last, interleaved with another Seat 5 row):
            # Non-resource negative raw (vill_food=-1, enemy_scout=-2) is NOT invalid;
            # derive clamps those to 0, so matching x[5]=0, x[9]=0 yields 0 other_mismatches.
            _row(
                seat=3,
                raw=_raw(food=45, wood=80, gold=45, vill_food=-1, enemy_scout=-2),
                res_bins=(5, 8, 3),
            ),
            # Seat 5 second valid row: non-resource mismatch on x[9] only (resources match floor).
            _row(
                seat=5,
                raw=_raw(food=40, wood=80, gold=45),
                x_overrides={9: 1},
            ),
        ]

        got = summarize(rows)
        self.assertEqual([r["seat"] for r in got], [1, 3, 5])

        s1, s3, s5 = got
        self.assertEqual(s1["calls"], 0)
        self.assertEqual(s1["invalid"], 2)
        self.assertEqual(s1["other_mismatches"], 0)
        self.assertEqual((s1["floor"], s1["half_up"], s1["even"]), (0, 0, 0))
        self.assertTrue(all(c["unsaturated"] == 0 for c in s1["columns"]))

        self.assertEqual(s3["calls"], 1)
        self.assertEqual(s3["invalid"], 0)
        self.assertEqual(s3["other_mismatches"], 0)
        self.assertEqual((s3["floor"], s3["half_up"], s3["even"]), (1, 0, 1))

        self.assertEqual(s5["calls"], 2)
        self.assertEqual(s5["invalid"], 1)
        self.assertEqual(s5["other_mismatches"], 2)
        self.assertEqual((s5["floor"], s5["half_up"], s5["even"]), (0, 0, 0))

        # Every single one of the 9 non-resource indices triggers other_mismatches
        # without affecting resource mismatch counters.
        base_x = net_choice_facts.derive(_prim_x(), _raw())["x"]
        for idx in (0, 1, 2, 3, 4, 5, 9, 10, 11):
            with self.subTest(other_index=idx):
                alt = 0 if base_x[idx] != 0 else 1
                one = summarize([_row(seat=1, x_overrides={idx: alt})])[0]
                self.assertEqual(one["other_mismatches"], 1)
                self.assertEqual((one["floor"], one["half_up"], one["even"]), (0, 0, 0))

    def test_exhaustive_fraction_oracle_across_divisors(self) -> None:
        for col_idx, divisor in enumerate((10, 10, 15)):
            for raw_val in range(0, 260):
                exact = Fraction(raw_val, divisor)
                want_floor = min(math.floor(exact), 15)
                want_half_up = min(math.floor(exact + Fraction(1, 2)), 15)
                want_even = min(int(round(exact)), 15)
                raw = [0, 0, 0]
                raw[col_idx] = raw_val
                bins = [0, 0, 0]
                bins[col_idx] = want_even
                row = _row(
                    seat=1,
                    raw=_raw(food=raw[0], wood=raw[1], gold=raw[2]),
                    res_bins=(bins[0], bins[1], bins[2]),
                )
                col = summarize([row])[0]["columns"][col_idx]
                self.assertEqual(col["divisor"], divisor)
                unsat = raw_val < 15 * divisor
                is_tie = unsat and (raw_val % divisor) * 2 == divisor
                self.assertEqual(col["unsaturated"], int(unsat))
                self.assertEqual(col["ties"], int(is_tie))
                self.assertEqual(
                    col["ties_lower_even"],
                    int(is_tie and (raw_val // divisor) % 2 == 0),
                )
                self.assertEqual(
                    col["ties_lower_odd"],
                    int(is_tie and (raw_val // divisor) % 2 == 1),
                )
                self.assertEqual(col["even"], 0)
                self.assertEqual(col["floor"], int(want_even != want_floor))
                self.assertEqual(col["half_up"], int(want_even != want_half_up))

    def test_changed_with_aux_model_and_audit_integration(self) -> None:
        # With AUX_FOOD_MODEL: y3 - y2 = 2 * x[6] - 10.
        # - x[6] = 4 -> y3 - y2 = -2 (False)
        # - x[6] = 5 -> y3 - y2 =  0 (False, tie is NOT >)
        # - x[6] = 6 -> y3 - y2 = +2 (True)
        # So:
        #   food=45: floor=4 (False), actual=5 (False) -> NO flip (strict > boundary!)
        #   food=55: floor=5 (False), actual=6 (True)  -> FLIP (+1)
        #   food=65: floor=6 (True),  actual=7 (True)  -> NO flip
        #   food=56: floor=5 (False), actual=6 (True)  -> FLIP (+1) (even with castle/non-byz/action=0!)
        blob = b"".join([
            _pack_dual(1, seat=4, sec=3),
            _pack_dual(1, seat=2, sec=3),
            # Seat 4, food=45 -> actual=5 vs floor=4 (False vs False -> unchanged)
            _pack_dual(
                2,
                seat=4,
                sec=100,
                raw=_raw(food=45, wood=80, gold=45),
                aux_x=[*net_choice_facts.derive(_prim_x(), _raw(food=45))["x"][:6], 5, 8, 3, 6, 7, 3],
            ),
            # Seat 2, food=55 -> actual=6 vs floor=5 (True vs False -> changed)
            _pack_dual(
                2,
                seat=2,
                sec=110,
                prim_x=_prim_x(castle=1),
                raw=_raw(food=55, wood=80, gold=45, civ_id=1, action=0),
                aux_x=[*net_choice_facts.derive(_prim_x(castle=1), _raw(food=55))["x"][:6], 6, 8, 3, 6, 7, 3],
            ),
            # Seat 2, ack=0 ignored
            _pack_dual(2, seat=2, sec=115, ack=0, aux_x=[-1] * 12, raw=[-1] * 15),
            # Seat 4, food=65 -> actual=7 vs floor=6 (True vs True -> unchanged)
            _pack_dual(
                2,
                seat=4,
                sec=120,
                raw=_raw(food=65, wood=80, gold=45),
                aux_x=[*net_choice_facts.derive(_prim_x(), _raw(food=65))["x"][:6], 7, 8, 3, 6, 7, 3],
            ),
            # Seat 4, kind=3 receipt ignored
            _pack_dual(
                3,
                seat=4,
                sec=121,
                raw=_raw(food=55, wood=80, gold=45),
                aux_x=[*net_choice_facts.derive(_prim_x(), _raw(food=55))["x"][:6], 6, 8, 3, 6, 7, 3],
            ),
            # Seat 4, food=56 -> actual=6 vs floor=5 (True vs False -> changed)
            _pack_dual(
                2,
                seat=4,
                sec=130,
                raw=_raw(food=56, wood=80, gold=45),
                aux_x=[*net_choice_facts.derive(_prim_x(), _raw(food=56))["x"][:6], 6, 8, 3, 6, 7, 3],
            ),
        ])

        audit_rows = net_dual_wire.audit(blob, AUX_FOOD_MODEL)
        without_aux = summarize(audit_rows)
        with_aux = summarize(audit_rows, aux=AUX_FOOD_MODEL)

        self.assertEqual([r["seat"] for r in without_aux], [2, 4])
        self.assertEqual([r["changed"] for r in without_aux], [None, None])
        self.assertEqual([r["changed"] for r in with_aux], [1, 1])
        self.assertEqual([r["calls"] for r in with_aux], [1, 3])
        self.assertEqual([r["floor"] for r in with_aux], [1, 3])
        self.assertEqual([r["half_up"] for r in with_aux], [0, 0])
        self.assertEqual([r["even"] for r in with_aux], [0, 2])  # 45(q=4 even), 65(q=6 even)

        # Verify non-resource drift alone NEVER causes `changed` to increment.
        # Under AUX_MIXED_MODEL: y3 - y2 = 2*x[6] + 4*x[0] - 10.
        # Here derived x[0]=6 (y3>y2 True), actual x[0]=0 (y3>y2 False), while
        # resources match floor (food=40 -> 4). Only non-resource differs -> changed=0.
        drift_only = [
            _row(
                seat=1,
                prim_x=_prim_x(archer=6),
                raw=_raw(food=40, wood=80, gold=45),
                res_bins=(4, 8, 3),
                x_overrides={0: 0},
            ),
            # Here actual x[0]=0 is held fixed while food=55 gives actual x[6]=6 vs floor=5:
            # actual: 2*6 + 0 - 10 = +2 (True), floor: 2*5 + 0 - 10 = 0 (False) -> changed=1!
            _row(
                seat=1,
                prim_x=_prim_x(archer=6),
                raw=_raw(food=55, wood=80, gold=45),
                res_bins=(6, 8, 3),
                x_overrides={0: 0},
            ),
        ]
        mixed = summarize(drift_only, aux=AUX_MIXED_MODEL)[0]
        self.assertEqual(mixed["calls"], 2)
        self.assertEqual(mixed["other_mismatches"], 2)
        self.assertEqual(mixed["floor"], 1)
        self.assertEqual(mixed["changed"], 1)

    def test_empty_and_validation_errors(self) -> None:
        self.assertEqual(summarize([]), [])
        self.assertEqual(summarize(iter(()), aux=AUX_FOOD_MODEL), [])

        for bad_rows in (None, "abc", b"abc", {"frame": {}}, 123):
            with self.subTest(bad_rows=bad_rows), self.assertRaises(TypeError):
                summarize(bad_rows)  # type: ignore[arg-type]

        bad_model = {"w1": [[1]], "b1": [0], "w2": [[1]] * 4, "b2": [0] * 4}
        with self.assertRaises(ValueError):
            summarize([], aux=bad_model)

        with self.assertRaises(TypeError):
            summarize([123])  # type: ignore[list-item]

        with self.assertRaises(ValueError):
            summarize([{"frame": {"kind": 2, "seat": 1, "x": _prim_x()}}])

        with self.assertRaises(ValueError):
            summarize([_row(seat=0)])

        with self.assertRaises(TypeError):
            bad_kind = _row()
            bad_kind["frame"]["kind"] = True  # type: ignore[index]
            summarize([bad_kind])

        with self.assertRaises(ValueError):
            summarize([_row(aux_x=[16] + [0] * 11)])

        with self.assertRaises(TypeError):
            bad_raw = _row()
            bad_raw["raw"][0] = 1.5  # type: ignore[index]
            summarize([bad_raw])


if __name__ == "__main__":
    unittest.main()
